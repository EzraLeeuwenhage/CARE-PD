"""Trains one model, selects the best checkpoint and evaluates it on the test set.

The run is logged to W&B. It writes the metrics (`test_metrics.json`, or `val_metrics.json` when
`training.skip_test` is on) and the saved generations to the output folder of the config. The experiment
scripts start this pipeline with their own configs.

Usage (from the repository root):
  python -m thesis.src.run_pipeline [--config thesis/configs/spatiotemporal_3d.yaml]
"""

import argparse
import json
import math
import os
import random
import time
import warnings

warnings.simplefilter(action="ignore", category=FutureWarning)

from pathlib import Path

import numpy as np
import torch

torch.set_float32_matmul_precision("high")

from thesis.src.dataloader import MotionNormalizer, get_dataloader

if hasattr(torch.serialization, "add_safe_globals"):
    torch.serialization.add_safe_globals([MotionNormalizer])

import pytorch_lightning as pl
import wandb
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import WandbLogger

from thesis.src.callbacks import EpochAndValPrintCallback, WandBEvaluationCallback
from thesis.src.evaluate_smpl import SMPLEvaluator
from thesis.src.model_conditional import ConditionalBaselineModel
from thesis.src.model_joint import JointBaselineModel
from thesis.src.sample import generate_trajectories
from thesis.src.utils.evaluation_tracks import evaluate_and_plot_distributions, format_and_convert
from thesis.src.utils.label_metrics import without_per_class_label_metrics
from thesis.src.utils.pipeline_utils import load_config
from thesis.src.utils.selection_metrics import SelectionMetricTracker

CONFIG_PATH = "thesis/configs/spatiotemporal_3d.yaml"


def run_test_evaluation(
    model, test_loader, cfg, is_joint_model, device, desc="Generating Final Test Set", force_joint_conditioning=False
):
    """Generates one sample per test sequence with `model` and computes all final test metrics.

    Shared by the training pipeline and the experiment scripts (e.g. the prior-only baseline), so every
    reported test number goes through the exact same path. Returns (scalar + image-free metrics, vis_dir).
    force_joint_conditioning (joint model only): fix the label to the GT severity instead of generating it.
    """
    min_z_travel = cfg["windowing"].get("min_z_travel", 0.5)
    num_workers = cfg["training"].get("num_workers", 4)

    # Generation cost. Warm-up batch first (torch.compile, CUDA kernels), with all RNG states restored afterwards so
    # the test generations do not depend on it. Then count network evaluations and time only the network calls
    # (CUDA-synchronized), besides the wall-clock time of the whole generation loop.
    rng_states = (
        torch.random.get_rng_state(),
        np.random.get_state(),
        random.getstate(),
        torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
    )
    generate_trajectories(
        model=model,
        dataloader=test_loader,
        num_steps=cfg["sampling"]["num_steps"],
        device=device,
        max_batches=1,
        desc="Warm-up (not evaluated)",
        is_joint_model=is_joint_model,
        force_joint_conditioning=force_joint_conditioning,
    )
    torch.random.set_rng_state(rng_states[0])
    np.random.set_state(rng_states[1])
    random.setstate(rng_states[2])
    if rng_states[3] is not None:
        torch.cuda.set_rng_state_all(rng_states[3])

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize()

    n_forward, model_seconds, t_call = [0], [0.0], [0.0]

    def before_forward(*_):
        sync()
        t_call[0] = time.perf_counter()

    def after_forward(*_):
        sync()
        model_seconds[0] += time.perf_counter() - t_call[0]
        n_forward[0] += 1

    hooks = [model.register_forward_pre_hook(before_forward), model.register_forward_hook(after_forward)]
    sync()
    t_start = time.perf_counter()
    synthetic_data = generate_trajectories(
        model=model,
        dataloader=test_loader,
        num_steps=cfg["sampling"]["num_steps"],
        device=device,
        max_batches=-1,
        desc=desc,
        is_joint_model=is_joint_model,
        force_joint_conditioning=force_joint_conditioning,
    )
    sync()
    gen_seconds = time.perf_counter() - t_start
    for h in hooks:
        h.remove()
    n_sequences = len(synthetic_data["severities"])

    if is_joint_model:
        gt_sevs = np.array(synthetic_data["severities"])
        gen_sevs = np.array(synthetic_data["gen_severities"])
        test_label_acc = np.mean(gt_sevs == gen_sevs)
        print(f"Final Test Label Accuracy: {test_label_acc:.4f} ({np.sum(gt_sevs == gen_sevs)}/{len(gt_sevs)} matches)")

    print("\n--- PHASE 3: FINAL TEST EVALUATION & DISK STORAGE ---")
    synthetic_data_converted = format_and_convert(synthetic_data, cfg, is_joint_model=is_joint_model, save_to_disk=True)
    dist_metrics, vis_dir = evaluate_and_plot_distributions(
        synthetic_data_converted,
        min_z_travel=min_z_travel,
        is_joint_model=is_joint_model,
        step_name="Final Test",
        num_workers=num_workers,
        label_metrics_prefix="test_labels",
    )

    smpl_evaluator = SMPLEvaluator(fps=30, num_workers=num_workers)
    prefix_len = cfg["windowing"]["prefix_length"]

    # Slice to generated target frames and concatenate across the timeline
    target_gt = [p[:, prefix_len:] for p in synthetic_data["gt"]["pose"] if p.shape[1] > prefix_len]
    target_gen = [p[:, prefix_len:] for p in synthetic_data["gen"]["pose"] if p.shape[1] > prefix_len]

    flat_gt_pose = torch.cat(target_gt, dim=1)
    flat_gen_pose = torch.cat(target_gen, dim=1)

    mpjae_rad = smpl_evaluator.compute_mpjae(flat_gt_pose, flat_gen_pose)
    dist_metrics["test_metrics/Overall_MPJAE_deg"] = float(mpjae_rad * (180.0 / np.pi))

    if is_joint_model:
        dist_metrics["test_metrics/label_accuracy"] = test_label_acc

    # The test loader is sorted by length, so all sequences of a batch share the batch's forward calls
    dist_metrics["test_cost/gen_ms_per_sequence"] = 1000.0 * gen_seconds / max(n_sequences, 1)
    dist_metrics["test_cost/model_ms_per_sequence"] = 1000.0 * model_seconds[0] / max(n_sequences, 1)
    dist_metrics["test_cost/device"] = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    dist_metrics["test_cost/nfe_per_sequence"] = n_forward[0] / max(len(test_loader), 1)
    if cfg["training"].get("total_steps"):
        dist_metrics["test_cost/total_steps"] = float(cfg["training"]["total_steps"])

    # Same selection metric (W1 macro over classes 0-2) + class-3 normalized energy distance / noise floor as on eval
    tracker = SelectionMetricTracker(min_travel=min_z_travel)
    tracker.add_data_dict(synthetic_data, is_joint_model)
    test_dist = tracker.compute(prefix="test_dist")
    dist_metrics.update(test_dist)
    print("\n[Test Distribution Distances]")
    for k, v in test_dist.items():
        print(f"  {k}: {v:.4f}")

    return dist_metrics, vis_dir


def save_scalar_metrics(metrics, path):
    """Writes the scalar entries of a metrics dict to JSON (for offline aggregation of runs)."""
    scalars = {k: float(v) for k, v in metrics.items() if isinstance(v, (int, float, np.integer, np.floating))}
    scalars.update({k: v for k, v in metrics.items() if isinstance(v, str) and k.startswith("test_cost/")})
    with open(path, "w") as f:
        json.dump(scalars, f, indent=2, sort_keys=True)
    print(f"[Metrics] Saved {len(scalars)} scalar test metrics to: {path}")


def resolve_step_budget(cfg, steps_per_epoch):
    """training.total_steps -> epochs, warmup and validation intervals (in place). No-op when total_steps is unset.

    Generation modes have different epoch sizes (AR: 60-frame windows, one-shot: full sequences), so a fixed number
    of optimizer steps is the comparable budget. Warmup keeps the 30/350 fraction of the epoch-based protocol and
    `num_validations` validations are spread evenly over training; the heavy W&B callback runs at the end only.
    """
    t = cfg["training"]
    if not t.get("total_steps"):
        return
    epochs = max(1, math.ceil(t["total_steps"] / max(steps_per_epoch, 1)))
    t["epochs"] = epochs
    t["warmup_epochs"] = max(1, round(epochs * 30 / 350))
    t["val_interval"] = max(1, epochs // t.get("num_validations", 35))
    t["wandb_val_interval"] = epochs
    t["wandb_eval_epochs"] = wandb_eval_epochs(epochs, t["val_interval"], t.get("wandb_eval_points", 2))
    print(
        f"[Budget] {t['total_steps']} steps / {steps_per_epoch} steps per epoch -> {epochs} epochs "
        f"(warmup {t['warmup_epochs']}, validation every {t['val_interval']}, "
        f"W&B evaluation at epochs 0 + {t['wandb_eval_epochs']})"
    )


def wandb_eval_epochs(epochs, val_interval, points):
    """Epochs of the heavy W&B evaluation, besides the untrained baseline (epoch 0).

    These are `points` - 1 validation epochs spread evenly up to the last validation. Lightning validates only at
    multiples of `val_interval`, so the last epoch itself may have no validation. `points=3` gives start, middle and
    end.
    """
    if points <= 1:
        return []
    last = (epochs // val_interval) * val_interval
    n_vals = last // val_interval
    return sorted({max(1, round(n_vals * k / (points - 1))) * val_interval for k in range(1, points)})


def apply_auto_resume(cfg, out_dir_path):
    """Continues an interrupted run (`training.auto_resume`).

    If a previous attempt stopped before writing its final metrics file, training resumes from
    checkpoints/last.ckpt: weights, optimizer, epoch and the W&B run.
    """
    t = cfg["training"]
    final = out_dir_path / ("val_metrics.json" if t.get("skip_test") else "test_metrics.json")
    last = out_dir_path / "checkpoints" / "last.ckpt"
    id_file = out_dir_path / "wandb_run_id.txt"
    if t.get("resume_checkpoint"):
        return  # an explicit resume (e.g. from the best checkpoint after a divergence) wins over last.ckpt
    if t.get("auto_resume") and last.exists() and not final.exists():
        # Never continue a checkpoint trained under another step budget (its LR schedule and epoch count differ)
        saved = torch.load(last, map_location="cpu", weights_only=False).get("hyper_parameters", {}).get("cfg", {})
        saved_budget = saved.get("training", {}).get("total_steps")
        if saved_budget != t.get("total_steps"):
            raise RuntimeError(
                f"[Auto-resume] {last} was trained with total_steps={saved_budget}, this run uses "
                f"{t.get('total_steps')}. Move {out_dir_path} aside to start over."
            )
        t["resume_checkpoint"] = str(last)
        t["resume_trainer_state"] = True
        t["resume_wandb_id"] = id_file.read_text().strip() if id_file.exists() else None
        print(f"[Auto-resume] Continuing from {last} (W&B run {t['resume_wandb_id']})")


def save_validation_metrics(model, eval_loader, best_ckpt, train_metrics, path):
    """skip_test runs: validate the selected checkpoint without logger/callbacks and store its scalar metrics."""
    model_class = type(model)
    if best_ckpt and Path(best_ckpt).exists():
        model = model_class.load_from_checkpoint(str(best_ckpt), cfg=model.cfg, weights_only=False)
    trainer = pl.Trainer(
        logger=False,
        callbacks=[],
        enable_progress_bar=False,
        precision="bf16-mixed",
        accelerator="auto",
        devices=1,
        enable_checkpointing=False,
    )
    trainer.validate(model, dataloaders=eval_loader, verbose=False)
    metrics = {
        **train_metrics,
        **{k: v.item() if torch.is_tensor(v) else v for k, v in trainer.callback_metrics.items()},
    }
    save_scalar_metrics(metrics, path)


def main(cfg):
    """Trains one model, selects the best checkpoint and evaluates it on the test set.

    In overfit mode the test phase is skipped. With `training.skip_test` the best checkpoint is validated on the
    eval split instead of being tested.

    Args:
        cfg: Experiment config, as returned by load_config.
    """
    # Seeds model init, sampling noise and data order; the patient split has its own split_seed
    pl.seed_everything(cfg["training"].get("seed", 0), workers=True)

    model_name = cfg["model"].get("name", "GenerativeModel")
    wandb_group = cfg["training"].get("wandb_group", model_name)

    is_joint_model = cfg["model"].get("is_joint_model", False)
    overfit_severity_class = cfg["training"].get("overfit_severity_class", -1)
    epochs = cfg["training"]["epochs"]
    gradient_clip_val = cfg["training"].get("gradient_clip_val", 1.0)

    out_dir_path = Path(cfg["paths"]["output_dir"])
    out_dir_path.mkdir(parents=True, exist_ok=True)

    local_wandb_dir = Path(os.environ.get("WANDB_DIR", "/content/wandb_runtime"))
    local_wandb_dir.mkdir(parents=True, exist_ok=True)

    apply_auto_resume(cfg, out_dir_path)

    # optionally load model and trainer state from checkpoint
    resume_ckpt = cfg["training"].get("resume_checkpoint", None)
    resume_trainer_state = cfg["training"].get("resume_trainer_state", False)
    wandb_run_id = cfg["training"].get("resume_wandb_id", None)
    is_resuming = bool(resume_ckpt and resume_trainer_state and wandb_run_id)

    run = wandb.init(
        project="thesis",
        name=model_name,
        group=wandb_group,
        dir=str(local_wandb_dir),
        config=cfg,
        id=wandb_run_id if is_resuming else None,
        resume="allow" if is_resuming else None,
    )
    wandb_logger = WandbLogger(experiment=run)
    (out_dir_path / "wandb_run_id.txt").write_text(run.id)  # lets auto_resume continue this W&B run

    print(f"\nStarting model train-test pipeline for '{model_name}' (Joint Model: {is_joint_model})...")
    print(f"Allocated vCPUs: {os.cpu_count()}")

    model_class = ConditionalBaselineModel if not is_joint_model else JointBaselineModel

    train_loader = get_dataloader(cfg, mode="train")
    normalizer = train_loader.dataset.normalizer
    eval_loader = get_dataloader(cfg, mode="eval", normalizer=normalizer)
    test_loader = get_dataloader(cfg, mode="test", normalizer=normalizer)

    cfg["normalizer"] = normalizer

    # Optional step budget (sets epochs / warmup / validation intervals before the model reads them)
    resolve_step_budget(cfg, len(train_loader))
    epochs = cfg["training"]["epochs"]
    run.config.update(
        {
            k: cfg["training"].get(k)
            for k in ("epochs", "warmup_epochs", "val_interval", "wandb_val_interval", "wandb_eval_epochs")
        },
        allow_val_change=True,
    )

    # Load model from checkpoint if specified, otherwise initialize a new model
    if resume_ckpt:
        ckpt_path = Path(resume_ckpt)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"[Resume Error] Checkpoint file not found at: {ckpt_path.resolve()}")
        print(f"\n[RESUME] Loading model weights from: {ckpt_path}\n")
        model = model_class.load_from_checkpoint(str(ckpt_path), cfg=cfg, weights_only=False)
    else:
        model = model_class(cfg)

    if hasattr(model, "backbone") and cfg["training"].get("compile_backbone", True):
        model.backbone = torch.compile(model.backbone)
        print("[Torch Compile] Successfully compiled model backbone.")

    log_interval = cfg["training"].get("log_interval", 5)
    val_interval = cfg["training"].get("val_interval", 10)
    wandb_val_interval = cfg["training"].get("wandb_val_interval", 50)

    print_callback = EpochAndValPrintCallback(train_interval=log_interval, val_interval=val_interval)
    wandb_eval_callback = WandBEvaluationCallback(
        cfg=cfg, eval_interval=wandb_val_interval, eval_epochs=cfg["training"].get("wandb_eval_epochs")
    )

    # Optional periodic checkpoints (weights only), next to best and last: for figures of the model during training
    every_n_steps = cfg["training"].get("checkpoint_every_n_steps", 0)
    periodic_ckpt = (
        [
            ModelCheckpoint(
                dirpath=str(out_dir_path / "checkpoints" / "periodic"),
                filename="step-{step}",
                every_n_train_steps=every_n_steps,
                save_top_k=-1,
                save_weights_only=True,
                auto_insert_metric_name=False,
            )
        ]
        if every_n_steps
        else []
    )

    # Checkpoint selection: macro-averaged standardized W1 over severity classes 0-2 (lower is better)
    checkpoint_callback = ModelCheckpoint(
        monitor="val_dist/norm_w1_macro",
        mode="min",
        save_top_k=1,
        save_last=True,
        dirpath=str(out_dir_path / "checkpoints"),
        filename="best-{epoch:02d}",
        auto_insert_metric_name=False,
    )

    trainer = pl.Trainer(
        logger=wandb_logger,
        callbacks=[print_callback, checkpoint_callback, wandb_eval_callback, *periodic_ckpt],
        enable_progress_bar=False,
        max_epochs=epochs,
        max_steps=cfg["training"].get("max_steps")
        or -1,  # optional early stop; the LR schedule still follows total_steps
        precision="bf16-mixed",
        gradient_clip_val=gradient_clip_val,
        accelerator="auto",
        devices=1,
        check_val_every_n_epoch=val_interval,
        limit_train_batches=cfg["training"].get("limit_train_batches", None),  # % of train data per epoch
        limit_val_batches=cfg["training"].get("limit_val_batches", None),  # % of val data per epoch
    )

    if not (resume_ckpt and resume_trainer_state):
        print("\n--- PHASE 0: BASELINE EVALUATION ---")
        trainer.validate(model, dataloaders=eval_loader, verbose=False)
    else:
        print("\n[RESUME] Skipping Phase 0 Baseline Evaluation. Already completed.")

    print("\n--- PHASE 1: TRAINING ---")
    fit_ckpt_path = str(resume_ckpt) if (resume_ckpt and resume_trainer_state) else None
    trainer.fit(
        model, train_dataloaders=train_loader, val_dataloaders=eval_loader, ckpt_path=fit_ckpt_path, weights_only=False
    )

    final_ckpt_path = out_dir_path / "checkpoints" / f"final_completed_epoch_{epochs}.ckpt"
    trainer.save_checkpoint(str(final_ckpt_path))
    print(f"[Checkpoint] Successfully saved final epoch checkpoint to: {final_ckpt_path}")

    best_model_path = checkpoint_callback.best_model_path
    target_ckpt = best_model_path if (best_model_path and Path(best_model_path).exists()) else resume_ckpt

    if cfg["training"].get("skip_test", False):
        # Short tuning runs (e.g. the alpha_label sweep): select on the eval split only, never touch the test set
        print("\n--- PHASE 2: VALIDATION OF THE SELECTED CHECKPOINT (test skipped) ---")
        train_metrics = {
            k: v.item() if torch.is_tensor(v) else v
            for k, v in trainer.callback_metrics.items()
            if k.startswith("train/")
        }
        save_validation_metrics(model, eval_loader, target_ckpt, train_metrics, out_dir_path / "val_metrics.json")
        run.finish()
        print("\nPipeline Finished Successfully!")
        return

    print("\n--- PHASE 2: DATASET GENERATION ---")
    if overfit_severity_class == -1:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        if target_ckpt and Path(target_ckpt).exists():
            print(f"Loading checkpoint from: {target_ckpt}")
            best_model = model_class.load_from_checkpoint(str(target_ckpt), cfg=cfg, weights_only=False).to(device)
        else:
            best_model = model.to(device)

        dist_metrics, vis_dir = run_test_evaluation(best_model, test_loader, cfg, is_joint_model, device)
        save_scalar_metrics(dist_metrics, out_dir_path / "test_metrics.json")  # keeps all per-class label scalars
        dist_metrics = without_per_class_label_metrics(dist_metrics)  # W&B: overall label metrics + summary figure

        # Subdivide test visuals
        for img_path in vis_dir.glob("*.png"):
            stem = img_path.stem
            if "stationary" in stem:
                dist_metrics[f"test_stationary/{stem}"] = wandb.Image(str(img_path))
            elif "sequence_length" in stem:
                dist_metrics[f"test_sequence_length/{stem}"] = wandb.Image(str(img_path))
            elif "smpl" in stem:
                dist_metrics[f"test_smpl/{stem}"] = wandb.Image(str(img_path))
            elif "h36m" in stem:
                dist_metrics[f"test_h36m/{stem}"] = wandb.Image(str(img_path))
            else:
                dist_metrics[f"test_visuals/{stem}"] = wandb.Image(str(img_path))

        # explicitly tag epoch and log to wandb
        dist_metrics["epoch"] = epochs
        run.log(dist_metrics)
    else:
        print("[OVERFIT MODE] Skipping Test Generation and Evaluation.")

    run.finish()
    print("\nPipeline Finished Successfully!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train + test pipeline")
    parser.add_argument("--config", default=CONFIG_PATH)
    main(load_config(parser.parse_args().config))
