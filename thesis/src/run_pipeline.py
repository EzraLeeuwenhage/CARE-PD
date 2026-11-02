import os
import argparse
import json
import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)

import numpy as np
from pathlib import Path

import torch
torch.set_float32_matmul_precision('high')

from thesis.src.dataloader import get_dataloader, MotionNormalizer

if hasattr(torch.serialization, "add_safe_globals"):
    torch.serialization.add_safe_globals([MotionNormalizer])

import wandb
import pytorch_lightning as pl
from pytorch_lightning.loggers import WandbLogger
from pytorch_lightning.callbacks import ModelCheckpoint

from thesis.src.callbacks import EpochAndValPrintCallback, WandBEvaluationCallback
from thesis.src.model_conditional import ConditionalBaselineModel
from thesis.src.model_joint import JointBaselineModel
from thesis.src.evaluate_smpl import SMPLEvaluator
from thesis.src.sample import generate_trajectories
from thesis.src.utils.selection_metrics import SelectionMetricTracker
from thesis.src.utils.pipeline_utils import (
    load_config, format_and_convert, evaluate_and_plot_distributions, without_per_class_label_metrics
)

CONFIG_PATH = "thesis/configs/spatiotemporal_3d.yaml"


def run_test_evaluation(model, test_loader, cfg, is_joint_model, device, desc="Generating Final Test Set"):
    """Generates one sample per test sequence with `model` and computes all final test metrics.

    Shared by the training pipeline and the experiment scripts (e.g. the prior-only baseline), so every
    reported test number goes through the exact same path. Returns (scalar + image-free metrics, vis_dir).
    """
    min_z_travel = cfg['windowing'].get('min_z_travel', 0.5)
    num_workers = cfg['training'].get('num_workers', 4)

    synthetic_data = generate_trajectories(
        model=model, dataloader=test_loader, num_steps=cfg['sampling']['num_steps'],
        device=device, max_batches=-1, desc=desc, is_joint_model=is_joint_model,
    )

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
    prefix_len = cfg['windowing']['prefix_length']

    # Slice to generated target frames and concatenate across the timeline
    target_gt = [p[:, prefix_len:] for p in synthetic_data["gt"]["pose"] if p.shape[1] > prefix_len]
    target_gen = [p[:, prefix_len:] for p in synthetic_data["gen"]["pose"] if p.shape[1] > prefix_len]

    flat_gt_pose = torch.cat(target_gt, dim=1)
    flat_gen_pose = torch.cat(target_gen, dim=1)

    mpjae_rad = smpl_evaluator.compute_mpjae(flat_gt_pose, flat_gen_pose)
    dist_metrics["test_metrics/Overall_MPJAE_deg"] = float(mpjae_rad * (180.0 / np.pi))

    if is_joint_model:
        dist_metrics["test_metrics/label_accuracy"] = test_label_acc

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
    with open(path, 'w') as f:
        json.dump(scalars, f, indent=2, sort_keys=True)
    print(f"[Metrics] Saved {len(scalars)} scalar test metrics to: {path}")


def main(cfg):
    # Seeds model init, sampling noise and data order; the patient split has its own split_seed
    pl.seed_everything(cfg['training'].get('seed', 0), workers=True)

    model_name = cfg['model'].get('name', 'GenerativeModel')
    wandb_group = cfg['training'].get('wandb_group', model_name)

    is_joint_model = cfg['model'].get('is_joint_model', False)
    min_z_travel = cfg['windowing'].get('min_z_travel', 0.5)
    overfit_severity_class = cfg['training'].get('overfit_severity_class', -1)
    epochs = cfg['training']['epochs']
    num_workers = cfg['training'].get('num_workers', 4)
    gradient_clip_val = cfg['training'].get('gradient_clip_val', 1.0)

    out_dir_path = Path(cfg['paths']['output_dir'])
    out_dir_path.mkdir(parents=True, exist_ok=True)

    local_wandb_dir = Path(os.environ.get("WANDB_DIR", "/content/wandb_runtime"))
    local_wandb_dir.mkdir(parents=True, exist_ok=True)

    # optionally load model and trainer state from checkpoint
    resume_ckpt = cfg['training'].get('resume_checkpoint', None)
    resume_trainer_state = cfg['training'].get('resume_trainer_state', False)
    wandb_run_id = cfg['training'].get('resume_wandb_id', None)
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

    print(f"\nStarting model train-test pipeline for '{model_name}' (Joint Model: {is_joint_model})...")
    print(f"Allocated vCPUs: {os.cpu_count()}")

    model_class = ConditionalBaselineModel if not is_joint_model else JointBaselineModel

    train_loader = get_dataloader(cfg, mode='train')
    normalizer = train_loader.dataset.normalizer
    eval_loader = get_dataloader(cfg, mode='eval', normalizer=normalizer)
    test_loader = get_dataloader(cfg, mode='test', normalizer=normalizer)

    cfg['normalizer'] = normalizer

    # Load model from checkpoint if specified, otherwise initialize a new model
    if resume_ckpt:
        ckpt_path = Path(resume_ckpt)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"[Resume Error] Checkpoint file not found at: {ckpt_path.resolve()}")
        print(f"\n[RESUME] Loading model weights from: {ckpt_path}\n")
        model = model_class.load_from_checkpoint(str(ckpt_path), cfg=cfg, weights_only=False)
    else:
        model = model_class(cfg)

    if hasattr(model, "backbone") and cfg['training'].get('compile_backbone', True):
        model.backbone = torch.compile(model.backbone)
        print("[Torch Compile] Successfully compiled model backbone.")
    
    log_interval = cfg['training'].get('log_interval', 5)
    val_interval = cfg['training'].get('val_interval', 10)
    wandb_val_interval = cfg['training'].get('wandb_val_interval', 50)

    print_callback = EpochAndValPrintCallback(train_interval=log_interval, val_interval=val_interval)
    wandb_eval_callback = WandBEvaluationCallback(cfg=cfg, eval_interval=wandb_val_interval)
    
    # Checkpoint selection: macro-averaged standardized W1 over severity classes 0-2 (lower is better)
    checkpoint_callback = ModelCheckpoint(
        monitor="val_dist/norm_w1_macro",
        mode="min",
        save_top_k=1,
        save_last=True,
        dirpath=str(out_dir_path / "checkpoints"),
        filename="best-{epoch:02d}",
        auto_insert_metric_name=False
    )

    trainer = pl.Trainer(
        logger=wandb_logger,
        callbacks=[print_callback, checkpoint_callback, wandb_eval_callback],
        enable_progress_bar=False,
        max_epochs=epochs,
        precision="bf16-mixed",                 # Solves attention overflows
        gradient_clip_val=gradient_clip_val,    # Solves gradient shocks
        accelerator="auto",
        devices=1,
        check_val_every_n_epoch=val_interval,
        limit_train_batches=cfg['training'].get('limit_train_batches', None),  # % of train data per epoch
        limit_val_batches=cfg['training'].get('limit_val_batches', None),    # % of val data per epoch
    )

    if not (resume_ckpt and resume_trainer_state):
        print("\n--- PHASE 0: BASELINE EVALUATION ---")
        trainer.validate(model, dataloaders=eval_loader, verbose=False)
    else:
        print("\n[RESUME] Skipping Phase 0 Baseline Evaluation. Already completed.")

    print("\n--- PHASE 1: TRAINING ---")
    fit_ckpt_path = str(resume_ckpt) if (resume_ckpt and resume_trainer_state) else None
    trainer.fit(
        model, 
        train_dataloaders=train_loader, 
        val_dataloaders=eval_loader, 
        ckpt_path=fit_ckpt_path, 
        weights_only=False
    )

    final_ckpt_path = out_dir_path / "checkpoints" / f"final_completed_epoch_{epochs}.ckpt"
    trainer.save_checkpoint(str(final_ckpt_path))
    print(f"[Checkpoint] Successfully saved final epoch checkpoint to: {final_ckpt_path}")

    print("\n--- PHASE 2: DATASET GENERATION ---")
    best_model_path = checkpoint_callback.best_model_path
    target_ckpt = best_model_path if (best_model_path and Path(best_model_path).exists()) else resume_ckpt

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