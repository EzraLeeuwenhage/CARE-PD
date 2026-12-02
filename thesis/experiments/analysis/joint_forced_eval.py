"""Motion precision of the joint model with the true severity fixed (`force_joint_conditioning`).

The joint model's own test phase generates the label together with the motion. Here the label is fixed to the
GT severity for the whole generation, so the motion is directly comparable with the conditional model, which
also receives the GT label: any remaining difference comes from joint training, not from wrong labels.

Also stores the quality of the label head itself (`test_oracle_labels/*`): the joint model used as a classifier,
with the motion on the GT path (`classify_with_oracle_motion`), next to the label metrics of free generation.

Output: thesis/data/processed/Main-joint_oneshot/forced/{test_metrics.json, saved test generations, plots}
Usage: python -m thesis.experiments.analysis.joint_forced_eval [--ckpt PATH] [--smoke]
"""

import argparse
from pathlib import Path

import pytorch_lightning as pl

from thesis.experiments.analysis.label_counterfactual import find_checkpoint
from thesis.experiments.common import DEFAULT_CONFIG, get_device
from thesis.experiments.main_runs.run_main import build_main_cfg


def main():
    """Generates the test sequences with the label fixed, evaluates them and classifies the ground-truth motion."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--ckpt", default=None, help="Checkpoint (default: best-*.ckpt of Main-joint_oneshot)")
    parser.add_argument("--smoke", action="store_true", help="Use the smoke run of joint_oneshot")
    args = parser.parse_args()

    import torch

    from thesis.src.dataloader import get_dataloader
    from thesis.src.model_joint import JointBaselineModel
    from thesis.src.run_pipeline import run_test_evaluation, save_scalar_metrics
    from thesis.src.sample import classify_with_oracle_motion
    from thesis.src.utils.pipeline_utils import load_config

    cfg = build_main_cfg(load_config(args.config), "joint_oneshot", smoke=args.smoke)
    ckpt = Path(args.ckpt) if args.ckpt else find_checkpoint(cfg)
    out_dir = Path(cfg["paths"]["output_dir"]) / "forced"
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg["paths"]["output_dir"] = str(out_dir)  # saved generations must not overwrite the free-label ones
    print(f"[Joint forced] ckpt={ckpt} -> {out_dir}")

    pl.seed_everything(cfg["training"].get("seed", 0), workers=True)
    train_loader = get_dataloader(cfg, mode="train")  # only for the training normalizer
    cfg["normalizer"] = train_loader.dataset.normalizer
    test_loader = get_dataloader(cfg, mode="test", normalizer=cfg["normalizer"])

    device = get_device()
    model = JointBaselineModel.load_from_checkpoint(str(ckpt), cfg=cfg, weights_only=False).to(device)
    metrics, _ = run_test_evaluation(
        model,
        test_loader,
        cfg,
        is_joint_model=True,
        device=device,
        desc="Joint model, GT label fixed",
        force_joint_conditioning=True,
    )
    # Label head on its own: the joint model as a classifier with the motion on the GT path (no motion feedback)
    torch.manual_seed(cfg["training"].get("seed", 0))
    oracle, _ = classify_with_oracle_motion(
        model, test_loader, cfg["sampling"]["num_steps"], device, prefix="test_oracle_labels"
    )
    metrics.update(oracle)
    save_scalar_metrics(metrics, out_dir / "test_metrics.json")


if __name__ == "__main__":
    main()
