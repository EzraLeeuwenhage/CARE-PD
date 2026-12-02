"""Runs shortened, single-seed ablations of the class-conditional one-shot spatiotemporal model.

Every run starts from thesis/experiments/protocol.yaml (the complete reference configuration, independent of the
dev configs), then the run's own overrides are applied. Each run writes <output_dir>/test_metrics.json via the normal
pipeline; runs whose test_metrics.json already exists are skipped, so `--all` can simply be re-launched
after a Colab disconnect. With `--all`, every run is a separate process (clean GPU memory, own W&B run).

Stationary oversampling (one-shot training samples, still prefix = prefix speed < 0.131 m/s):
  factor 1  -> stationary_x1    : most still-prefix samples start moving (data base rate)
  factor 5  -> reference        : P(stay still | still prefix) ~ 50%
  factor 16 -> high_stationary  : Strictly_Stationary samples (416) ~ Gait_Initiation samples (412), P ~ 76%

Usage:
  python -m thesis.experiments.ablations.run_ablation --list
  python -m thesis.experiments.ablations.run_ablation --smoke --name ref_s0        # tiny end-to-end check (minutes)
  python -m thesis.experiments.ablations.run_ablation --name no_prefix_cond
  python -m thesis.experiments.ablations.run_ablation --all                        # core runs
  python -m thesis.experiments.ablations.run_ablation --name backbone_mlp          # optional run
"""

import argparse
import copy
import subprocess
import sys
from pathlib import Path

from thesis.experiments.common import DEFAULT_CONFIG, apply_overrides, repo_path
from thesis.src.utils.pipeline_utils import load_config

RUN_PREFIX = "Ablation-Cond-OneShot"
WANDB_GROUP = "ablations-cond-oneshot"

# Core runs (`--all`): dotted overrides on top of protocol.yaml
ABLATIONS = {
    "ref_s0": {},
    "ref_s1": {"training.seed": 1},
    "no_prefix_cond": {"model.use_prefix_conditioning": False},
    "adaptive_prior": {"training.prior_type": "adaptive"},
    # (no 'no_cumsum' run: use_cumsum_prior only acts on the absolute root representation; with root
    #  velocities the velocity noise is i.i.d. per frame and integrated to positions in every variant)
    "no_oversampling": {"training.strata_oversampling": False},
    "stationary_x1": {"training.stationary_oversample_factor": 1},
    "high_stationary": {"training.stationary_oversample_factor": 16},
    "uniform_weights": {"training.kinematic_pose_weights": False},
}

# Optional runs (only via --name): backbone swap with everything else identical
OPTIONAL_ABLATIONS = {
    "backbone_mlp": {"model.backbone_type": "mlp", "model.hidden_dim": 1024},
}
ALL_RUNS = {**ABLATIONS, **OPTIONAL_ABLATIONS}

# Tiny end-to-end check: 1 epoch on 2 batches, validation + baseline callback on 1-2 batches, 2 ODE steps
SMOKE_OVERRIDES = {
    "training.epochs": 1,
    "training.limit_train_batches": 2,
    "training.limit_val_batches": 2,
    "training.val_interval": 1,
    "training.eval_batches": 1,
    "training.wandb_val_interval": 10**6,
    "sampling.num_steps": 2,
    "training.num_workers": 0,
    "training.compile_backbone": False,  # torch.compile needs a C++ toolchain (absent on Windows); speed only
}


def build_cfg(base_cfg, name, smoke=False, runs=None, protocol=None, run_prefix=RUN_PREFIX, wandb_group=WANDB_GROUP):
    """protocol.yaml (base_cfg) -> optional extra protocol (e.g. the main runs) -> the run's overrides -> smoke."""
    runs = ALL_RUNS if runs is None else runs
    cfg = copy.deepcopy(base_cfg)
    apply_overrides(cfg, protocol or {})
    apply_overrides(cfg, runs[name])
    if smoke:
        apply_overrides(cfg, SMOKE_OVERRIDES)
    run_name = f"{run_prefix}-{name}" + ("-smoke" if smoke else "")
    cfg["model"]["name"] = run_name
    # CARE-PD/thesis/data/processed/<run_name>/ (checkpoints/, test_metrics.json, saved test generations)
    cfg["paths"]["output_dir"] = str(repo_path(base_cfg["paths"]["output_dir"]).parent / run_name)
    cfg["training"]["wandb_group"] = wandb_group + ("-smoke" if smoke else "")
    return cfg


def metrics_path(cfg):
    """The file a finished run leaves behind (val_metrics.json for validation-only tuning runs)."""
    name = "val_metrics.json" if cfg["training"].get("skip_test") else "test_metrics.json"
    return Path(cfg["paths"]["output_dir"]) / name


def main():
    """Lists the runs (`--list`), or runs one (`--name`) or all core runs (`--all`), each in its own process."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--name", choices=sorted(ALL_RUNS))
    parser.add_argument("--all", action="store_true", help="Run all core ablations (not the optional ones)")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="Tiny end-to-end check, writes to a separate '-smoke' dir")
    args = parser.parse_args()

    base_cfg = load_config(args.config)

    if args.list or not (args.name or args.all):
        for name, overrides in ALL_RUNS.items():
            done = metrics_path(build_cfg(base_cfg, name)).exists()
            tag = "optional" if name in OPTIONAL_ABLATIONS else "core"
            print(f"  {'[done]' if done else '[todo]'} {name:<16} ({tag}) {overrides}")
        return

    if args.all:
        for name in ABLATIONS:
            if metrics_path(build_cfg(base_cfg, name, args.smoke)).exists():
                print(f"[Ablation] Skipping '{name}' (test_metrics.json exists)")
                continue
            print(f"\n[Ablation] ===== {name} =====")
            cmd = [
                sys.executable,
                "-m",
                "thesis.experiments.ablations.run_ablation",
                "--name",
                name,
                "--config",
                args.config,
            ]
            subprocess.run(cmd + (["--smoke"] if args.smoke else []), check=False)
        return

    cfg = build_cfg(base_cfg, args.name, args.smoke)
    if metrics_path(cfg).exists():
        print(f"[Ablation] Skipping '{args.name}' (test_metrics.json exists)")
        return
    from thesis.src.run_pipeline import main as run_pipeline_main  # heavy imports only when training

    run_pipeline_main(cfg)


if __name__ == "__main__":
    main()
