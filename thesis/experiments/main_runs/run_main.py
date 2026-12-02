"""Trains the main models of the thesis and runs the alpha_label sweep, on top of `protocol.yaml`.

Main runs (`--group main`) train for a fixed budget of 50k optimizer steps (autoregressive and one-shot training
have different epoch sizes), validate 35 times, and resume automatically after a disconnect:
  cond_oneshot   conditional model, one-shot generation
  joint_oneshot  joint model (motion and label), one-shot generation, with the alpha_label chosen by the sweep
  cond_ar        conditional model, autoregressive rollout

The sweep (`--group sweep`) trains the joint one-shot model with 5 alpha_label values x 3 seeds for 10k steps
each. Runs are selected on the eval split only; there is no test phase and `val_metrics.json` is written.

Each run writes its checkpoints, metrics file and saved test generations to
thesis/data/processed/Main-<name>/. A run whose metrics file exists is skipped, and an interrupted run resumes
from `last.ckpt`.

Usage (from the repository root):
  python -m thesis.experiments.main_runs.run_main --list
  python -m thesis.experiments.main_runs.run_main --smoke --group main     # tiny end-to-end check
  python -m thesis.experiments.main_runs.run_main --group sweep            # about 20 min per run
  python -m thesis.experiments.main_runs.run_main --name cond_oneshot      # about 2.5 h per run
  python -m thesis.experiments.main_runs.run_main --name joint_oneshot --alpha_label 0.005
  python -m thesis.experiments.main_runs.run_main --name cond_ar
  python -m thesis.experiments.main_runs.run_main --name cond_oneshot --resume_from best   # after a divergence
"""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

from thesis.experiments.ablations.run_ablation import build_cfg, metrics_path
from thesis.experiments.common import DEFAULT_CONFIG, apply_overrides
from thesis.src.utils.pipeline_utils import load_config

RUN_PREFIX = "Main"
WANDB_GROUP = "main-runs"

MAIN_PROTOCOL = {
    # 50k steps: a 100k-step cond_oneshot run diverged twice after ~60k steps; validation W1 had plateaued by ~40k
    "training.total_steps": 50_000,
    "training.num_validations": 35,
    "training.auto_resume": True,
    "training.alpha_label": 0.005,  # joint model only: the value chosen by the sweep (--alpha_label overrides)
    # Skips optimizer steps with a gradient spike (no-op in a run without spikes) and stops a diverged run
    "training.grad_spike_factor": 10.0,
    "training.wandb_eval_points": 3,  # anchor plots at the start, halfway and at the end
    "training.paper_figures": True,  # anchor plots and GIFs ready for the thesis
    "training.checkpoint_every_n_steps": 10_000,  # weights at 10k, 20k, ... for figures of the model during training
}
MAIN_RUNS = {
    "cond_oneshot": {},
    "joint_oneshot": {"model.is_joint_model": True},
    "cond_ar": {"model.generation_mode": "ar_rollout"},
}

SWEEP_PROTOCOL = {
    **MAIN_PROTOCOL,
    "model.is_joint_model": True,
    "training.total_steps": 10_000,
    "training.num_validations": 10,
    "training.skip_test": True,
    "training.wandb_eval_points": 2,
    "training.paper_figures": False,
    "training.checkpoint_every_n_steps": 0,
}
SWEEP_ALPHAS = (0.005, 0.01, 0.025, 0.05, 0.15)
SWEEP_SEEDS = (0, 1, 2)
# Seed-major order, so an interrupted sweep still has complete seeds. Seed 0 keeps the original names (alpha_0.01);
# :g keeps 0.005 / 0.025 distinct
SWEEP_RUNS = {
    f"alpha_{a:g}" + (f"_s{s}" if s else ""): {"training.alpha_label": a, "training.seed": s}
    for s in SWEEP_SEEDS
    for a in SWEEP_ALPHAS
}

GROUPS = {"main": (MAIN_RUNS, MAIN_PROTOCOL), "sweep": (SWEEP_RUNS, SWEEP_PROTOCOL)}
# Smoke: the epoch-based smoke budget of run_ablation, so the step budget must be off
SMOKE_EXTRA = {"training.total_steps": None}


def group_of(name):
    """Name of the group ('main' or 'sweep') that contains the run `name`."""
    return next(g for g, (runs, _) in GROUPS.items() if name in runs)


def build_main_cfg(base_cfg, name, smoke=False, alpha_label=None):
    """Builds the config of one run: protocol.yaml, the protocol of its group and the run's own overrides.

    `alpha_label` replaces the value of `joint_oneshot` (the value chosen by the sweep).
    """
    runs, protocol = GROUPS[group_of(name)]
    cfg = build_cfg(base_cfg, name, smoke, runs=runs, protocol=protocol, run_prefix=RUN_PREFIX, wandb_group=WANDB_GROUP)
    if alpha_label is not None and name == "joint_oneshot":
        cfg["training"]["alpha_label"] = alpha_label
    if smoke:
        apply_overrides(cfg, SMOKE_EXTRA)
    return cfg


def main():
    """Runs one run (`--name`) or a whole group (`--group`, each run in its own process), or lists them (`--list`)."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--name", choices=sorted({**MAIN_RUNS, **SWEEP_RUNS}))
    parser.add_argument("--group", choices=sorted(GROUPS), help="Run every run of a group, each in its own process")
    parser.add_argument(
        "--alpha_label", type=float, default=None, help="alpha_label for joint_oneshot (from the sweep)"
    )
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="Tiny end-to-end check, writes to separate '-smoke' dirs")
    parser.add_argument(
        "--resume_from",
        default=None,
        help="Continue --name from this checkpoint with its optimizer/scheduler/epoch state, e.g. after "
        "a divergence. 'best' = checkpoints/best-*.ckpt. The diverged last.ckpt is renamed.",
    )
    args = parser.parse_args()

    base_cfg = load_config(args.config)

    if args.list or not (args.name or args.group):
        for group, (runs, _) in GROUPS.items():
            for name, overrides in runs.items():
                done = metrics_path(build_main_cfg(base_cfg, name)).exists()
                print(f"  {'[done]' if done else '[todo]'} {name:<17} ({group}) {overrides}")
        return

    if args.group:
        for name in GROUPS[args.group][0]:
            if metrics_path(build_main_cfg(base_cfg, name, args.smoke)).exists():
                print(f"[Main] Skipping '{name}' (finished)")
                continue
            print(f"\n[Main] ===== {name} =====")
            cmd = [
                sys.executable,
                "-m",
                "thesis.experiments.main_runs.run_main",
                "--name",
                name,
                "--config",
                args.config,
            ]
            if args.alpha_label is not None:
                cmd += ["--alpha_label", str(args.alpha_label)]
            subprocess.run(cmd + (["--smoke"] if args.smoke else []), check=False)
        return

    cfg = build_main_cfg(base_cfg, args.name, args.smoke, args.alpha_label)
    if metrics_path(cfg).exists():
        print(f"[Main] Skipping '{args.name}' (finished: {metrics_path(cfg)})")
        return
    if args.resume_from:
        set_explicit_resume(cfg, args.resume_from)
    from thesis.src.run_pipeline import main as run_pipeline_main  # heavy imports only when training

    run_pipeline_main(cfg)


def set_explicit_resume(cfg, resume_from):
    """Resumes from a chosen checkpoint (full trainer state) in a new W&B run.

    W&B cannot log steps that go backwards. `last.ckpt` is renamed, so that a later auto-resume continues the new
    attempt and never the diverged one.
    """
    ckpt_dir = Path(cfg["paths"]["output_dir"]) / "checkpoints"
    if resume_from == "best":
        candidates = sorted(ckpt_dir.glob("best-*.ckpt"))
        if len(candidates) != 1:
            raise FileNotFoundError(
                f"[Main] Expected one best-*.ckpt in {ckpt_dir}, found {[c.name for c in candidates]}"
            )
        ckpt = candidates[0]
    else:
        ckpt = Path(resume_from)
    if not ckpt.exists():
        raise FileNotFoundError(f"[Main] Checkpoint not found: {ckpt}")

    last = ckpt_dir / "last.ckpt"
    if last.exists() and last.resolve() != ckpt.resolve():
        last.replace(ckpt_dir / "last_before_resume.ckpt")
        # A disconnect before the first new checkpoint then auto-resumes from here, not from scratch
        shutil.copy2(ckpt, last)
        print(f"[Main] Kept the old last.ckpt as last_before_resume.ckpt; last.ckpt = {ckpt.name}")
    cfg["training"].update(resume_checkpoint=str(ckpt), resume_trainer_state=True, resume_wandb_id=None)
    print(f"[Main] Resuming from {ckpt}")


if __name__ == "__main__":
    main()
