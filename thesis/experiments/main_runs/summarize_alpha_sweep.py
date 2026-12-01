"""
Exp 0: choose alpha_label (weight of the CTMC label loss: loss = (1 - a) * motion + a * label) from the sweep runs.

In free joint generation, motion and label quality are entangled: the label is read from generated motion that was
itself steered by the generated label. alpha weights the losses of the two heads, so each head is judged separately,
on the eval split, with the selected checkpoint of every run:
  M  motion head     norm W1 macro with the GT label fixed for the whole generation (force_joint_conditioning)
  L  label head      balanced accuracy / macro AUC of the joint model used as a classifier: labels generated while
                     the motion follows the training interpolant to the GT motion (classify_with_oracle_motion)
  C  coupled         free generation (from val_metrics.json): label balanced accuracy and norm W1 macro
L - C is the label accuracy lost through motion feedback.

Every alpha is trained with several seeds (run_main.SWEEP_SEEDS); metrics are averaged over the finished seeds.
Rule: the alpha with the best mean L (balanced accuracy) among those whose mean M is within the tolerance of the best
mean M; tolerance = max(W1_TOLERANCE, seed noise of M).
M and L are cached per run in <run dir>/decoupled_metrics.json (computed on first call; needs the checkpoints).

Output: thesis/results/alpha_sweep/{alpha_sweep_runs.csv (per run), alpha_sweep.csv (per alpha), alpha_sweep.png}
Usage: python -m thesis.experiments.main_runs.summarize_alpha_sweep [--config PATH] [--recompute]
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch

from thesis.experiments.ablations.run_ablation import metrics_path
from thesis.experiments.analysis.label_counterfactual import find_checkpoint
from thesis.experiments.common import DEFAULT_CONFIG, get_device, results_dir
from thesis.experiments.main_runs.run_main import SWEEP_RUNS, build_main_cfg
from thesis.src.utils.pipeline_utils import load_config

W1_TOLERANCE = 0.02
INK2, MUTED, GRID, BLUE, ORANGE, SURFACE = "#52514e", "#898781", "#e1e0d9", "#2a78d6", "#eb6834", "#fcfcfb"


def decoupled_metrics(cfg, eval_loader, device):
    """M (motion with the GT label fixed) and L (label head with the motion on the GT path) on the eval split."""
    from thesis.src.model_joint import JointBaselineModel
    from thesis.src.sample import classify_with_oracle_motion, generate_trajectories
    from thesis.src.utils.selection_metrics import SelectionMetricTracker

    model = JointBaselineModel.load_from_checkpoint(str(find_checkpoint(cfg)), cfg=cfg, weights_only=False).to(device)
    num_steps = cfg['sampling']['num_steps']
    torch.manual_seed(0)
    data = generate_trajectories(model, eval_loader, num_steps, device, is_joint_model=True,
                                 force_joint_conditioning=True, desc="Label fixed")
    tracker = SelectionMetricTracker(min_travel=cfg['windowing']['min_z_travel'])
    tracker.add_data_dict(data, is_joint_model=True)
    out = tracker.compute(prefix="val_fixed")
    torch.manual_seed(0)
    labels, _ = classify_with_oracle_motion(model, eval_loader, num_steps, device, prefix="val_oracle_labels")
    out.update(labels)
    return {k: float(v) for k, v in out.items()}


METRICS = {  # csv column: (source, key)
    "M_norm_w1_macro_label_fixed": ("dec", "val_fixed/norm_w1_macro"),
    "L_balanced_accuracy": ("dec", "val_oracle_labels/balanced_accuracy"),
    "L_macro_roc_auc": ("dec", "val_oracle_labels/macro_roc_auc"),
    "L_class3_recall": ("dec", "val_oracle_labels/class_3_recall"),
    "C_balanced_accuracy": ("free", "val_labels/balanced_accuracy"),
    "C_norm_w1_macro": ("free", "val_dist/norm_w1_macro"),
    "train_loss_label": ("free", "train/loss_label"),
    "train_loss_motion": ("free", "train/loss_motion"),
}


def aggregate(runs):
    """Per alpha: n_seeds and mean/std/min/max of every metric. Seed noise per metric: the per-alpha seed std,
    averaged over alphas (nan with a single seed)."""
    runs["feedback_loss_L_minus_C"] = runs.L_balanced_accuracy - runs.C_balanced_accuracy
    g = runs.groupby("alpha_label")[[*METRICS, "feedback_loss_L_minus_C"]]
    agg = pd.concat([g.mean().add_suffix("_mean"), g.std().add_suffix("_std"),
                     g.min().add_suffix("_min"), g.max().add_suffix("_max")], axis=1)
    agg.insert(0, "n_seeds", runs.groupby("alpha_label").size())
    noise = {c: agg[f"{c}_std"].mean() for c in ("M_norm_w1_macro_label_fixed", "L_balanced_accuracy")}
    return agg.reset_index(), noise


def select_alpha(agg, w1_noise):
    """Best mean L balanced accuracy among the alphas whose mean M is within the tolerance of the best mean M.
    The tolerance is W1_TOLERANCE or the seed noise of M, whichever is larger."""
    tol = max(W1_TOLERANCE, w1_noise)
    m = agg["M_norm_w1_macro_label_fixed_mean"]
    ok = agg[m <= m.min() + tol]
    return ok.loc[ok["L_balanced_accuracy_mean"].idxmax(), "alpha_label"], tol


def plot_sweep(runs, agg, choice, tol, out_path):
    """Seed mean per alpha (line), seed range (band) and single seeds (dots)."""
    a = agg.alpha_label
    panels = [
        ([("train_loss_label", "cross-entropy", BLUE)], "Training label loss (log)", None),
        ([("L_macro_roc_auc", "macro ROC AUC", ORANGE), ("L_balanced_accuracy", "balanced accuracy", BLUE)],
         "L. Label head on eval (motion on GT path)", None),
        ([("M_norm_w1_macro_label_fixed", "norm W1 macro", BLUE)], "M. Motion head on eval (GT label fixed)", "tol"),
        ([("C_balanced_accuracy", "free generation", BLUE)], "C. Label accuracy in free generation", "L"),
    ]
    n_seeds = int(agg.n_seeds.max())
    fig, axes = plt.subplots(1, 4, figsize=(18, 3.9))
    for ax, (series, title, extra) in zip(axes, panels):
        for col, lab, color in series:
            if n_seeds > 1:
                ax.fill_between(a, agg[f"{col}_min"], agg[f"{col}_max"], color=color, alpha=0.15, lw=0)
                ax.scatter(runs.alpha_label, runs[col], s=10, color=color, alpha=0.45, lw=0)
            ax.plot(a, agg[f"{col}_mean"], "o-", color=color, lw=2, ms=5, label=lab)
        if extra == "tol":
            ax.axhline(agg.M_norm_w1_macro_label_fixed_mean.min() + tol, color=MUTED, ls=":", lw=1,
                       label=f"best + {tol:.3f} (tolerance)")
        if extra == "L":
            ax.plot(a, agg.L_balanced_accuracy_mean, "s--", color=MUTED, lw=1.5, ms=4, label="motion on GT path (L)")
        if title.startswith("Training"):
            ax.set_yscale("log")
        ax.axvline(choice, color=INK2, ls=":", lw=1.2)
        ax.set_xscale("log")
        ax.set_xticks(a, [f"{v:g}" for v in a])
        ax.minorticks_off()
        ax.set_xlabel("alpha_label (log scale)")
        ax.set_title(title, loc="left", fontweight="bold", fontsize=10)
        ax.legend(fontsize=8)
        ax.grid(color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def plot_paper(runs, agg, choice, tol, out_dir):
    """Thesis figure (A4 text width): the three panels behind the choice of alpha.
    (a) training class loss (memorization), (b) class prediction on eval (balanced accuracy, motion on the real
    path), (c) motion on eval (normalized W1 macro, true class fixed) with the tolerance of the selection rule.
    Seed mean per alpha (line), seed range (band), single seeds (dots); dotted vertical line: chosen alpha."""
    a = agg.alpha_label
    panels = [
        ("train_loss_label", "(a) class loss in training", "cross-entropy (log scale)", True),
        ("L_balanced_accuracy", "(b) class prediction on eval", "balanced accuracy", False),
        ("M_norm_w1_macro_label_fixed", "(c) motion on eval", r"normalized $W_1$ (macro)", False),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(6.3, 2.2))
    for ax, (col, title, ylabel, log) in zip(axes, panels):
        ax.fill_between(a, agg[f"{col}_min"], agg[f"{col}_max"], color=BLUE, alpha=0.15, lw=0)
        ax.scatter(runs.alpha_label, runs[col], s=7, color=BLUE, alpha=0.5, lw=0)
        ax.plot(a, agg[f"{col}_mean"], "o-", color=BLUE, lw=1.5, ms=3.5)
        if col.startswith("M_"):
            ax.axhline(agg[f"{col}_mean"].min() + tol, color=MUTED, ls=":", lw=1)
            ax.text(a.iloc[0], agg[f"{col}_mean"].min() + tol, f" best + {tol:.2f}", fontsize=6, color=INK2,
                    va="bottom")
        ax.axvline(choice, color=INK2, ls="--", lw=0.9)
        if log:
            ax.set_yscale("log")
        ax.set_xscale("log")
        ax.set_xticks(a, [f"{v:g}" for v in a])
        ax.minorticks_off()
        ax.set_xlabel(r"class-loss weight $\alpha$", fontsize=7.5)
        ax.set_ylabel(ylabel, fontsize=7.5)
        ax.set_title(title, loc="left", fontsize=8)
        ax.tick_params(labelsize=6, colors=INK2)
        ax.grid(color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_facecolor(SURFACE)
    fig.tight_layout(w_pad=1.0)
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"class_loss_weight.{ext}", dpi=250, facecolor=SURFACE, bbox_inches="tight",
                    pad_inches=0.1)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--recompute", action="store_true", help="Recompute M and L even if cached")
    parser.add_argument("--paper-from-csv", action="store_true",
                        help="Only draw the thesis figure from results/alpha_sweep/alpha_sweep_runs.csv")
    args = parser.parse_args()

    if args.paper_from_csv:
        out_dir = results_dir("alpha_sweep")
        runs = pd.read_csv(out_dir / "alpha_sweep_runs.csv")
        agg, noise = aggregate(runs)
        w1_noise = noise["M_norm_w1_macro_label_fixed"]
        choice, tol = select_alpha(agg, 0.0 if pd.isna(w1_noise) else w1_noise)
        plot_paper(runs, agg, choice, tol, out_dir)
        print(f"Chosen alpha_label = {choice:g}, tolerance {tol:.3f}. Saved: {out_dir / 'class_loss_weight.png'}")
        return

    base = load_config(args.config)
    device, eval_loader, rows = get_device(), None, []
    for name, overrides in SWEEP_RUNS.items():
        cfg = build_main_cfg(base, name)
        run_dir = Path(cfg['paths']['output_dir'])
        if not metrics_path(cfg).exists():
            print(f"[Sweep] {name}: not finished, skipped")
            continue
        src = {"free": json.loads(metrics_path(cfg).read_text())}
        cache = run_dir / "decoupled_metrics.json"
        if args.recompute or not cache.exists():
            if eval_loader is None:  # every sweep run shares the data config
                from thesis.src.dataloader import get_dataloader
                normalizer = get_dataloader(cfg, mode='train').dataset.normalizer
                eval_loader = get_dataloader(cfg, mode='eval', normalizer=normalizer)
            cfg['normalizer'] = normalizer
            print(f"[Sweep] {name}: computing decoupled metrics ...")
            cache.write_text(json.dumps(decoupled_metrics(cfg, eval_loader, device), indent=2))
        src["dec"] = json.loads(cache.read_text())
        rows.append({"run": name, "alpha_label": overrides["training.alpha_label"],
                     "seed": overrides["training.seed"],
                     **{col: src[s].get(key) for col, (s, key) in METRICS.items()}})
    if not rows:
        raise SystemExit("No finished sweep runs found.")
    runs = pd.DataFrame(rows).sort_values(["alpha_label", "seed"]).reset_index(drop=True)
    agg, noise = aggregate(runs)
    choice, tol = select_alpha(agg, 0.0 if pd.isna(noise["M_norm_w1_macro_label_fixed"])
                               else noise["M_norm_w1_macro_label_fixed"])
    agg["chosen"] = agg.alpha_label == choice

    out_dir = results_dir("alpha_sweep")
    runs.to_csv(out_dir / "alpha_sweep_runs.csv", index=False)
    agg.to_csv(out_dir / "alpha_sweep.csv", index=False)
    show = ["alpha_label", "n_seeds"] + [f"{c}_mean" for c in METRICS if c != "train_loss_motion"]
    print(agg[show].round(4).to_string(index=False))
    print(f"\nSeed noise (mean per-alpha std): M {noise['M_norm_w1_macro_label_fixed']:.4f}, "
          f"L balanced accuracy {noise['L_balanced_accuracy']:.4f}")
    print(f"Chosen alpha_label = {choice:g} (best mean label-head balanced accuracy with mean motion-head norm W1 "
          f"within {tol:.3f} of the best)")
    plot_sweep(runs, agg, choice, tol, out_dir / "alpha_sweep.png")
    print(f"Saved: {out_dir}")


if __name__ == "__main__":
    main()
