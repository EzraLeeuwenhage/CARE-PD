"""
Methodology 6.6.3: the 1-Wasserstein distance on one gait feature, and why it is divided by the GT standard deviation.

Uses the saved test generations of the class-conditional one-shot model (features cached by main_runs_stats) and the
ground truth of the same test sequences; mobile sequences only (root travel >= min_z_travel), classes 0-2.

  w1_distributions.png : (a) step length per class, ground truth vs generated (dot per sequence, box = middle half)
  w1_computation.png   : (a) step length, (b) ankle bradykinesia for one class: the two CDFs, the area between them is
                         the W1 in the unit of the feature; the same distance divided by the GT std (in std units).

Output: thesis/results/eval_buildup/{w1_distributions.png, w1_computation.png}
Usage:  python -m thesis.experiments.analysis.w1_example [--cls 1]
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import wasserstein_distance

from thesis.experiments.common import DEFAULT_CONFIG, load_protocol_config, results_dir
from thesis.experiments.main_runs.main_runs_stats import Data
from thesis.src.utils.selection_metrics import FEATURES

GT_C, GEN_C, ERR_C, INK, INK2, GRID, SURFACE = "#7a7974", "#2a78d6", "#eb6834", "#1f1e1c", "#52514e", "#e1e0d9", "#fcfcfb"
RUN = "Conditional one-shot"
CLASSES = (0, 1, 2)


def cdf_step(x):
    x = np.sort(x)
    return np.concatenate([[x[0]], x]), np.concatenate([[0], np.arange(1, len(x) + 1) / len(x)])


def draw_cdfs(ax, gt, gen, unit, name):
    """Two empirical CDFs; the area between them is the W1 (horizontal distance between the quantiles)."""
    grid = np.sort(np.concatenate([gt, gen]))
    f_gt = np.searchsorted(np.sort(gt), grid, side="right") / len(gt)
    f_gen = np.searchsorted(np.sort(gen), grid, side="right") / len(gen)
    ax.fill_between(grid, f_gt, f_gen, step="post", color=ERR_C, alpha=0.30, lw=0)
    for x, color, label in ((gt, GT_C, "ground truth"), (gen, GEN_C, "generated")):
        xs, ys = cdf_step(x)
        ax.step(xs, ys, where="post", color=color, lw=1.6, label=label)
    w1, sd = wasserstein_distance(gt, gen), float(np.std(gt))
    ax.text(0.97, 0.06, f"$W_1$ = {w1:.3g} {unit}\n= {w1 / sd:.2f} $\\sigma_{{GT}}$ ($\\sigma_{{GT}}$ = {sd:.3g} {unit})",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=7.5, color=ERR_C)
    ax.set_xlabel(f"{name} ({unit})", fontsize=8)
    ax.set_ylim(0, 1.02)
    ax.tick_params(labelsize=7.5)
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    return w1, sd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cls", type=int, default=1)
    args = parser.parse_args()
    cfg = load_protocol_config(DEFAULT_CONFIG)
    data = Data(cfg, results_dir("main_runs_stats") / "features.npz")
    mt = data.min_travel

    def values(feat, cls):
        j = FEATURES.index(feat)
        g = (data.gt_label == cls) & (data.gt_disp >= mt)
        q = (data.gt_label == cls) & (data.gen_disp[RUN] >= mt)          # conditional model: generated label = GT label
        gt, gen = data.gt_feat[g, j], data.gen_feat[RUN][q, j]
        return gt[~np.isnan(gt)], gen[~np.isnan(gen)]

    for feat in ("mean_step_length", "ankle_bradykinesia"):
        print(feat, {c: (len(values(feat, c)[0]), len(values(feat, c)[1]),
                         round(wasserstein_distance(*values(feat, c)) / np.std(values(feat, c)[0]), 2)) for c in CLASSES})

    # ---- (1) distributions per class
    fig, ax = plt.subplots(figsize=(6.3, 2.3))
    for i, c in enumerate(CLASSES):
        gt, gen = values("mean_step_length", c)
        for off, x, color in ((-0.17, gt, GT_C), (0.17, gen, GEN_C)):
            y = i + off
            ax.boxplot(x, positions=[y], vert=False, widths=0.24, showfliers=False, whis=(5, 95),
                       boxprops=dict(color=color, lw=1.1), whiskerprops=dict(color=color, lw=1.1),
                       capprops=dict(color=color, lw=1.1), medianprops=dict(color=color, lw=1.6))
            ax.scatter(x, y + np.random.default_rng(0).uniform(-0.07, 0.07, len(x)), s=5, color=color, alpha=0.45, lw=0)
    ax.set_yticks(range(len(CLASSES)), [f"class {c}" for c in CLASSES], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("step length (m)", fontsize=8)
    ax.tick_params(labelsize=7.5)
    ax.plot([], [], color=GT_C, lw=1.6, label="ground truth")
    ax.plot([], [], color=GEN_C, lw=1.6, label="generated")
    ax.legend(fontsize=7.5, frameon=False, loc="lower right")
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    out1 = results_dir("eval_buildup") / "w1_distributions.png"
    fig.savefig(out1, dpi=250, facecolor=SURFACE)
    plt.close(fig)

    # ---- (1b) two features side by side: step length (mobile track, classes 0-2) and ankle bradykinesia (stationary
    #      feature, all test sequences, classes 0-3)
    def values_all(feat, cls):
        j = FEATURES.index(feat)
        gt = data.gt_feat[data.gt_label == cls, j]
        gen = data.gen_feat[RUN][data.gt_label == cls, j]
        return gt[~np.isnan(gt)], gen[~np.isnan(gen)]

    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.6), gridspec_kw={"width_ratios": [1, 1.2]})
    panels = ((axes[0], "step length (m)", CLASSES, lambda c: values("mean_step_length", c), False),
              (axes[1], "ankle bradykinesia (AUC)", (0, 1, 2, 3),
               lambda c: values_all("ankle_bradykinesia", c), False))
    for ax, xlabel, classes, get, log in panels:
        for i, c in enumerate(classes):
            gt, gen = get(c)
            for off, x, color in ((-0.17, gt, GT_C), (0.17, gen, GEN_C)):
                y = i + off
                ax.boxplot(x, positions=[y], vert=False, widths=0.24, showfliers=False, whis=(5, 95),
                           boxprops=dict(color=color, lw=1.1), whiskerprops=dict(color=color, lw=1.1),
                           capprops=dict(color=color, lw=1.1), medianprops=dict(color=color, lw=1.6))
                ax.scatter(x, y + np.random.default_rng(0).uniform(-0.07, 0.07, len(x)), s=5, color=color,
                           alpha=0.45, lw=0)
        ax.set_yticks(range(len(classes)), [f"class {c}" for c in classes], fontsize=8)
        ax.set_ylim(len(classes) - 0.5, -0.5)
        ax.set_xlabel(xlabel, fontsize=8)
        if log:
            ax.set_xscale("log")
        ax.tick_params(labelsize=7.5)
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[1].plot([], [], color=GT_C, lw=1.6, label="ground truth")
    axes[1].plot([], [], color=GEN_C, lw=1.6, label="generated")
    axes[1].legend(fontsize=7.5, frameon=False, loc="lower right")
    for letter, ax in zip(("(a)", "(b)"), axes):
        ax.text(-0.02, 1.04, letter, transform=ax.transAxes, fontsize=9, fontweight="bold", ha="right")
    fig.tight_layout(w_pad=1.5)
    out1b = results_dir("eval_buildup") / "feature_distributions_pair.png"
    fig.savefig(out1b, dpi=250, facecolor=SURFACE)
    plt.close(fig)
    for c in (0, 1, 2, 3):
        gt, gen = values_all("ankle_bradykinesia", c)
        print(f"  bradykinesia class {c}: n {len(gt)}, median GT {np.median(gt):.1f}, gen {np.median(gen):.1f}")

    # ---- (2) W1 computation: CDFs and the area between them, in feature units and in std units
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.5))
    for ax, feat, unit, name in ((axes[0], "mean_step_length", "m", "step length"),
                                 (axes[1], "ankle_bradykinesia", "AUC", "ankle bradykinesia")):
        draw_cdfs(ax, *values(feat, args.cls), unit, name)
    axes[0].set_ylabel("share of sequences $\\leq x$", fontsize=8)
    axes[0].legend(fontsize=7.5, frameon=False, loc="upper left")
    for letter, ax in zip(("(a)", "(b)"), axes):
        ax.text(-0.02, 1.05, letter, transform=ax.transAxes, fontsize=9, fontweight="bold", ha="right")
    fig.tight_layout(w_pad=1.2)
    out2 = results_dir("eval_buildup") / "w1_computation.png"
    fig.savefig(out2, dpi=250, facecolor=SURFACE)
    plt.close(fig)
    print(f"Saved: {out1}\n       {out2}")


if __name__ == "__main__":
    main()
