"""
Methodology 6.4.2: how the normalized W1 is aggregated over features and classes on the mobile track, step by step.

Class-conditional one-shot model, test set, mobile sequences, classes 0-2, the nine features of the main text.
  d[c, f] = W1(real, generated) / std(real), per class c and feature f (as in SelectionMetricTracker._class_w1)

  agg_1_features.png : step 1, one class (class 1): d[1, f] for every feature and their mean d_1
  agg_2_classes.png  : step 2, the class means d_0, d_1, d_2 and their mean (macro)
  agg_3_grid.png     : the full grid d[c, f] with row means (per feature), column means (per class) and the overall
                       mean, which is the same along both routes

Output: thesis/results/eval_buildup/agg_*.png (+ agg_grid.csv)
Usage:  python -m thesis.experiments.analysis.w1_aggregation
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance

from thesis.experiments.common import DEFAULT_CONFIG, load_protocol_config, results_dir
from thesis.experiments.main_runs.main_runs_stats import Data
from thesis.src.utils.selection_metrics import FEATURES

RUN = "Conditional one-shot"
CLASSES = (0, 1, 2)
MAIN = {"mean_step_length": "step length", "mean_active_walking_speed": "walking speed",
        "mean_global_walking_speed": "mean root speed", "max_ankle_clearance": "foot lifting",
        "mean_cadence": "cadence", "mean_emos": "eMoS", "ankle_bradykinesia": "ankle bradykinesia",
        "spine_rigidity": "axial bradykinesia", "wrist_smoothness_auc": "wrist tremor"}
BAR, MEAN_C, INK, INK2, MUTED, GRID, SURFACE = "#2a78d6", "#eb6834", "#1f1e1c", "#52514e", "#898781", "#e1e0d9", "#fcfcfb"


def style(ax, axis="x"):
    ax.grid(axis=axis, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=7.5)


def grid(data):
    d = pd.DataFrame(index=list(MAIN.values()), columns=[f"class {c}" for c in CLASSES], dtype=float)
    for f, name in MAIN.items():
        j = FEATURES.index(f)
        for c in CLASSES:
            g = data.gt_feat[(data.gt_label == c) & (data.gt_disp >= data.min_travel), j]
            q = data.gen_feat[RUN][(data.gt_label == c) & (data.gen_disp[RUN] >= data.min_travel), j]
            g, q = g[~np.isnan(g)], q[~np.isnan(q)]
            d.loc[name, f"class {c}"] = wasserstein_distance(g, q) / np.std(g)
    return d


def bars(ax, labels, values, mean, mean_label):
    y = np.arange(len(values))
    ax.barh(y, values, color=BAR, height=0.6)
    for yi, v in zip(y, values):
        ax.text(v + 0.008, yi, f"{v:.2f}", va="center", fontsize=7.5, color=INK2)
    ax.axvline(mean, color=MEAN_C, ls="--", lw=1.4)
    ax.text(mean, -0.75, f"{mean_label} = {mean:.3f}", color=MEAN_C, fontsize=8, ha="center", va="bottom")
    ax.set_yticks(y, labels, fontsize=8)
    ax.set_ylim(len(values) - 0.5, -0.9)
    ax.set_xlim(0, max(values) * 1.2)
    ax.set_xlabel("normalized $W_1$", fontsize=8)
    style(ax)


def main():
    data = Data(load_protocol_config(DEFAULT_CONFIG), results_dir("main_runs_stats") / "features.npz")
    d = grid(data)
    out = results_dir("eval_buildup")
    d.to_csv(out / "agg_grid.csv")
    per_class, per_feat = d.mean(axis=0), d.mean(axis=1)
    print(d.round(3), "\nclass means:", per_class.round(3).to_dict(), "\nfeature means:", per_feat.round(3).to_dict())
    print(f"mean of class means {per_class.mean():.4f} | mean of feature means {per_feat.mean():.4f}")

    # step 1: one class, all features
    fig, ax = plt.subplots(figsize=(4.6, 2.9))
    bars(ax, d.index, d["class 1"].values, per_class["class 1"], "$d_1$")
    fig.tight_layout()
    fig.savefig(out / "agg_1_features.png", dpi=250, facecolor=SURFACE)
    plt.close(fig)

    # step 2: the class means and their mean
    fig, ax = plt.subplots(figsize=(4.6, 1.4))
    bars(ax, d.columns, per_class.values, per_class.mean(), "$\\bar d$")
    fig.tight_layout()
    fig.savefig(out / "agg_2_classes.png", dpi=250, facecolor=SURFACE)
    plt.close(fig)

    # the full grid: both routes to the same overall mean
    m = d.values
    full = np.full((m.shape[0] + 1, m.shape[1] + 1), np.nan)
    full[:-1, :-1], full[:-1, -1], full[-1, :-1], full[-1, -1] = m, per_feat.values, per_class.values, m.mean()
    fig, ax = plt.subplots(figsize=(4.6, 3.3))
    ax.imshow(m, cmap="Blues", vmin=0, vmax=m.max() * 1.6, aspect="auto", extent=(-0.5, 2.5, 8.5, -0.5))
    for (r, c), v in np.ndenumerate(full):
        margin = r == m.shape[0] or c == m.shape[1]
        corner = r == m.shape[0] and c == m.shape[1]
        ax.text(c, r, f"{v:.3f}" if margin else f"{v:.2f}", ha="center", va="center", fontsize=7.5,
                color=MEAN_C if corner else (INK if margin else INK2), fontweight="bold" if corner else "normal")
    ax.axvline(2.5, color=INK2, lw=0.8)
    ax.axhline(8.5, color=INK2, lw=0.8)
    ax.set_xticks(range(4), list(d.columns) + ["mean\n(per feature)"], fontsize=7.5)
    ax.set_yticks(range(10), list(d.index) + ["mean (per class)"], fontsize=7.5)
    ax.set_xlim(-0.5, 3.5)
    ax.set_ylim(9.5, -0.5)
    ax.tick_params(length=0)
    ax.xaxis.tick_top()
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "agg_3_grid.png", dpi=250, facecolor=SURFACE)
    plt.close(fig)
    print(f"Saved: {out}/agg_*.png")


if __name__ == "__main__":
    main()
