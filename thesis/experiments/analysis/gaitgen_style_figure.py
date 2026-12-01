"""
Results, one-shot vs AR, step 1: the evaluation of GAITGen applied to our two class-conditional models.

GAITGen shows per-class gait-feature distributions: one feature generated next to real (their Fig. 4, box plots), the
others generated only (their Fig. S8, violins). We do the same with the five features of earlier work, on all test
sequences of classes 0-3 (pooled, as GAITGen does; sequences without a detected heel strike have no value).

(a) step length per class: real, one-shot, AR (box plots)
(b-c) walking speed and foot lifting per class, generated only: one-shot and AR violins side by side, box inside

Features come from the cache of main_runs_stats (thesis/results/main_runs_stats/features.npz).
Output: thesis/results/gaitgen_style/gaitgen_style_{step_length,violins}.{pdf,png}
Usage:  python -m thesis.experiments.analysis.gaitgen_style_figure
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.patches import Patch

from thesis.experiments.common import DEFAULT_CONFIG, load_protocol_config, results_dir
from thesis.experiments.main_runs.main_runs_stats import Data
from thesis.src.utils.selection_metrics import FEATURES

INK, INK2, MUTED, SURFACE = "#1f1e1c", "#52514e", "#898781", "#fcfcfb"
REAL, ONESHOT, AR = "#a3a19b", "#2a78d6", "#e8692f"
MODELS = {"one-shot": "Conditional one-shot", "AR rollout": "Conditional AR"}
PANELS = [  # feature, label, unit
    ("mean_active_walking_speed", "(b) walking speed", "m/s"),
    ("max_ankle_clearance", "(c) foot lifting", "m"),
]


def style(ax, title, ylabel):
    ax.set_title(title, fontsize=8, color=INK, loc="left")
    ax.set_ylabel(ylabel, fontsize=7.5)
    ax.set_xlabel("UPDRS gait class", fontsize=7.5)
    ax.tick_params(labelsize=6.5, colors=INK2)
    ax.spines[["top", "right"]].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(MUTED)
    ax.set_facecolor(SURFACE)


def long_frame(data, feature, sources):
    j = FEATURES.index(feature)
    rows = []
    for name, (vals, labels) in sources.items():
        for v, c in zip(vals[:, j], labels):
            if not np.isnan(v):
                rows.append({"source": name, "class": int(c), "value": float(v)})
    return pd.DataFrame(rows)


def main():
    cfg = load_protocol_config(DEFAULT_CONFIG)
    data = Data(cfg, results_dir("main_runs_stats") / "features.npz")
    gen = {k: (data.gen_feat[v], data.gt_label) for k, v in MODELS.items()}
    real = {"real": (data.gt_feat, data.gt_label)}

    out = results_dir("gaitgen_style")

    # (a) step length: real next to both models (own image)
    fig, ax = plt.subplots(figsize=(6.3, 2.3))
    df = long_frame(data, "mean_step_length", {**real, **gen})
    sns.boxplot(data=df, x="class", y="value", hue="source", hue_order=["real", "one-shot", "AR rollout"],
                palette=[REAL, ONESHOT, AR], width=0.7, linewidth=0.8, fliersize=1.5, ax=ax,
                boxprops={"alpha": 0.9})
    # sample sizes once under each class label: one number if all sources agree, else real / one-shot / AR
    ticks = []
    for c in range(4):
        ns = [int(((df["class"] == c) & (df["source"] == s)).sum()) for s in ["real", "one-shot", "AR rollout"]]
        ticks.append(f"{c}\n({ns[0]})" if len(set(ns)) == 1 else f"{c}\n({' / '.join(map(str, ns))})")
    ax.set_xticks(range(4), ticks)
    ax.legend(loc="upper right", fontsize=6.5, frameon=False, ncol=3, bbox_to_anchor=(1.0, 1.15))
    style(ax, "(a) step length, generated next to real", "step length (m)")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out / f"gaitgen_style_step_length.{ext}", dpi=250, facecolor=SURFACE, bbox_inches="tight",
                    pad_inches=0.1)
    plt.close(fig)

    # (b-e) generated only, one-shot and AR as two violins side by side (own image)
    # rounded, pointed tails (density extended past the data, as in GAITGen Fig. S8) and a box plot inside
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.5))
    for ax, (feature, title, unit) in zip(axes.flat, PANELS):
        df = long_frame(data, feature, gen)
        sns.violinplot(data=df, x="class", y="value", hue="source", hue_order=list(MODELS), dodge=True,
                       palette=[ONESHOT, AR], inner="box", cut=2, linewidth=0.6, density_norm="width",
                       width=0.8, gap=0.1, ax=ax, legend=False,
                       inner_kws={"box_width": 3, "whis_width": 0.8, "color": "#3a3936"})
        style(ax, f"{title}, generated only", f"{title[4:]} ({unit})")
    handles = [Patch(color=ONESHOT, label="one-shot"), Patch(color=AR, label="AR rollout")]
    fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=7, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.07, 1, 1), w_pad=1.5)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"gaitgen_style_violins.{ext}", dpi=250, facecolor=SURFACE, bbox_inches="tight",
                    pad_inches=0.1)
    plt.close(fig)

    # numbers for the text: class-3 medians and number of defined sequences
    for feature in ("mean_step_length", "mean_active_walking_speed"):
        j = FEATURES.index(feature)
        for name, (vals, labels) in {**real, **gen}.items():
            v = vals[labels == 3, j]
            print(f"{feature:28s} {name:11s} class 3: n defined {np.sum(~np.isnan(v)):2d}/13, "
                  f"median {np.nanmedian(v):.3f}")

    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
