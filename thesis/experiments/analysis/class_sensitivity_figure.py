"""
Results, joint model: does the class change the predicted velocity field? (thesis figure)

For every test sequence: one prior sample x_0, the straight path x_tau = (1 - tau) x_0 + tau x_1 to the real sequence
(observed frames real), fed to the network once per class 0-3. Class sensitivity = mean over the 6 class pairs of
||v(y=a) - v(y=b)|| / mean_y ||v(y)|| on the generated frames: how much swapping the class changes the predicted
flow-matching velocity field, relative to its size (0% = class ignored). Not the walking or root speed of the patient.

(a) pose part (joint rotations) of the velocity field, (b) root part; solid: all test sequences, dashed: the 13
class-3 test sequences.

Data: thesis/results/label_sensitivity/summary.csv (from label_sensitivity.py).
Output: thesis/results/label_sensitivity/class_sensitivity.{pdf,png}
Usage:  python -m thesis.experiments.analysis.class_sensitivity_figure
"""

import matplotlib.pyplot as plt
import pandas as pd

from thesis.experiments.common import repo_path, results_dir

INK, INK2, MUTED, GRID, SURFACE = "#1f1e1c", "#52514e", "#898781", "#e1e0d9", "#fcfcfb"
COLORS = {"Conditional": "#2a78d6", "Joint": "#e8692f"}
NAMES = {"Conditional": "class-conditional model", "Joint": "joint model"}


def style(ax, title, ylabel):
    ax.set_title(title, loc="left", fontsize=8, color=INK)
    ax.set_xlabel(r"flow time $\tau$", fontsize=7.5)
    ax.set_ylabel(ylabel, fontsize=7.5)
    ax.tick_params(labelsize=6.5, colors=INK2)
    ax.grid(color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(MUTED)
    ax.set_facecolor(SURFACE)
    ax.set_xlim(0, 1)


def main():
    df = pd.read_csv(repo_path("thesis/results/label_sensitivity/summary.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.5), sharey=True)
    for ax, col, title in [(axes[0], "sens_pose", "(a) pose part of the velocity field"),
                           (axes[1], "sens_trans", "(b) root part of the velocity field")]:
        for model, g in df.groupby("model"):
            for subset, ls, mk in (("all", "-", "o"), ("class 3", "--", None)):
                d = g[g.subset == subset].sort_values("tau")
                ax.plot(d.tau, 100 * d[col], ls=ls, marker=mk, ms=2.5, lw=1.4, color=COLORS[model],
                        label=f"{NAMES[model]}, {'all test sequences' if subset == 'all' else 'class-3 patients'}")
                print(f"{model:11s} {col:10s} {subset:7s}: {100 * d[col].iloc[0]:.0f}% at tau=0 -> "
                      f"{100 * d[col].iloc[-1]:.0f}% at tau=0.95 (range {100 * d[col].min():.1f}-{100 * d[col].max():.1f}%)")
        style(ax, title, "class sensitivity (%)" if ax is axes[0] else "")
    axes[0].set_ylim(0, 85)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, fontsize=6.5, frameon=False,
               bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.13, 1, 1), w_pad=1.5)

    out = results_dir("label_sensitivity")
    for ext in ("pdf", "png"):
        fig.savefig(out / f"class_sensitivity.{ext}", dpi=250, facecolor=SURFACE, bbox_inches="tight", pad_inches=0.1)
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
