"""
Results, ablations: class counterfactual of the class-conditional one-shot reference model (seed 0).

The 14 stationary test sequences are generated once per class (0-3) from the same prior sample, so only the class
differs. Plotted: root planar displacement of every generated sequence per class, one line per sequence, with the
median, the walking threshold (0.65 m, stationary stratum) and the real median.

Data: thesis/results_old/label_counterfactual/ref_s0_stationary/per_sequence.csv (from label_counterfactual.py).
Output: thesis/results/class_counterfactual/class_counterfactual.{pdf,png}
Usage:  python -m thesis.experiments.analysis.class_counterfactual_figure
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from thesis.experiments.common import repo_path, results_dir
from thesis.src import walking_strata as ws

INK, INK2, MUTED, GRID, SURFACE = "#1f1e1c", "#52514e", "#898781", "#e1e0d9", "#fcfcfb"
LINE, DOT, MED = "#c9c7c0", "#2a78d6", "#1f1e1c"


def main():
    df = pd.read_csv(repo_path("thesis/results_old/label_counterfactual/ref_s0_stationary/per_sequence.csv"))
    wide = df.pivot(index="key", columns="label", values="gen_disp_m").sort_index(axis=1)
    classes = wide.columns.to_numpy()
    med = wide.median(axis=0).to_numpy()
    real_med = float(df.drop_duplicates("key")["gt_disp_m"].median())

    fig, ax = plt.subplots(figsize=(4.2, 2.6))
    for _, row in wide.iterrows():
        ax.plot(classes, row.to_numpy(), color=LINE, lw=0.8, zorder=1)
        ax.scatter(classes, row.to_numpy(), s=9, color=DOT, alpha=0.8, zorder=2, lw=0)
    ax.plot(classes, med, color=MED, lw=1.8, marker="o", ms=4.5, zorder=3, label="median")
    ax.axhline(ws.MIN_TRAVEL, color=MUTED, lw=1.0, ls="--", zorder=0, label="walking threshold (0.65 m)")
    ax.axhline(real_med, color=MUTED, lw=1.0, ls=":", zorder=0, label=f"real median ({real_med:.2f} m)")
    for c, m in zip(classes, med):
        ax.text(c + 0.08, m + 0.12, f"{m:.2f} m", fontsize=6.5, color=INK2, va="bottom")
    ax.set_xticks(classes, [str(int(c)) for c in classes])
    ax.set_xlabel("class given to the model", fontsize=7.5)
    ax.set_ylabel("root displacement (m)", fontsize=7.5)
    ax.tick_params(labelsize=6.5, colors=INK2)
    ax.spines[["top", "right"]].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(MUTED)
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.set_facecolor(SURFACE)
    ax.legend(fontsize=6.5, frameon=False, loc="upper right")
    fig.tight_layout()

    out = results_dir("class_counterfactual")
    for ext in ("pdf", "png"):
        fig.savefig(out / f"class_counterfactual.{ext}", dpi=250, facecolor=SURFACE, bbox_inches="tight", pad_inches=0.1)
    walk = (wide >= ws.MIN_TRAVEL).sum(axis=0)
    print("median per class:", np.round(med, 2), "| walk-away per class:", walk.to_dict(), f"| real median {real_med:.3f}")
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
