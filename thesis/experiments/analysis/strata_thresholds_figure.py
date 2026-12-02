"""
Appendix (walking strata): the distributions behind the three main strata thresholds.

(a) planar root displacement per sequence, line at 0.65 m (stationary)
(b) speed rise of the slow starters (start below 0.45 m/s in the observed frames or the first second): peak speed
    minus the lower of the two start speeds, line at 0.4 m/s (gait initiation); stationary sequences excluded
(c) mean smoothed speed per sequence, line at 0.62 m/s (shuffling)
All 1,696 sequences, first 200 frames (the evaluated window), computed with thesis.src.walking_strata.

Output: thesis/results/strata_thresholds/strata_thresholds.{pdf,png}
Usage:  python -m thesis.experiments.analysis.strata_thresholds_figure
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

from thesis.experiments.analysis.plot_style import INK, INK2, MUTED, SURFACE
from thesis.experiments.common import results_dir
from thesis.src import walking_strata as ws

BAR, LINE = "#86b6ef", "#1c5cab"


def main():
    rise, disp, mean_v = [], [], []
    for trans in ws.load_root_positions().values():
        t = np.asarray(trans, dtype=np.float64)[: ws.EVAL_LEN]
        if len(t) < 60:  # removed from the dataset (Section 6.1.1)
            continue
        _, stats = ws.classify(t)
        start = min(stats["prefix_v"], stats["early_v"])
        if stats["net_disp"] >= ws.MIN_TRAVEL and start < 0.45:  # slow starters (table row 2)
            rise.append(stats["delta_v_init"] + stats["prefix_v"] - start)  # peak minus start speed
        disp.append(stats["net_disp"])
        mean_v.append(stats["mean_v"])
    rise, disp, mean_v = np.array(rise), np.array(disp), np.array(mean_v)
    print(
        f"{len(disp)} sequences; slow starters: {len(rise)}, rise >= 0.4: {(rise >= 0.4).sum()} "
        f"({100 * (rise >= 0.4).mean():.0f}%), median rise {np.median(rise):.2f} m/s, range "
        f"{rise.min():.2f}-{rise.max():.2f}"
    )
    print(
        f"displacement < 0.65 m: {(disp < ws.MIN_TRAVEL).sum()}, gap: "
        f"{disp[disp < ws.MIN_TRAVEL].max():.2f} -> {disp[disp >= ws.MIN_TRAVEL].min():.2f} m"
    )
    print(
        f"mean speed < 0.62 m/s: {(mean_v < ws.V_SHUFFLE_MAX).sum()}, median walking (>= 0.62): "
        f"{np.median(mean_v[mean_v >= ws.V_SHUFFLE_MAX]):.2f} m/s"
    )

    fig, axes = plt.subplots(1, 3, figsize=(6.3, 2.1))
    panels = [
        (
            axes[0],
            disp,
            np.arange(0, 3.01, 0.1),
            ws.MIN_TRAVEL,
            "0.65 m",
            "displacement (m)",
            "sequences",
            "(a) displacement per sequence",
        ),
        (
            axes[1],
            rise,
            np.arange(-0.2, 2.11, 0.1),
            0.40,
            "0.4 m/s",
            "speed rise (m/s)",
            "sequences",
            "(b) speed rise of slow starters",
        ),
        (
            axes[2],
            mean_v,
            np.arange(0, 1.81, 0.05),
            ws.V_SHUFFLE_MAX,
            "0.6 m/s",
            "mean speed (m/s)",
            "sequences",
            "(c) mean speed per sequence",
        ),
    ]
    for ax, x, bins, thr, thr_label, xlabel, ylabel, title in panels:
        ax.hist(x, bins=bins, color=BAR, edgecolor=SURFACE, linewidth=0.4)
        ax.axvline(thr, color=LINE, lw=1.2, ls="--")
        ax.text(thr, ax.get_ylim()[1] * 0.97, f" {thr_label}", color=LINE, fontsize=7, va="top", ha="left")
        ax.set_xlim(bins[0], bins[-1])
        ax.set_xlabel(xlabel, fontsize=7.5)
        ax.set_ylabel(ylabel, fontsize=7.5)
        ax.set_title(title, fontsize=8, color=INK, loc="left")
        ax.tick_params(labelsize=6.5, colors=INK2)
        ax.spines[["top", "right"]].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(MUTED)
        ax.set_facecolor(SURFACE)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
    axes[0].text(
        2.95,
        axes[0].get_ylim()[1] * 0.75,
        f"{(disp > 3).sum():,} sequences\nmove > 3 m",
        fontsize=6.5,
        color=INK2,
        ha="right",
        va="top",
    )
    fig.tight_layout(w_pad=1.2)

    out = results_dir("strata_thresholds")
    for ext in ("pdf", "png"):
        fig.savefig(out / f"strata_thresholds.{ext}", dpi=250, facecolor=SURFACE, bbox_inches="tight", pad_inches=0.1)
    print(f"sequences beyond 3 m (cut off in a): {(disp > 3).sum()}")
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
