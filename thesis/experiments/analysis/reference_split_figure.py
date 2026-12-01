"""
Methodology 6.4.3: schematic of the test-to-test distance, with the real numbers of class 1.

The walking test sequences of class 1 (one dot each, coloured by patient) are split at random into two halves, within
the class, so both halves contain the same patients; the normalized W1 between the halves (mean over features,
symmetric) gives one value; this is repeated 100 times and averaged. Same splits and seed as reference_levels.py, so the
mean equals the class-1 value of the reference table.

Output: thesis/results/reference_levels/test_to_test_schematic.png
Usage:  python -m thesis.experiments.analysis.reference_split_figure
"""

import matplotlib.pyplot as plt
import numpy as np

from thesis.experiments.analysis.reference_levels import load, nw1
from thesis.experiments.baselines.gt_noise_floor import sequence_splits, split_w1
from thesis.experiments.common import DEFAULT_CONFIG, load_protocol_config, results_dir

CLS, N_SPLITS, SHOWN = 1, 100, 3
PATIENT_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#e87ba4", "#8a63d2", "#c9a227"]
INK, INK2, MUTED, GRID, SURFACE = "#1f1e1c", "#52514e", "#898781", "#e1e0d9", "#fcfcfb"


class Comparator:
    @staticmethod
    def compute_standardized_wasserstein(p, q):
        return nw1(p, q)


def dots(ax, x0, y0, colors, cols, step=0.16, s=14):
    """Draws one dot per sequence in a grid with its top-left corner at (x0, y0); returns the grid's bottom y."""
    for i, c in enumerate(colors):
        ax.scatter(x0 + (i % cols) * step, y0 - (i // cols) * step, s=s, color=c, lw=0)
    return y0 - ((len(colors) - 1) // cols) * step


def main():
    cfg = load_protocol_config(DEFAULT_CONFIG)
    mt = cfg["windowing"]["min_z_travel"]
    sevs, patients, gt, disp, _ = load(cfg, mt)
    rng = np.random.default_rng(0)  # as in reference_levels.py
    splits = list(sequence_splits(sevs, N_SPLITS, rng))
    values = [split_w1(gt, disp, sevs, a, b, Comparator, mt)[0][CLS] for a, b in splits]
    print(f"class {CLS}: first splits {np.round(values[:SHOWN], 3)}, mean over {N_SPLITS} = {np.mean(values):.3f}")

    mob = (sevs == CLS) & (disp >= mt)
    pats = sorted(set(patients[mob]))
    color = {p: PATIENT_COLORS[i % len(PATIENT_COLORS)] for i, p in enumerate(pats)}
    order = np.flatnonzero(mob)
    order = order[np.argsort(patients[order], kind="stable")]  # grouped by patient in the full set

    fig, ax = plt.subplots(figsize=(6.3, 3.1), facecolor=SURFACE)
    ax.set_xlim(0, 10.2)
    ax.set_ylim(-0.2, 5.3)
    ax.axis("off")

    # the test set
    ax.text(0.1, 5.1, f"walking test sequences\nof class {CLS} ($n$ = {mob.sum()})", fontsize=7.5, color=INK, va="top")
    bottom = dots(ax, 0.2, 4.4, [color[patients[i]] for i in order], cols=9)
    for i, p in enumerate(pats):
        ax.scatter(0.25 + i * 0.42, bottom - 0.45, s=14, color=color[p], lw=0)
    ax.text(0.15, bottom - 0.75, "colour: patient", fontsize=6.5, color=INK2, va="top")

    # the splits
    rows_y = [4.9, 3.35, 1.8]
    for k, y in enumerate(rows_y):
        a, b = splits[k]
        a, b = a[mob[a]], b[mob[b]]
        ax.annotate("", xy=(2.75, y - 0.3), xytext=(1.85, 3.6), arrowprops=dict(arrowstyle="->", color=MUTED, lw=0.8))
        ax.text(2.85, y + 0.15, f"split {k + 1}", fontsize=7, color=INK2)
        dots(ax, 2.9, y - 0.12, [color[patients[i]] for i in a], cols=10, step=0.13, s=9)
        dots(ax, 4.6, y - 0.12, [color[patients[i]] for i in b], cols=10, step=0.13, s=9)
        ax.text(3.45, y - 0.85, "half A", fontsize=6.5, color=MUTED, ha="center")
        ax.text(5.15, y - 0.85, "half B", fontsize=6.5, color=MUTED, ha="center")
        ax.annotate(
            "", xy=(6.75, y - 0.35), xytext=(6.05, y - 0.35), arrowprops=dict(arrowstyle="->", color=MUTED, lw=0.8)
        )
        ax.text(6.85, y - 0.35, f"$d$ = {values[k]:.3f}", fontsize=8, color=INK, va="center")
    ax.text(4.25, 0.55, "$\\vdots$", fontsize=11, color=INK2, ha="center")
    ax.text(4.25, 0.05, f"split {N_SPLITS}", fontsize=7, color=INK2, ha="center")
    ax.text(7.3, 0.4, "$\\vdots$", fontsize=11, color=INK2, ha="center")

    # the mean
    ax.annotate("", xy=(8.55, 2.6), xytext=(7.9, 2.6), arrowprops=dict(arrowstyle="->", color=MUTED, lw=0.8))
    ax.text(
        8.65,
        2.6,
        f"mean over\n{N_SPLITS} splits\n= {np.mean(values):.3f}",
        fontsize=8,
        color="#eb6834",
        va="center",
        fontweight="bold",
    )

    fig.tight_layout(pad=0.2)
    out = results_dir("reference_levels") / "test_to_test_schematic.png"
    fig.savefig(out, dpi=250, facecolor=SURFACE)
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
