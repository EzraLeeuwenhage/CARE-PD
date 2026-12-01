"""
Methodology 6.6.3: the distance between two samples of the SAME distribution shrinks only slowly with the sample size.

Two samples of n values each from one standard normal (reference std = 1): mean normalized W1 and mean normalized energy
distance over 2000 draws, for n = 3 ... 200. A generated sample that matches the data perfectly still scores this
"noise floor"; at the 13 class-3 test sequences it is large for both, so class 3 is read against its floor.

Output: thesis/results/eval_buildup/small_sample_floor.png
Usage:  python -m thesis.experiments.analysis.small_sample_floor
"""

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import energy_distance, wasserstein_distance

from thesis.experiments.common import results_dir

W1_C, EN_C, INK2, GRID, SURFACE = "#2a78d6", "#eb6834", "#52514e", "#e1e0d9", "#fcfcfb"
NS = [3, 5, 7, 10, 15, 25, 50, 100, 200]
REPS = 2000


def main():
    rng = np.random.default_rng(0)
    w1, en = [], []
    for n in NS:
        a, b = rng.standard_normal((REPS, n)), rng.standard_normal((REPS, n))
        w1.append(np.mean([wasserstein_distance(x, y) / np.std(x) for x, y in zip(a, b)]))
        en.append(np.mean([energy_distance(x, y) / np.std(x) for x, y in zip(a, b)]))
    for n, u, v in zip(NS, w1, en):
        print(f"n={n:4d}  W1 floor {u:.3f}  energy floor {v:.3f}")

    fig, ax = plt.subplots(figsize=(4.2, 2.4))
    ax.plot(NS, w1, "o-", color=W1_C, ms=3.5, lw=1.5, label="$\\tilde W_1$")
    ax.plot(NS, en, "o-", color=EN_C, ms=3.5, lw=1.5, label="energy distance")
    ax.axvline(13, color=INK2, lw=0.8, ls=":")
    ax.text(14, ax.get_ylim()[1] * 0.97, "class 3 test set\n(13 sequences)", fontsize=7, color=INK2, va="top")
    ax.set_xscale("log")
    ax.set_xticks([3, 10, 30, 100, 200], ["3", "10", "30", "100", "200"])
    ax.set_xlabel("sequences per sample, $n$", fontsize=8)
    ax.set_ylabel("distance to an identical\ndistribution ($\\sigma$)", fontsize=8)
    ax.tick_params(labelsize=7.5)
    ax.legend(fontsize=7.5, frameon=False)
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    out = results_dir("eval_buildup") / "small_sample_floor.png"
    fig.savefig(out, dpi=250, facecolor=SURFACE)
    plt.close(fig)
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
