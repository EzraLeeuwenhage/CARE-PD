"""
Background (Chapter 3), two explanatory figures for discrete flow matching. No data or model needed.

1. rate_matrix: a continuous-time Markov chain on the four severity classes (circles, arrows labelled with
   illustrative jump rates) next to the same rates as a 4x4 rate matrix Q(z; y). Columns = current class y,
   rows = class z jumped to; the diagonal is minus the total rate of leaving y, so every column sums to zero.
2. dfm_path_sampling: (a) the mixture path with a uniform prior and kappa_tau = tau, for a patient of class 3:
   the probability of each class over flow time; (b) sampling with 20 steps: the probability that the class is
   redrawn in each step, h / (1 - tau) = 1 / (steps left).

Output: thesis/results/dfm/{rate_matrix, dfm_path_sampling}.{pdf,png}
Usage:  python -m thesis.experiments.analysis.dfm_figures
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch

from thesis.experiments.common import results_dir

INK, INK2, MUTED, GRID, SURFACE = "#1f1e1c", "#52514e", "#898781", "#e1e0d9", "#fcfcfb"
BLUE, ORANGE, LIGHT = "#2a78d6", "#e8692f", "#dbe8f7"

# Illustrative rates Q(z; y): jump from current class y to class z (neighbouring classes only)
RATES = {(0, 1): 0.4, (1, 0): 0.3, (1, 2): 0.5, (2, 1): 0.2, (2, 3): 0.6, (3, 2): 0.1}  # (y, z): rate


def rate_matrix():
    Q = np.zeros((4, 4))  # Q[z, y]
    for (y, z), r in RATES.items():
        Q[z, y] = r
    for y in range(4):
        Q[y, y] = -Q[:, y].sum()

    fig, (ax, axt) = plt.subplots(1, 2, figsize=(6.3, 2.5), gridspec_kw={"width_ratios": [1.5, 1]})

    # (a) the chain
    xs = np.arange(4) * 1.6
    for c, x in enumerate(xs):
        ax.add_patch(Circle((x, 0), 0.38, facecolor=LIGHT, edgecolor=BLUE, lw=1.2, zorder=2))
        ax.text(x, 0, str(c), ha="center", va="center", fontsize=10, color=INK, zorder=3)
    for (y, z), r in RATES.items():
        up = z > y  # forward arrows above, backward arrows below
        sign = 1 if up else -1
        arrow = FancyArrowPatch(
            (xs[y], sign * 0.32),
            (xs[z], sign * 0.32),
            connectionstyle="arc3,rad=-0.45",
            arrowstyle="-|>",
            mutation_scale=9,
            lw=1.0,
            color=INK2,
            zorder=1,
        )
        ax.add_patch(arrow)
        ax.text((xs[y] + xs[z]) / 2, sign * 0.78, f"{r:.1f}", ha="center", va="center", fontsize=7.5, color=INK)
    ax.set_xlim(-0.6, xs[-1] + 0.6)
    ax.set_ylim(-1.1, 1.1)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("(a) jumps between the four classes", loc="left", fontsize=8, color=INK)

    # (b) the rate matrix
    axt.set_xlim(-0.5, 3.5)
    axt.set_ylim(3.5, -0.5)
    for z in range(4):
        for y in range(4):
            diag = z == y
            axt.add_patch(
                plt.Rectangle((y - 0.5, z - 0.5), 1, 1, facecolor=LIGHT if diag else SURFACE, edgecolor=GRID, lw=0.8)
            )
            v = Q[z, y]
            axt.text(
                y,
                z,
                "0" if v == 0 else f"{v:.1f}",
                ha="center",
                va="center",
                fontsize=7.5,
                color=INK if v != 0 else MUTED,
            )
    axt.set_xticks(range(4), [str(c) for c in range(4)])
    axt.set_yticks(range(4), [str(c) for c in range(4)])
    axt.xaxis.tick_top()
    axt.set_xlabel("current class $y$", fontsize=7.5)
    axt.xaxis.set_label_position("top")
    axt.set_ylabel("class jumped to $z$", fontsize=7.5)
    axt.tick_params(labelsize=7, colors=INK2, length=0)
    for sp in axt.spines.values():
        sp.set_visible(False)
    axt.set_aspect("equal")
    axt.text(
        1.5,
        4.1,
        "diagonal: minus the total rate of leaving $y$,\nso every column sums to zero",
        ha="center",
        va="top",
        fontsize=6.5,
        color=INK2,
    )
    axt.set_title("(b) rate matrix $Q_\\tau(z; y)$", loc="left", fontsize=8, color=INK, pad=22)

    fig.tight_layout(w_pad=2)
    return fig


def path_and_sampling():
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.3, 2.5))

    # (a) mixture path, uniform prior, kappa = tau, true class 3
    tau = np.linspace(0, 1, 101)
    p_true = tau + (1 - tau) / 4
    p_other = (1 - tau) / 4
    a.plot(tau, p_true, color=ORANGE, lw=1.6, label="class 3 (true class)")
    a.plot(tau, p_other, color=BLUE, lw=1.6, label="each of classes 0–2")
    for t in (0.0, 0.5, 1.0):
        for p, col in ((t + (1 - t) / 4, ORANGE), ((1 - t) / 4, BLUE)):
            a.plot(t, p, "o", ms=4, color=col, zorder=3)
    a.annotate("0.625", (0.5, 0.625), xytext=(0.56, 0.70), fontsize=6.5, color=INK2)
    a.annotate("0.125", (0.5, 0.125), xytext=(0.56, 0.17), fontsize=6.5, color=INK2)
    a.set_xlabel(r"flow time $\tau$", fontsize=7.5)
    a.set_ylabel("probability of the class", fontsize=7.5)
    a.set_ylim(0, 1.05)
    a.legend(fontsize=6.5, frameon=False, loc="center right")
    a.set_title("(a) mixture path, patient of class 3", loc="left", fontsize=8, color=INK)

    # (b) redraw probability per sampling step, 20 steps
    n = 20
    steps = np.arange(1, n + 1)
    p = 1 / (n + 1 - steps)
    b.bar(steps, p, width=0.75, color=BLUE, edgecolor="none")
    for s in (1, 11, 16, 19, 20):
        b.text(s, p[s - 1] + 0.03, f"1/{n + 1 - s}", ha="center", va="bottom", fontsize=6, color=INK2)
    b.set_xlabel("sampling step (20 steps)", fontsize=7.5)
    b.set_ylabel("probability of a redraw", fontsize=7.5)
    b.set_xticks([1, 5, 10, 15, 20])
    b.set_ylim(0, 1.15)
    b.set_title(r"(b) redraw chance $h/(1-\tau)$ = 1 / steps left", loc="left", fontsize=8, color=INK)

    for ax in (a, b):
        ax.tick_params(labelsize=6.5, colors=INK2)
        ax.spines[["top", "right"]].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(MUTED)
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        ax.set_facecolor(SURFACE)
    fig.tight_layout(w_pad=2)
    return fig


def main():
    out = results_dir("dfm")
    for name, fig in (("rate_matrix", rate_matrix()), ("dfm_path_sampling", path_and_sampling())):
        for ext in ("pdf", "png"):
            fig.savefig(out / f"{name}.{ext}", dpi=250, facecolor=SURFACE, bbox_inches="tight", pad_inches=0.1)
        plt.close(fig)
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
