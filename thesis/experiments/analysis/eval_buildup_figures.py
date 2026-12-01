"""
Methodology 6.6 (evaluation build-up): illustration figures, one file per panel (combined in LaTeX).

  window_sequence.png      one GT test walk flattened along time, coloured by the 45-frame blocks the validation
                           metrics use (observed frames, window 1, window 2, ..., last window)
  window_error_mpjae.png   validation MPJAE per block over training (class-conditional one-shot model)
  window_error_root.png    validation root position error (Euclidean RMSE, sqrt(3 x logged per-axis MSE)) per block over training

The first block is learned quickly; the later blocks stay far from the GT continuation.

Input:  thesis/results/eval_buildup/training_history.csv (W&B export of Main-cond_oneshot, cut before the divergence)
        thesis/data/processed/Main-cond_oneshot/h36m/ground_truth_3d_world.npz
Output: thesis/results/eval_buildup/
Usage:  python -m thesis.experiments.analysis.eval_buildup_figures
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from thesis.experiments.common import repo_path, results_dir
from thesis.src.utils.rendering.render_h36m_gif import h36m_joint_paths

EXAMPLE_SEQ = "seq_306"   # long, straight GT test walk (5.3 m in 200 frames)
INK, INK2, MUTED, GRID, SURFACE = "#1f1e1c", "#52514e", "#898781", "#e1e0d9", "#fcfcfb"
BLOCKS = [("observed", 0, 15, "#b9b8b2"), ("window 1", 15, 60, "#9ec5e8"), ("window 2", 60, 105, "#4a8bc9"),
          ("window 3", 105, 150, "#d9d8d2"), ("last window", 150, 195, "#1d4f86")]
WIN_COLORS = {"win0": BLOCKS[1][3], "win1": BLOCKS[2][3], "last": BLOCKS[4][3]}
WIDTH = 6.3               # inches, A4 text width


def side_view(joints):
    """H36M joints (F, 17, 3), y up -> distance along the walking direction and height (m)."""
    pelvis = joints[:, 0, [0, 2]]
    d = pelvis[-1] - pelvis[0]
    d = d / np.linalg.norm(d)
    x = (joints[..., [0, 2]] - pelvis[0]) @ d
    y = joints[..., 1] - joints[..., 1].min()
    return x, y


def window_sequence(joints, out_path, every=6, scale=0.055):
    """The sequence flattened along time: a body every `every` frames, placed at its time (x = frame * scale), the
    pose relative to the pelvis, so every block of 45 frames gets the same width."""
    x, y = side_view(joints[:BLOCKS[-1][2]])
    x = x - x[:, :1] + np.arange(len(x))[:, None] * scale
    fig, ax = plt.subplots(figsize=(WIDTH, 2.0))
    for name, a, b, color in BLOCKS:
        for t in range(a, b, every):
            for path in h36m_joint_paths:
                ax.plot(x[t, path], y[t, path], color=color, lw=1.0, solid_capstyle="round")
        x0, x1 = a * scale - 0.2, b * scale - 0.2
        ax.axvline(x0, ymin=0.12, ymax=0.82, color=GRID, lw=0.8, zorder=0)
        label_y, va = (2.0, "bottom") if name != "observed" else (-0.12, "top")
        ax.text((x0 + x1) / 2, label_y, f"{name}\n{a / 30:.1f}-{b / 30:.1f} s", ha="center", va=va, fontsize=7.5,
                color=MUTED if name == "window 3" else INK, linespacing=1.2)
    x0, x1 = -0.2, 60 * scale - 0.2      # one 60-frame window = 15 observed + 45 new frames
    ax.annotate("", xy=(x0, -0.75), xytext=(x1, -0.75), arrowprops=dict(arrowstyle="<->", color=INK2, lw=0.8))
    ax.text(x1 + 0.1, -0.75, "one 60-frame window = 15 observed + 45 new frames", ha="left", va="center",
            fontsize=7.5, color=INK2)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_xlim(-0.6, BLOCKS[-1][2] * scale + 0.1)
    ax.set_ylim(-0.95, 2.6)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    fig.savefig(out_path, dpi=300, facecolor=SURFACE)
    plt.close(fig)


def window_error(h, key, ylabel, out_path, transform=lambda v: v, ymax=None, xlabel=True):
    """Validation error per block over training, one line per block, labelled at its end."""
    fig, ax = plt.subplots(figsize=(WIDTH / 2, 2.0))
    for win, name in (("win0", "window 1"), ("win1", "window 2"), ("last", "last")):
        v = transform(h[f"{key}_{win}"])
        ax.plot(h.epoch, v, color=WIN_COLORS[win], lw=1.6)
        ax.text(h.epoch.max() + 12, v.iloc[-1], name, fontsize=7, color=INK, va="center")
    ax.set_ylim(0, ymax)
    ax.set_xlim(0, h.epoch.max() * 1.3)
    ax.set_ylabel(ylabel, fontsize=8)
    ax.tick_params(labelsize=7)
    ax.set_xlabel("epoch" if xlabel else "", fontsize=8)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, facecolor=SURFACE)
    plt.close(fig)


def main():
    out = results_dir("eval_buildup")
    h = pd.read_csv(out / "training_history.csv")
    gt = np.load(repo_path("thesis/data/processed/Main-cond_oneshot/h36m/ground_truth_3d_world.npz"))
    window_sequence(gt[EXAMPLE_SEQ], out / "window_sequence.png")
    window_error(h, "mpjae", "MPJAE (deg)", out / "window_error_mpjae.png")
    window_error(h, "rpe", "RPE (m)", out / "window_error_root.png", transform=np.sqrt, ymax=0.8)
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
