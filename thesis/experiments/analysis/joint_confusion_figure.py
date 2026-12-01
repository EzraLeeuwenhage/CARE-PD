"""
Results, joint model: confusion matrix of the class generated in unconditional generation against the true class
(test set). Colour: share of the true class (row-normalized, light to dark blue); text: count.

Data: thesis/results/joint_detail/label_confusion.csv (from joint_detail.py).
Output: thesis/results/joint_detail/joint_confusion.{pdf,png}
Usage:  python -m thesis.experiments.analysis.joint_confusion_figure
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from thesis.experiments.common import repo_path, results_dir

INK, INK2, MUTED, SURFACE = "#1f1e1c", "#52514e", "#898781", "#fcfcfb"


def main():
    cm = pd.read_csv(repo_path("thesis/results/joint_detail/label_confusion.csv"), index_col=0).to_numpy()
    share = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)

    fig, ax = plt.subplots(figsize=(3.2, 2.8))
    im = ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            color = SURFACE if share[i, j] > 0.55 else INK
            ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", fontsize=7.5, color=color)
    k = cm.shape[0]
    ax.set_xticks(range(k), [str(c) for c in range(k)])
    ax.set_yticks(range(k), [f"{c} (n={cm[c].sum()})" for c in range(k)])
    ax.set_xlabel("generated class", fontsize=7.5)
    ax.set_ylabel("true class", fontsize=7.5)
    ax.tick_params(labelsize=6.5, colors=INK2, length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.ax.tick_params(labelsize=6, colors=INK2)
    cb.set_label("share of the true class", fontsize=6.5)
    cb.outline.set_visible(False)
    fig.tight_layout()

    out = results_dir("joint_detail")
    for ext in ("pdf", "png"):
        fig.savefig(out / f"joint_confusion.{ext}", dpi=250, facecolor=SURFACE, bbox_inches="tight", pad_inches=0.1)
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
