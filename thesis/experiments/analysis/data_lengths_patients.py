"""
Methodology 6.1: sequence lengths and patient spread of the full dataset (all sequences of at least 60 frames, before
the 200-frame cut), in three separate figures.

  sequence_lengths.png          histogram + KDE of the length of all sequences, mean / median, the 200-frame cut
  sequence_lengths_by_class.png the same per UPDRS gait class (2 x 2)
  patient_spread.png            sequences, recordings and patients per class (log scale)

The x axis stops at 400 frames; the sequences beyond are counted in the printout (the longest has 1,490 frames).
A "recording" is one walk of one patient; it is cut into several sequences that share its score.

Output: thesis/results/dataset_overview/*.png
Usage:  python -m thesis.experiments.analysis.data_lengths_patients
"""

import contextlib
import io
import re

import matplotlib.pyplot as plt
import seaborn as sns

from thesis.experiments.analysis.dataset_overview import build_table
from thesis.experiments.analysis.plot_style import SURFACE
from thesis.experiments.common import DEFAULT_CONFIG, load_protocol_config, results_dir

PALETTE = {0: "#5b8def", 1: "#f28e2b", 2: "#59a14f", 3: "#e15759"}
CLASS_BARS = ["#86b6ef", "#3987e5", "#0d366b"]  # sequences, recordings, patients
XMAX, CUT = 400, 200


def recording(key):
    m = re.match(r"(\d+)__(.+?)_wid(\d+)_(\d+)", key)
    return m.group(2) if m else key


def main():
    cfg = load_protocol_config(DEFAULT_CONFIG)
    with contextlib.redirect_stdout(io.StringIO()):
        df, n_short = build_table(cfg)
    df["recording"] = df.key.map(recording)
    out = results_dir("dataset_overview")
    sns.set_theme(style="whitegrid")
    n = len(df)
    print(
        f"{n} sequences (removed {n_short} shorter than 60 frames); beyond {XMAX} frames: {(df.frames > XMAX).sum()}; "
        f"longer than {CUT}: {(df.frames > CUT).sum()} ({(df.frames > CUT).mean():.1%}); per class: "
        f"{df.groupby('class').apply(lambda d: round((d.frames > CUT).mean(), 2)).to_dict()}"
    )

    # ---- overview
    fig, ax = plt.subplots(figsize=(6.3, 3.0))
    sns.histplot(
        df.frames,
        kde=True,
        ax=ax,
        color="#7ea4e0",
        edgecolor="black",
        binwidth=10,
        binrange=(60, XMAX),
        line_kws={"linewidth": 2, "color": "#2c64b5"},
    )
    ax.axvline(df.frames.mean(), color="red", linestyle="--", linewidth=2, label=f"mean: {df.frames.mean():.0f}")
    ax.axvline(df.frames.median(), color="green", linestyle=":", linewidth=2, label=f"median: {df.frames.median():.0f}")
    ax.axvline(CUT, color="black", linestyle="-", linewidth=1.2, label=f"cut: {CUT} frames")
    ax.set_xlim(55, XMAX)
    ax.set_xlabel("sequence length (frames)")
    ax.set_ylabel("sequences")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(out / "sequence_lengths.png", dpi=250, facecolor=SURFACE)
    plt.close(fig)

    # ---- per class
    fig, axes = plt.subplots(2, 2, figsize=(6.3, 4.8))
    for c, ax in zip(range(4), axes.flat):
        d = df[df["class"] == c].frames
        sns.histplot(
            d,
            kde=len(d) > 30,
            ax=ax,
            color=PALETTE[c],
            edgecolor="black",
            binwidth=10,
            binrange=(60, XMAX),
            alpha=0.45,
            line_kws={"linewidth": 2},
        )
        ax.axvline(d.mean(), color="red", linestyle="--", linewidth=1.8, label=f"mean: {d.mean():.0f}")
        ax.axvline(d.median(), color="green", linestyle=":", linewidth=1.8, label=f"median: {d.median():.0f}")
        ax.axvline(CUT, color="black", linestyle="-", linewidth=1.0)
        ax.set_xlim(55, XMAX)
        ax.set_title(f"class {c} (N = {len(d)})", fontsize=10, fontweight="bold")
        ax.set_xlabel("sequence length (frames)", fontsize=9)
        ax.set_ylabel("sequences", fontsize=9)
        ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "sequence_lengths_by_class.png", dpi=250, facecolor=SURFACE)
    plt.close(fig)

    # ---- patient spread
    g = df.groupby("class").agg(
        sequences=("key", "size"), recordings=("recording", "nunique"), patients=("patient", "nunique")
    )
    print(g)
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    w = 0.26
    for i, (col, color) in enumerate(zip(g.columns, CLASS_BARS)):
        bars = ax.bar([x + (i - 1) * w for x in range(4)], g[col], width=w - 0.02, color=color, label=col)
        for b, v in zip(bars, g[col]):
            ax.text(b.get_x() + b.get_width() / 2, v * 1.12, f"{v}", ha="center", va="bottom", fontsize=7)
    ax.set_yscale("log")
    ax.set_ylim(0.8, 3000)
    ax.set_xticks(range(4), [f"class {c}" for c in range(4)])
    ax.set_ylabel("count (log scale)")
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(out / "patient_spread.png", dpi=250, facecolor=SURFACE)
    plt.close(fig)
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
