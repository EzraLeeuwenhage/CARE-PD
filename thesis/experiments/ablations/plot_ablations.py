"""
Figures for the ablation table (output of aggregate_ablations.py).

  1. mobile_realism_ablation.png  norm W1 (macro + per class) per run, drawn as a segment from the GT noise floor:
                                  how much of the achievable gap each run leaves open
  2. stationary_oversampling.png  stationary oversampling factor (off / x1 / x5 / x16) vs norm energy stationary,
                                  norm energy class 3 and mobile norm W1 macro
  3. metric_relations.png         run-level scatters: mobile W1 vs stationary energy (trade-off + Pareto front),
                                  stationary vs class-3 energy
  4. delta_heatmap.png            % change vs reference per run x metric (blue = better, red = worse), with the
                                  reference seed spread as the last row

When the ref_s0 / ref_s1 test_metrics.json files exist locally (Colab), the two reference seeds are drawn as
hollow markers next to their mean. The seed spread row of the heatmap comes from the 'reference seed spread' row of
the CSV, or from those files.

Output: thesis/results/ablations/*.png
Usage: python -m thesis.experiments.ablations.plot_ablations [--csv PATH] [--config PATH]
"""

import argparse
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D

from thesis.experiments.common import DEFAULT_CONFIG, RESULTS_DIR, results_dir

# Reference palette (light surface)
INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
BLUE, BLUE_LIGHT, RED, NEUTRAL = "#2a78d6", "#86b6ef", "#e34948", "#f0efec"

FLOOR, REF, SPREAD = "GT noise floor", "reference (mean of seeds)", "reference seed spread"
PRIOR_ADA = "prior only adaptive"
ABLATION_ORDER = ["no_prefix_cond", "adaptive_prior", "no_oversampling", "stationary_x1", "high_stationary",
                  "uniform_weights", "backbone_mlp"]
LABELS = {REF: "reference (x5)", "no_prefix_cond": "no obs.-frame cond.", "adaptive_prior": "adaptive prior",
          "no_oversampling": "no oversampling", "stationary_x1": "stationary x1", "high_stationary": "stationary x16",
          "uniform_weights": "uniform joint weights", "backbone_mlp": "MLP backbone"}

W1, ST, E3, FOOT = "Norm W1 macro (0-2)", "Stationary norm energy", "Norm energy cls 3", "Foot disp. (m)"
AXIS_LABELS = {W1: "Norm W1 macro, classes 0-2 (lower = better)", ST: "Norm energy stationary (lower = better)",
               E3: "Norm energy class 3 (lower = better)"}
W1_PANELS = [(W1, "Macro (classes 0-2)"), ("Norm W1 cls 0", "Class 0"), ("Norm W1 cls 1", "Class 1"),
             ("Norm W1 cls 2", "Class 2")]
HEATMAP_COLS = [(W1, "Norm W1 macro"), ("Norm W1 cls 0", "Norm W1 class 0"), ("Norm W1 cls 1", "Norm W1 class 1"),
                ("Norm W1 cls 2", "Norm W1 class 2"), (ST, "Norm energy stationary"), (E3, "Norm energy class 3")]


def style():
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 9, "text.color": INK, "axes.labelcolor": INK2, "axes.edgecolor": AXIS,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.6, "axes.axisbelow": True, "xtick.color": MUTED, "ytick.color": MUTED,
        "xtick.labelcolor": INK2, "ytick.labelcolor": INK2, "axes.titlesize": 10, "axes.titleweight": "bold",
        "axes.titlecolor": INK, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE, "legend.frameon": False,
    })


def load_ref_seeds(config):
    """Per-seed reference metrics as {seed: {csv column: value}}; empty when the run outputs are not on this machine."""
    try:
        from thesis.experiments.ablations.aggregate_ablations import METRICS
        from thesis.experiments.ablations.run_ablation import build_cfg, metrics_path
        from thesis.src.utils.pipeline_utils import load_config
        base = load_config(config)
    except Exception as e:
        print(f"[Info] Reference seeds not loaded ({e}); plotting the seed mean only.")
        return {}
    seeds = {}
    for name in ("ref_s0", "ref_s1"):
        path = metrics_path(build_cfg(base, name))
        if path.exists():
            m = json.loads(path.read_text())
            seeds[name] = {col: m[key] for key, col in METRICS if key in m}
    return seeds


def seed_spread(df, seeds):
    """|ref_s0 - ref_s1| per CSV column, from the CSV row or the seed files; None when neither is available."""
    if SPREAD in df.index:
        return df.loc[SPREAD]
    if len(seeds) == 2:
        s0, s1 = seeds.values()
        return pd.Series({c: abs(s0[c] - s1[c]) for c in s0 if c in s1})
    return None


def draw_seeds(ax, seeds, col, pos, horizontal=False):
    for s in seeds.values():
        if col in s:
            xy = (s[col], pos) if horizontal else (pos, s[col])
            ax.plot(*xy, "o", ms=5, mfc=SURFACE, mec=INK2, mew=1.2, zorder=4)


def ref_line(ax, value, label, horizontal=False, ls="--"):
    (ax.axvline if horizontal else ax.axhline)(value, color=MUTED, ls=ls, lw=1.2, zorder=1)
    if horizontal:
        # left of the line, bottom: the space below the floor holds no data
        ax.annotate(label, (value, 0.0), xycoords=("data", "axes fraction"), xytext=(-3, 3),
                    textcoords="offset points", ha="right", va="bottom", fontsize=7.5, color=INK2)
    else:
        ax.annotate(label, (0.0, value), xycoords=("axes fraction", "data"), xytext=(3, 2),
                    textcoords="offset points", va="bottom", fontsize=7.5, color=INK2)


def plot_mobile_realism(df, runs, seeds, out_dir):
    fig, axes = plt.subplots(1, len(W1_PANELS), figsize=(14, 3.6), sharey=True)
    y = np.arange(len(runs))[::-1]
    for ax, (col, title) in zip(axes, W1_PANELS):
        floor, vals = df.at[FLOOR, col], df.loc[runs, col].to_numpy()
        ax.hlines(y, floor, vals, color=[AXIS if r == REF else BLUE_LIGHT for r in runs], lw=2.5, zorder=2)
        ax.scatter(vals, y, s=42, color=[INK2 if r == REF else BLUE for r in runs], edgecolor=SURFACE,
                   linewidth=1.5, zorder=3)
        draw_seeds(ax, seeds, col, y[runs.index(REF)], horizontal=True)
        ax.axvline(df.at[REF, col], color=INK2, ls=":", lw=1, zorder=1)
        ref_line(ax, floor, f"GT floor {floor:.2f}", horizontal=True)
        ax.set_xlim(0, max(vals.max(), floor) * 1.12)
        ax.set_title(title, loc="left")
        ax.set_xlabel("norm W1 (lower = better)")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y, [LABELS.get(r, r) for r in runs])
    fig.tight_layout()
    fig.savefig(out_dir / "mobile_realism_ablation.png", dpi=200)
    plt.close(fig)


STATIONARY_FLOOR = 1.025  # eval_stationary/Norm_Energy_Noise_Floor of the test pipeline (GT halves, same test set)


def plot_stationary_oversampling(df, seeds, out_dir):
    """Stationary norm energy against the stationary oversampling factor, with GT floor and prior-only baselines."""
    steps = [("no_oversampling", "off\n(no strata\noversampling)"), ("stationary_x1", "x1"), (REF, "x5\n(reference)"),
             ("high_stationary", "x16")]
    steps = [(r, lab) for r, lab in steps if r in df.index]
    factors = [r for r, _ in steps if r != "no_oversampling"]
    pos = {r: 1.0 + i for i, r in enumerate(factors)}
    if "no_oversampling" in df.index:
        pos["no_oversampling"] = 0.0

    fig, ax = plt.subplots(figsize=(6.4, 3.9))
    ax.plot([pos[r] for r in factors], df.loc[factors, ST], color=BLUE, lw=2, zorder=2)
    for r in factors:
        ax.plot(pos[r], df.at[r, ST], "o", ms=8, color=INK2 if r == REF else BLUE, mec=SURFACE, mew=1.5, zorder=3)
    if "no_oversampling" in pos:
        ax.plot(0, df.at["no_oversampling", ST], "o", ms=8, mfc=SURFACE, mec=BLUE, mew=2, zorder=3)
        ax.axvline(0.5, color=GRID, lw=1)
    # Single reference seeds: from the run files if present, else mean +- half the seed spread from the CSV
    seed_vals = [s[ST] for s in seeds.values() if ST in s]
    if not seed_vals and SPREAD in df.index and np.isfinite(df.at[SPREAD, ST]):
        m, d = df.at[REF, ST], df.at[SPREAD, ST] / 2
        seed_vals = [m - d, m + d]
    for v in seed_vals:
        ax.plot(pos[REF], v, "o", ms=5, mfc=SURFACE, mec=INK2, mew=1.2, zorder=4)

    lines = [(STATIONARY_FLOOR, "GT noise floor", "--"),
             (df.at["prior only standard", ST] if "prior only standard" in df.index else np.nan, "standard prior only", "-."),
             (df.at[PRIOR_ADA, ST] if PRIOR_ADA in df.index else np.nan, "adaptive prior only", ":")]
    for value, label, ls in lines:
        if np.isfinite(value):
            ax.axhline(value, color=MUTED, ls=ls, lw=1.2, zorder=1)
            # right end, above the line: the left side holds the no-oversampling marker
            ax.annotate(f"{label} {value + 1e-9:.2f}", (1.0, value), xycoords=("axes fraction", "data"),
                        xytext=(-3, 2), textcoords="offset points", ha="right", va="bottom", fontsize=7.5,
                        color=INK2)

    handles = [Line2D([], [], marker="o", ls="", ms=8, color=INK2, mec=SURFACE, label="reference (mean of 2 seeds)"),
               Line2D([], [], marker="o", ls="", ms=5, mfc=SURFACE, mec=INK2, label="reference, single seeds"),
               Line2D([], [], marker="o", ls="", ms=8, mfc=SURFACE, mec=BLUE, mew=2, label="no strata oversampling")]
    ax.legend(handles=handles, loc="upper right", fontsize=7.5, frameon=False)
    ax.set_xticks([pos[r] for r, _ in steps], [lab for _, lab in steps], fontsize=8)
    ax.set_xlabel("stationary oversampling factor")
    ax.set_ylabel("norm energy stationary (lower = better)")
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, max(df.loc[[r for r, _ in steps], ST].max(), lines[1][0] if np.isfinite(lines[1][0]) else 0) * 1.18)
    fig.tight_layout()
    fig.savefig(out_dir / "stationary_oversampling.png", dpi=200)
    plt.close(fig)


def pareto(points):
    """Indices of the points not dominated in (x, y), both minimized, ordered by x."""
    order = sorted(range(len(points)), key=lambda i: points[i])
    front, best_y = [], np.inf
    for i in order:
        if points[i][1] < best_y:
            front.append(i)
            best_y = points[i][1]
    return front


def scatter_panel(ax, df, runs, seeds, xcol, ycol, title, front=False):
    x, y = df.loc[runs, xcol].to_numpy(), df.loc[runs, ycol].to_numpy()
    if front:
        idx = pareto(list(zip(x, y)))
        ax.step(x[idx], y[idx], where="post", color=MUTED, ls="--", lw=1, zorder=1)
        ax.legend(handles=[Line2D([], [], color=MUTED, ls="--", lw=1,
                                  label="Pareto front: no run is better on both metrics")],
                  loc="upper right", fontsize=7.5)
    for r, xi, yi in zip(runs, x, y):
        ax.plot(xi, yi, "o", ms=8, color=INK2 if r == REF else BLUE, mec=SURFACE, mew=1.5, zorder=3)
        # these two sit right next to another run in some panel: label them below their point
        below = r in ("high_stationary", "adaptive_prior")
        ax.annotate(LABELS.get(r, r), (xi, yi), xytext=(0, -12) if below else (6, 3), textcoords="offset points",
                    ha="center" if below else "left", fontsize=7.5, color=INK2)
    for s in seeds.values():
        if xcol in s and ycol in s:
            ax.plot(s[xcol], s[ycol], "o", ms=5, mfc=SURFACE, mec=INK2, mew=1.2, zorder=4)
    ax.set_title(title, loc="left")
    ax.set_xlabel(AXIS_LABELS.get(xcol, xcol))
    ax.set_ylabel(AXIS_LABELS.get(ycol, ycol))
    ax.margins(x=0.25, y=0.15)


def plot_metric_relations(df, runs, seeds, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    scatter_panel(axes[0], df, runs, seeds, W1, ST, "Trade-off: mobile vs stationary realism", front=True)
    scatter_panel(axes[1], df, runs, seeds, ST, E3, "Stationary vs class-3 norm energy")
    fig.tight_layout()
    fig.savefig(out_dir / "metric_relations.png", dpi=200)
    plt.close(fig)


def plot_delta_heatmap(df, runs, spread, out_dir, cap=40):
    rows = [r for r in runs if r != REF]
    cols = [(c, name) for c, name in HEATMAP_COLS if c in df.columns]
    ref = np.array([abs(df.at[REF, c]) for c, _ in cols])
    pct = np.array([[(df.at[r, c] - df.at[REF, c]) for c, _ in cols] for r in rows]) / ref * 100
    labels = [LABELS.get(r, r) for r in rows]
    if spread is not None:
        pct = np.vstack([pct, np.full(len(cols), np.nan)])  # NaN cells render neutral
        spread_pct = np.array([spread.get(c, np.nan) for c, _ in cols]) / ref * 100
        labels.append("reference seed spread")

    fig, ax = plt.subplots(figsize=(1.2 * len(cols) + 2.6, 0.55 * len(labels) + 1.4))
    cmap = LinearSegmentedColormap.from_list("div", [BLUE, NEUTRAL, RED])
    cmap.set_bad(NEUTRAL)
    im = ax.imshow(np.ma.masked_invalid(pct), cmap=cmap, norm=TwoSlopeNorm(0, -cap, cap), aspect="auto")
    for i in range(len(rows)):
        for j in range(len(cols)):
            ax.text(j, i, f"{pct[i, j]:+.0f}%", ha="center", va="center", fontsize=8,
                    color="#ffffff" if abs(pct[i, j]) > 0.7 * cap else INK)
    if spread is not None:
        for j, v in enumerate(spread_pct):
            ax.text(j, len(rows), f"±{v:.0f}%" if np.isfinite(v) else "-", ha="center", va="center", fontsize=8,
                    color=INK2, style="italic")
        ax.axhline(len(rows) - 0.5, color=INK2, lw=1)
    ax.set_xticks(range(len(cols)), [name for _, name in cols], rotation=30, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks(np.arange(len(cols) + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(len(labels) + 1) - 0.5, minor=True)
    ax.grid(which="minor", color=SURFACE, lw=2)
    ax.tick_params(which="both", length=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.set_label(f"% change vs reference (clipped at ±{cap}%)", color=INK2)
    cb.outline.set_visible(False)
    fig.tight_layout()
    fig.savefig(out_dir / "delta_heatmap.png", dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default=str(RESULTS_DIR / "ablations" / "ablation_table.csv"))
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    args = parser.parse_args()

    style()
    df = pd.read_csv(args.csv).set_index("run")
    runs = [REF] + [r for r in ABLATION_ORDER if r in df.index]
    seeds = load_ref_seeds(args.config)
    spread = seed_spread(df, seeds)
    if spread is None:
        print("[Info] No reference seed spread available (rerun aggregate_ablations); heatmap drawn without it.")
    out_dir = results_dir("ablations")

    plot_mobile_realism(df, runs, seeds, out_dir)
    plot_stationary_oversampling(df, seeds, out_dir)
    plot_metric_relations(df, runs, seeds, out_dir)
    plot_delta_heatmap(df, runs, spread, out_dir)
    print("Saved mobile_realism_ablation.png, stationary_oversampling.png, metric_relations.png, delta_heatmap.png "
          f"to {out_dir}")


if __name__ == "__main__":
    main()
