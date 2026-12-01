"""
Diagnostics on the saved test generations of the trained runs (no model or GPU needed).

  1. Norm W1 per walking stratum: per run and stratum, all test sequences of that stratum (classes pooled, mobile
     and stationary), mean over features of W1 / GT std. Shows in which strata a change helps or hurts, e.g. whether
     prefix conditioning matters most for gait initiation / termination / standstill.
  2. Dispersion ratio: std_gen / std_GT per feature and class (mobile sequences, classes 0-2, mobile decided per
     side as in the selection metric). Below 1: generated features spread less than GT (collapse towards the mean);
     above 1: more spread.

GT features are extracted once (every run is evaluated on the same test sequences; checked).
Runs: every ablation run with saved test generations (thesis/data/processed/Ablation-Cond-OneShot-<name>/).

Output: thesis/results/strata_and_dispersion/{strata_w1.csv, strata_w1.png, dispersion.csv, dispersion.png}
Usage: python -m thesis.experiments.analysis.strata_and_dispersion [--config PATH] [--with_priors]
                                                                     [--highlight ref_s0 adaptive_prior]
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from thesis.experiments.common import (DEFAULT_CONFIG, get_device, load_protocol_config, load_saved_test_generations,
                                       match_test_metadata, results_dir, saved_run_dirs)
from thesis.src.utils.selection_metrics import FEATURES, SelectionMetricTracker

from thesis.src.walking_strata import STRATA
SMALL_N = 10  # strata below this many test sequences are flagged in the figure
INK2, MUTED, GRID, BLUE, LIGHT, SURFACE = "#52514e", "#898781", "#e1e0d9", "#2a78d6", "#c3c2b7", "#fcfcfb"


def features(tracker, device, poses, transs, batch_size=64):
    out = []
    for i in range(0, len(poses), batch_size):
        out += tracker.extract_features(poses[i:i + batch_size], transs[i:i + batch_size], device)
    return np.stack([f for f, _ in out]), np.array([d for _, d in out])


def run_color(name, highlight):
    if name.startswith("ref_"):
        return INK2
    return BLUE if name in highlight else LIGHT


def strata_w1(tracker, gt_feats, gen_feats, strata):
    rows = []
    for st in STRATA:
        idx = strata == st
        if idx.sum() >= 2:
            rows.append({"stratum": st, "n": int(idx.sum()), "norm_w1": tracker._class_w1(gt_feats[idx], gen_feats[idx])})
    return rows


def dispersion(gt_feats, gt_disp, gen_feats, gen_disp, sevs, min_travel):
    rows = []
    for c in (0, 1, 2):
        gt = gt_feats[(sevs == c) & (gt_disp >= min_travel)]
        gen = gen_feats[(sevs == c) & (gen_disp >= min_travel)]
        for j, f in enumerate(FEATURES):
            sd_gt, sd_gen = np.nanstd(gt[:, j]), np.nanstd(gen[:, j])
            rows.append({"class": c, "feature": f, "n_gt": len(gt), "n_gen": len(gen),
                         "ratio": sd_gen / sd_gt if sd_gt > 1e-9 else np.nan})
    return rows


def plot_strata(df, highlight, out_path):
    runs = list(dict.fromkeys(df.run))
    fig, axes = plt.subplots(2, 3, figsize=(13, 0.32 * len(runs) * 2 + 2.6), sharey=True)
    y = np.arange(len(runs))[::-1]
    for ax, st in zip(axes.flat, STRATA):
        d = df[df.stratum == st].set_index("run").reindex(runs)
        ax.scatter(d.norm_w1, y, s=36, color=[run_color(r, highlight) for r in runs], edgecolor=SURFACE,
                   linewidth=1.2, zorder=3)
        n = int(d.n.max()) if d.n.notna().any() else 0
        ax.set_title(f"{st.replace('_', ' ')} (n = {n}{', small' if n < SMALL_N else ''})", loc="left",
                     fontweight="bold", fontsize=9.5, color=INK2 if n >= SMALL_N else MUTED)
        ax.set_xlim(0, np.nanmax(d.norm_w1.to_numpy(dtype=float)) * 1.12 if d.norm_w1.notna().any() else 1)
        ax.set_xlabel("norm W1 (lower = better)")
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes[:, 0]:
        ax.set_yticks(y, runs)
    fig.suptitle("Norm W1 per walking stratum and run (test set, classes pooled)", x=0.01, ha="left",
                 fontweight="bold", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def plot_dispersion(df, highlight, out_path):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6), sharey=True)
    y = {f: i for i, f in enumerate(reversed(FEATURES))}
    order = sorted(df.run.unique(), key=lambda r: (r.startswith("ref_") or r in highlight))  # highlighted on top
    for ax, c in zip(axes, (0, 1, 2)):
        d = df[df["class"] == c]
        for r in order:
            g = d[d.run == r]
            hl = r.startswith("ref_") or r in highlight
            ax.scatter(g.ratio, [y[f] for f in g.feature], s=40 if hl else 18, color=run_color(r, highlight),
                       edgecolor=SURFACE, linewidth=1, zorder=3 if hl else 2,
                       label=r if hl else ("other runs" if r == order[0] else None))
        ax.axvline(1, color=MUTED, ls="--", lw=1.2, zorder=1)
        ax.set_xscale("log", base=2)
        ax.set_xlabel("std generated / std GT (log scale, 1 = same spread)")
        n_gt, n_gen = int(d.n_gt.max()), int(d.n_gen.median())
        ax.set_title(f"Class {c} (mobile, n GT = {n_gt})", loc="left", fontweight="bold", fontsize=10)
        ax.grid(color=GRID, lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_yticks(list(y.values()), [f.replace("_", " ") for f in y])
    axes[-1].legend(fontsize=8, loc="lower right")
    fig.suptitle("Feature spread of generated vs GT sequences (below 1 = narrower than GT)", x=0.01, ha="left",
                 fontweight="bold", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--with_priors", action="store_true", help="Also include the prior-only baselines")
    parser.add_argument("--highlight", nargs="*", default=["adaptive_prior", "no_prefix_cond"],
                        help="Runs drawn in color (reference seeds are always drawn dark)")
    args = parser.parse_args()

    cfg = load_protocol_config(args.config)
    min_travel = cfg['windowing']['min_z_travel']
    run_dirs = saved_run_dirs(args.config, include_priors=args.with_priors)
    if not run_dirs:
        raise SystemExit("No run folders with saved test generations found under thesis/data/processed/.")
    print(f"[Diagnostics] {len(run_dirs)} runs: {', '.join(run_dirs)}")

    tracker, device = SelectionMetricTracker(min_travel=min_travel), get_device()
    ref_saved, gt = None, None
    strata_rows, disp_rows = [], []
    for name, d in run_dirs.items():
        saved = load_saved_test_generations(d)
        if ref_saved is None:
            ref_saved = saved
            meta = match_test_metadata(saved, cfg)
            strata = np.array([m["stratum"] for m in meta])
            sevs = np.array([s["sev"] for s in saved])
            gt = features(tracker, device, [s["gt_pose"] for s in saved], [s["gt_trans"] for s in saved])
            print("  test strata:", pd.Series(strata).value_counts().to_dict())
        elif len(saved) != len(ref_saved) or not all(
                np.allclose(a["gt_trans"], b["gt_trans"], atol=1e-3) for a, b in zip(saved, ref_saved)):
            raise ValueError(f"{name}: test sequences differ from the first run; GT features cannot be shared")
        print(f"  {name}: extracting generated features ...")
        gen = features(tracker, device, [s["gen_pose"] for s in saved], [s["gen_trans"] for s in saved])
        strata_rows += [{"run": name, **r} for r in strata_w1(tracker, gt[0], gen[0], strata)]
        disp_rows += [{"run": name, **r} for r in dispersion(gt[0], gt[1], gen[0], gen[1], sevs, min_travel)]

    out_dir = results_dir("strata_and_dispersion")
    sdf, ddf = pd.DataFrame(strata_rows), pd.DataFrame(disp_rows)
    sdf.to_csv(out_dir / "strata_w1.csv", index=False)
    ddf.to_csv(out_dir / "dispersion.csv", index=False)

    print("\nNorm W1 per stratum:")
    print(sdf.pivot(index="run", columns="stratum", values="norm_w1").reindex(columns=STRATA).round(3).to_string())
    print("\nDispersion ratio, geometric mean over features (1 = same spread as GT):")
    geo = ddf.assign(log=np.log(ddf.ratio)).groupby(["run", "class"]).log.mean().apply(np.exp).unstack()
    print(geo.round(3).to_string())

    plot_strata(sdf, set(args.highlight), out_dir / "strata_w1.png")
    plot_dispersion(ddf, set(args.highlight), out_dir / "dispersion.png")
    print(f"\nSaved: {out_dir}")


if __name__ == "__main__":
    main()
