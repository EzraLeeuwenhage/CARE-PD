"""
Per-feature class-3 norm energy: which of the four stationary features drives the class-3 distance?

test_dist/norm_energy_class3 is the mean over four features (global walking speed, cadence, ankle bradykinesia,
wrist smoothness) of the energy distance divided by the GT std. This script splits it per feature for every run,
using the GT + generated test sequences that the test phase saved to disk. No model or GPU needed.

Runs: every ablation run whose output folder holds saved test generations, plus the prior-only baselines.
The 'mean' column equals test_dist/norm_energy_class3 of that run (same sequences, same features).

Output: thesis/results/class3_feature_energy/{class3_feature_energy.csv, class3_feature_energy.png}
Usage: python -m thesis.experiments.analysis.class3_feature_energy [--config PATH] [--run_dirs DIR ...]
       (--run_dirs relative to CARE-PD/, e.g. thesis/data/processed/Ablation-Cond-OneShot-ref_s0)
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from thesis.experiments.common import (DEFAULT_CONFIG, get_device, load_protocol_config, load_saved_test_generations,
                                       repo_path, results_dir, saved_run_dirs)
from thesis.src.utils.selection_metrics import STATIONARY_FEATURES, STATIONARY_IDX, SelectionMetricTracker

INK2, MUTED, BLUE, BLUE_LIGHT, SURFACE = "#52514e", "#898781", "#2a78d6", "#86b6ef", "#fcfcfb"


def class3_energies(seqs, tracker, device, min_travel):
    c3 = [s for s in seqs if s["sev"] == 3]
    gt = np.stack([f for f, _ in tracker.extract_features([s["gt_pose"] for s in c3], [s["gt_trans"] for s in c3], device)])
    gen_fd = tracker.extract_features([s["gen_pose"] for s in c3], [s["gen_trans"] for s in c3], device)
    gen = np.stack([f for f, _ in gen_fd])
    row = {"n_class3": len(c3), "gen_mobile_frac": float(np.mean([d >= min_travel for _, d in gen_fd]))}
    for name, j in zip(STATIONARY_FEATURES, STATIONARY_IDX):
        row[name] = tracker.comparator.compute_standardized_energy(gt[:, j], gen[:, j])
        row[f"{name}_floor"] = tracker.comparator.compute_energy_noise_floor(gt[:, j], tracker.noise_floor_splits,
                                                                            tracker.seed)
        row[f"{name}_gt_median"] = float(np.nanmedian(gt[:, j]))
        row[f"{name}_gen_median"] = float(np.nanmedian(gen[:, j]))
    row["mean"] = float(np.nanmean([row[f] for f in STATIONARY_FEATURES]))
    return row


def plot(df, out_dir):
    fig, axes = plt.subplots(1, len(STATIONARY_FEATURES), figsize=(14, 0.45 * len(df) + 1.8), sharey=True)
    y = np.arange(len(df))[::-1]
    for ax, f in zip(axes, STATIONARY_FEATURES):
        floor = float(df[f"{f}_floor"].iloc[0])  # same GT class-3 set in every run
        ax.hlines(y, floor, df[f], color=BLUE_LIGHT, lw=2.5, zorder=2)
        ax.scatter(df[f], y, s=40, color=BLUE, edgecolor=SURFACE, linewidth=1.5, zorder=3)
        ax.axvline(floor, color=MUTED, ls="--", lw=1.2)
        ax.annotate(f"GT floor {floor:.2f}", (floor, 0), xycoords=("data", "axes fraction"), xytext=(3, 3),
                    textcoords="offset points", fontsize=7.5, color=INK2)
        ax.set_title(f.replace("_", " "), loc="left", fontweight="bold", fontsize=10)
        ax.set_xlabel("norm energy (lower = better)")
        ax.set_xlim(0, None)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", color="#e1e0d9", lw=0.6)
    axes[0].set_yticks(y, df["run"])
    fig.suptitle("Class-3 norm energy per stationary feature", x=0.01, ha="left", fontweight="bold", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_dir / "class3_feature_energy.png", dpi=200, facecolor=SURFACE)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--run_dirs", nargs="*", help="Explicit run output folders (default: all ablation runs found)")
    args = parser.parse_args()

    min_travel = load_protocol_config(args.config)['windowing']['min_z_travel']
    run_dirs = ({Path(d).name: repo_path(d) for d in args.run_dirs} if args.run_dirs
                else saved_run_dirs(args.config))
    if not run_dirs:
        raise SystemExit("No run folders with saved test generations found; pass --run_dirs.")

    tracker, device = SelectionMetricTracker(min_travel=min_travel), get_device()
    rows = []
    for name, d in run_dirs.items():
        print(f"[Class-3 energy] {name}: {d}")
        rows.append({"run": name, **class3_energies(load_saved_test_generations(d), tracker, device, min_travel)})

    df = pd.DataFrame(rows)
    out_dir = results_dir("class3_feature_energy")
    df.to_csv(out_dir / "class3_feature_energy.csv", index=False)
    print(df[["run", "n_class3", "gen_mobile_frac", *STATIONARY_FEATURES, "mean"]].round(3).to_string(index=False))
    plot(df, out_dir)
    print(f"Saved: {out_dir / 'class3_feature_energy.csv'} and class3_feature_energy.png")


if __name__ == "__main__":
    main()
