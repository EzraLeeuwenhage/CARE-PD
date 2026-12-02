"""
RQ1 motivation, step 4: is a per-class comparison of the severity features blind to a missing walk type?
Real data only (all valid windows, first 200 frames). Run foundation_check first.

For each class c in 0-2 and each of n random splits of the class-c patients into two halves A and B:
  reference  = class-c windows of the patients in A
  candidate  = class-c windows of the patients in B, as a stand-in for a generator:
               all walk types        a perfect generator; its distance is the noise floor
               without <walk type>   a generator that never produces that walk type
               steady walking only   a generator that only walks steadily
Two distances between candidate and reference:
  severity distance   normalized W1 averaged over the four severity-sensitive features (W1 / reference std, walking
                      windows), as in the evaluation
  walk-type distance  total variation distance between the walk-type shares (0 = same mix, 1 = no overlap)
A distance "detects" a defect in a split when it exceeds the 95th percentile of the floor (all walk types) of the
same class. The candidate is always compared with the same reference half, so every split is a paired comparison.

Output: thesis/results/rq1_evaluation_motivation/4_blindness_test/{distances.csv, detection.csv,
        blindness_severity.png, blindness_walk_type.png}
Usage: python -m thesis.experiments.analysis.blindness_test [--config PATH] [--splits 300]
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance

from thesis.experiments.analysis.gait_data import RQ1_DIR, SEV_FEATURES, load
from thesis.experiments.analysis.walker_plots import COLORS_RQ1, STRATA_RQ1
from thesis.experiments.common import DEFAULT_CONFIG, load_protocol_config, results_dir

INK, INK2, MUTED, GRID, SURFACE = "#1f1e1c", "#52514e", "#898781", "#e1e0d9", "#fcfcfb"
FLOOR = "all walk types (floor)"


def conditions(sev):
    out = {FLOOR: lambda d: d,
           "without gait initiation": lambda d: d[d.stratum != "gait initiation"],
           "without variable gait": lambda d: d[d.stratum != "variable gait"],
           "steady walking only": lambda d: d[d.stratum == "steady walking"]}
    if sev == 2:
        out["without shuffling"] = lambda d: d[d.stratum != "shuffling"]
    return out


def severity_distance(cand, ref):
    return np.nanmean([wasserstein_distance(cand[f].dropna(), ref[f].dropna()) / ref[f].std() for f in SEV_FEATURES])


def walk_type_distance(cand, ref):
    p = cand.stratum.value_counts(normalize=True).reindex(STRATA_RQ1, fill_value=0)
    q = ref.stratum.value_counts(normalize=True).reindex(STRATA_RQ1, fill_value=0)
    return 0.5 * float((p - q).abs().sum())


def run(df, min_travel, n_splits, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for sev in (0, 1, 2):
        d = df[df.sev == sev]
        patients = np.array(sorted(d.patient.unique()))
        for split in range(n_splits):
            a = set(rng.permutation(patients)[: len(patients) // 2])
            ref, rest = d[d.patient.isin(a)], d[~d.patient.isin(a)]
            ref_walk = ref[ref.disp_m >= min_travel]
            for name, pick in conditions(sev).items():
                cand = pick(rest)
                rows.append({"class": sev, "split": split, "condition": name,
                             "severity_distance": severity_distance(cand[cand.disp_m >= min_travel], ref_walk),
                             "walk_type_distance": walk_type_distance(cand, ref)})
    return pd.DataFrame(rows)


def detection(dist):
    rows = []
    for (sev, cond), g in dist.groupby(["class", "condition"], sort=False):
        floor = dist[(dist["class"] == sev) & (dist.condition == FLOOR)]
        row = {"class": sev, "condition": cond}
        for col in ("severity_distance", "walk_type_distance"):
            row[f"{col}_median"] = g[col].median()
            row[f"{col}_detected"] = float((g[col] > floor[col].quantile(0.95)).mean())
        rows.append(row)
    return pd.DataFrame(rows)


def plot(dist, col, xlabel, out_path):
    """Distance per class (groups) and condition (rows); grey band: 5-95% of the floor of that class."""
    fig, ax = plt.subplots(figsize=(6.3, 4.6))
    y, ticks, labels = 0.0, [], []
    for sev in (0, 1, 2):
        d = dist[dist["class"] == sev]
        floor = d[d.condition == FLOOR][col]
        ax.text(0, y - 0.2, f"class {sev}", fontsize=9, color=INK, fontweight="bold", va="center",
                transform=ax.get_yaxis_transform())
        y += 0.75
        top = y
        for cond in conditions(sev):
            x = d[d.condition == cond][col]
            color = MUTED if cond == FLOOR else COLORS_RQ1.get(cond.split(" only")[0].replace("without ", ""), INK2)
            ax.boxplot(x, positions=[y], vert=False, widths=0.55, showfliers=False, whis=(5, 95), patch_artist=True,
                       boxprops=dict(facecolor=color, edgecolor=INK2, lw=0.8, alpha=0.75),
                       whiskerprops=dict(color=INK2, lw=0.8), capprops=dict(color=INK2, lw=0.8),
                       medianprops=dict(color=INK, lw=1.6))
            ticks.append(y)
            labels.append(cond)
            y += 1
        ax.fill_between([floor.quantile(0.05), floor.quantile(0.95)], top - 0.5, y - 0.5, color=GRID, alpha=0.7,
                        lw=0, zorder=0)
        y += 0.4
    ax.set_yticks(ticks, labels, fontsize=7.5)
    ax.set_ylim(y - 0.2, -0.7)
    ax.set_xlim(left=0)
    ax.set_xlabel(xlabel)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--splits", type=int, default=300)
    args = parser.parse_args()
    cfg = load_protocol_config(args.config)
    out = results_dir(f"{RQ1_DIR}/4_blindness_test")
    df, _ = load(cfg)

    dist = run(df, cfg['windowing']['min_z_travel'], args.splits)
    det = detection(dist)
    dist.to_csv(out / "distances.csv", index=False)
    det.to_csv(out / "detection.csv", index=False)
    plot(dist, "severity_distance", "severity distance (normalized W1, mean of the four severity features)",
         out / "blindness_severity.png")
    plot(dist, "walk_type_distance", "walk-type distance (total variation of the walk-type shares)",
         out / "blindness_walk_type.png")
    with pd.option_context("display.width", 200, "display.max_columns", 10):
        print(det.round(3).to_string(index=False))
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
