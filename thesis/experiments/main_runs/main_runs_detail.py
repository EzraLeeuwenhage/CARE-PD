"""
Per-feature and per-stratum detail for the main runs, from the cached features of main_runs_stats (no model or GPU).

  A. Per feature: norm W1 per feature and class (mobile, classes 0-2) for every run, next to the per-feature GT noise
     floor (gt_noise_floor, sequence level), plus the signed bias (median gen - median GT) / std GT, which says in
     which direction a feature is off (e.g. too slow, too short steps).
  B. Walking strata: norm W1 per stratum of the recording the test sequence comes from (metadata, as used for
     oversampling and in strata_and_dispersion; classes pooled), with a split-half GT floor per stratum (same
     procedure as the global floor). Plus stratum agreement per window: the rule of Section 6.1 (thesis.src.walking_strata)
     applied to the GT test window and to the generated window (observed + generated frames). The two differ: a
     window cut from an initiation recording is mostly steady walking.

Runs and label grouping as in main_runs_stats (joint, label generated: classes by the generated label in A; strata in
B are a property of the test sequence, not of the label).

Output: thesis/results/main_runs_detail/{per_feature.csv, strata_w1.csv, strata_agreement.csv,
        per_feature_<group>.png, strata_<group>.png} for group in {paradigm, joint}
Usage: python -m thesis.experiments.main_runs.main_runs_detail [--config PATH] [--splits 100]
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from thesis.experiments.common import (DEFAULT_CONFIG, load_protocol_config, load_saved_test_generations,
                                       match_test_metadata, repo_path, results_dir)
from thesis.experiments.main_runs.main_runs_stats import RUNS, VALID_FEATURES, W1_CLASSES, MIN_SAMPLES, Data, std_w1
from thesis.src.walking_strata import STRATA, classify_eval_window
from thesis.src.utils.selection_metrics import FEATURES, MISSING_PENALTY

COLORS = dict(zip(RUNS, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]))  # categorical slots 1-4, fixed per run
GROUPS = {  # figure suffix: runs compared (one-shot vs AR rollout; class-conditional vs joint)
    "paradigm": ["Conditional one-shot", "Conditional AR"],
    "joint": ["Conditional one-shot", "Joint, label fixed", "Joint, label generated"],
}
INK, INK2, MUTED, GRID, SURFACE = "#1f1e1c", "#52514e", "#898781", "#e1e0d9", "#fcfcfb"


def pretty(name):
    return name.replace("_", " ").replace("mean ", "").capitalize()


def per_feature(data):
    floor = pd.read_csv(repo_path("thesis/results/gt_noise_floor/noise_floor_test_sequence_per_feature.csv"))
    floor = floor.set_index(["class", "feature"])["mean"]
    rows = []
    for run in RUNS:
        for c in W1_CLASSES:
            g = (data.gt_label == c) & (data.gt_disp >= data.min_travel)
            q = (data.gen_label[run] == c) & (data.gen_disp[run] >= data.min_travel)
            if g.sum() < MIN_SAMPLES:
                continue
            for j, f in enumerate(FEATURES):
                gt, gen = data.gt_feat[g, j], data.gen_feat[run][q, j]
                sd = np.nanstd(gt)
                bias = ((np.nanmedian(gen) - np.nanmedian(gt)) / sd
                        if q.sum() and sd > 1e-9 and not np.isnan(gen).all() else np.nan)
                rows.append({"run": run, "class": c, "feature": f, "valid": f in VALID_FEATURES,
                             "n_gt": int(g.sum()), "n_gen": int(q.sum()),
                             "norm_w1": MISSING_PENALTY if q.sum() == 0 else std_w1(gt, gen),
                             "floor": float(floor.get((c, f), np.nan)), "bias": bias})
    return pd.DataFrame(rows)


def class_w1(gt, gen):
    """Mean standardized W1 over features, as SelectionMetricTracker._class_w1."""
    vals = []
    for j in range(gt.shape[1]):
        if np.isnan(gt[:, j]).all():
            continue
        vals.append(MISSING_PENALTY if np.isnan(gen[:, j]).all() else std_w1(gt[:, j], gen[:, j]))
    return float(np.nanmean(vals)) if vals else np.nan


def strata_w1(data, strata, n_splits, rng):
    rows = []
    for st in STRATA:
        idx = np.flatnonzero(strata == st)
        if len(idx) < 2:
            continue
        halves = []
        for _ in range(n_splits):
            p = rng.permutation(idx)
            halves.append(class_w1(data.gt_feat[p[:len(p) // 2]], data.gt_feat[p[len(p) // 2:]]))
        for run in RUNS:
            rows.append({"run": run, "stratum": st, "n": len(idx), "norm_w1": class_w1(data.gt_feat[idx],
                                                                                      data.gen_feat[run][idx]),
                         "floor": float(np.nanmean(halves))})
    return pd.DataFrame(rows)


def auto_stratum(trans):
    return classify_eval_window(trans)  # Section 6.1 rule on the evaluated window


def strata_agreement(saved):
    gt = [auto_stratum(s["gt_trans"]) for s in saved[next(iter(RUNS))]]
    rows = []
    for run, seqs in saved.items():
        gen = [auto_stratum(s["gen_trans"]) for s in seqs]
        for a, b in zip(gt, gen):
            rows.append({"run": run, "gt_stratum": a, "gen_stratum": b})
    return pd.DataFrame(rows)


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_facecolor(SURFACE)


def plot_features(df, runs, out_path):
    feats = [f for f in VALID_FEATURES] + [f for f in FEATURES if f not in VALID_FEATURES]
    y = {f: i for i, f in enumerate(reversed(feats))}
    fig, axes = plt.subplots(1, len(W1_CLASSES), figsize=(14, 5.2), sharey=True)
    off = np.linspace(-0.2, 0.2, len(runs))
    for ax, c in zip(axes, W1_CLASSES):
        d = df[df["class"] == c]
        for f, yi in y.items():
            fl = d[d.feature == f].floor.iloc[0]
            ax.plot([fl, fl], [yi - 0.4, yi + 0.4], color=INK2, ls="--", lw=1.2, zorder=2)
        for k, run in enumerate(runs):
            col = COLORS[run]
            g = d[d.run == run]
            ax.scatter(g.norm_w1, [y[f] + off[k] for f in g.feature], s=34, color=col, edgecolor=SURFACE,
                       linewidth=1, zorder=3, label=run)
        ax.axhline(len(FEATURES) - len(VALID_FEATURES) - 0.5, color=MUTED, lw=0.8)
        ax.set_title(f"Class {c} (n GT = {int(d.n_gt.max())})", loc="left", fontweight="bold", fontsize=10)
        ax.set_xlabel("norm W1 (lower is better; dashed: GT floor)")
        style(ax)
    axes[0].set_yticks(list(y.values()), [pretty(f) for f in y])
    axes[0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.text(0.01, 0.97, "Top four: severity-sensitive features", fontsize=8, color=INK2)
    fig.patch.set_facecolor(SURFACE)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out_path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def plot_strata(sdf, agr, runs, out_path):
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(14, 4.6), gridspec_kw={"width_ratios": [1.1, 1]})
    y = {st: i for i, st in enumerate(reversed(STRATA))}
    off = np.linspace(-0.2, 0.2, len(runs))
    for st, yi in y.items():
        d = sdf[sdf.stratum == st]
        if len(d):
            ax.plot([d.floor.iloc[0]] * 2, [yi - 0.4, yi + 0.4], color=INK2, ls="--", lw=1.2, zorder=2)
    for k, run in enumerate(runs):
        col = COLORS[run]
        g = sdf[sdf.run == run]
        ax.scatter(g.norm_w1, [y[s] + off[k] for s in g.stratum], s=34, color=col, edgecolor=SURFACE, linewidth=1,
                   zorder=3, label=run)
    n = sdf.groupby("stratum").n.first()
    ax.set_yticks(list(y.values()), [f"{st.replace('_', ' ')} (n = {n.get(st, 0)})" for st in y])
    ax.set_xscale("log")
    ax.set_xlabel("norm W1, classes pooled (log scale, lower is better; dashed: GT floor)")
    ax.set_title("Realism per stratum of the recording", loc="left", fontweight="bold", fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    style(ax)

    # Agreement: share of generated windows in the same (automatic) stratum as their GT window; strata with n >= 5
    agr = agr.assign(same=agr.gt_stratum == agr.gen_stratum)
    cnt = agr[agr.run == next(iter(RUNS))].gt_stratum.value_counts()
    shown = [st for st in STRATA if cnt.get(st, 0) >= 5]
    y2 = {st: i for i, st in enumerate(reversed(shown))}
    share = agr.groupby(["run", "gt_stratum"]).same.mean().unstack()
    for k, run in enumerate(runs):
        col = COLORS[run]
        ax2.barh([y2[st] + off[k] for st in shown], share.loc[run].reindex(shown).values, height=0.8 / (len(runs) + 1), color=col)
    ax2.set_yticks(list(y2.values()), [f"{st.replace('_', ' ')} (n = {cnt[st]})" for st in y2])
    ax2.set_xlim(0, 1)
    ax2.set_xlabel("share of generated windows in the same stratum as the GT window")
    ax2.set_title("Stratum agreement per GT window (automatic rule, n >= 5)", loc="left", fontweight="bold",
                  fontsize=10)
    style(ax2)
    fig.patch.set_facecolor(SURFACE)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--splits", type=int, default=100)
    args = parser.parse_args()

    cfg = load_protocol_config(args.config)
    cache = results_dir("main_runs_stats") / "features.npz"
    if not cache.exists():
        raise SystemExit(f"Run main_runs_stats first (needs {cache})")
    data = Data(cfg, cache)
    saved = {run: load_saved_test_generations(repo_path(f"thesis/data/processed/{d}")) for run, (d, _) in RUNS.items()}
    strata = np.array([m["stratum"] for m in match_test_metadata(saved[next(iter(RUNS))], cfg)])

    out_dir = results_dir("main_runs_detail")
    fdf = per_feature(data)
    sdf = strata_w1(data, strata, args.splits, np.random.default_rng(0))
    agr = strata_agreement(saved)
    fdf.to_csv(out_dir / "per_feature.csv", index=False)
    sdf.to_csv(out_dir / "strata_w1.csv", index=False)
    agr.to_csv(out_dir / "strata_agreement.csv", index=False)
    for tag, runs in GROUPS.items():
        plot_features(fdf, runs, out_dir / f"per_feature_{tag}.png")
        plot_strata(sdf, agr, runs, out_dir / f"strata_{tag}.png")

    pd.set_option("display.width", 220)
    print("\nNorm W1 per feature, mean over classes 0-2 (floor = GT split-half):")
    t = fdf.groupby(["feature", "run"]).norm_w1.mean().unstack().reindex(columns=list(RUNS))
    t["floor"] = fdf.groupby("feature").floor.mean()
    print(t.reindex(list(VALID_FEATURES) + [f for f in FEATURES if f not in VALID_FEATURES]).round(3).to_string())
    print("\nBias (median gen - median GT) / std GT, mean over classes 0-2:")
    print(fdf.groupby(["feature", "run"]).bias.mean().unstack().reindex(columns=list(RUNS)).round(2).to_string())
    print("\nNorm W1 per stratum:")
    s = sdf.pivot(index="stratum", columns="run", values="norm_w1").reindex(index=STRATA, columns=list(RUNS))
    s["floor"], s["n"] = sdf.groupby("stratum").floor.first(), sdf.groupby("stratum").n.first()
    print(s.round(3).to_string())
    print("\nAuto stratum of GT vs metadata stratum (sanity):",
          f"{np.mean(agr[agr.run == next(iter(RUNS))].gt_stratum.to_numpy() == strata):.2f} agree")
    for run in RUNS:
        a = agr[agr.run == run]
        print(f"\nStratum confusion, {run} (rows GT, cols generated):")
        print(pd.crosstab(a.gt_stratum, a.gen_stratum).reindex(index=STRATA, columns=STRATA, fill_value=0).to_string())
    print(f"\nSaved: {out_dir}")


if __name__ == "__main__":
    main()
