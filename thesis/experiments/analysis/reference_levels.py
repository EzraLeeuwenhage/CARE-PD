"""
Methodology 6.6: reference levels for the normalized W1 (what a perfect model and a model that learned nothing score).

Everything in normalized W1 (no energy distance), on the test set:
  - best achievable, within patients: two random halves of the real test sequences (split within each class, 100 splits)
  - best achievable, between patients: two halves of the test patients (all 10 equal splits)
  - no learning: the prior alone (standard and adaptive), generated vs. real
for three groups: walking (mobile, macro over classes 0-2, all 9 features), standing still (all stationary test
sequences, the 4 stationary features) and class 3 (13 sequences, the 4 stationary features).

Figures: reference_overlap.png  (what a value means: shifted normal distributions and their overlap)
         reference_levels.png   (the levels per group on one log axis)
Output:  thesis/results/reference_levels/{reference_levels.csv, features.npz, *.png}
Usage:   python -m thesis.experiments.analysis.reference_levels [--splits 100]
"""

import argparse
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm, wasserstein_distance

from thesis.experiments.baselines.gt_noise_floor import patient_splits, sequence_splits, split_w1, summarize
from thesis.experiments.common import (
    DEFAULT_CONFIG,
    extract_features,
    load_protocol_config,
    load_saved_test_generations,
    match_test_metadata,
    repo_path,
    results_dir,
)
from thesis.src.utils.selection_metrics import FEATURES, STATIONARY_IDX

PRIORS = {
    "standard": "thesis/results/prior_baseline/prior_baseline/prior_only_standard",
    "adaptive": "thesis/results/prior_baseline/prior_baseline/prior_only_adaptive",
}
INK, INK2, MUTED, GRID, SURFACE = "#1f1e1c", "#52514e", "#898781", "#e1e0d9", "#fcfcfb"
BLUE, ORANGE, GREY = "#2a78d6", "#eb6834", "#7a7974"


def nw1(ref, gen):
    """Normalized W1 of one feature: W1 / std of the reference (real) values."""
    ref, gen = ref[~np.isnan(ref)], gen[~np.isnan(gen)]
    if len(ref) < 2 or len(gen) == 0 or np.std(ref) < 1e-6:
        return np.nan
    return wasserstein_distance(ref, gen) / np.std(ref)


def group_w1(ref, gen, cols):
    return float(np.nanmean([nw1(ref[:, j], gen[:, j]) for j in cols]))


def split_half(feats, idx, cols, n_splits, rng):
    """Symmetric normalized W1 between two random halves of the sequences idx, mean over splits."""
    vals = []
    for _ in range(n_splits):
        p = rng.permutation(idx)
        a, b = p[: len(p) // 2], p[len(p) // 2 :]
        vals.append(0.5 * (group_w1(feats[a], feats[b], cols) + group_w1(feats[b], feats[a], cols)))
    return float(np.mean(vals))


def load(cfg, min_travel):
    cache = results_dir("reference_levels") / "features.npz"
    saved = {k: load_saved_test_generations(repo_path(d)) for k, d in PRIORS.items()}
    ref = saved["standard"]
    sevs = np.array([s["sev"] for s in ref])
    patients = np.array([m["patient"] for m in match_test_metadata(ref, cfg)])
    if cache.exists():
        z = np.load(cache)
        return sevs, patients, z["gt"], z["gt_disp"], {k: z[k] for k in PRIORS}
    gt, gt_disp, _ = extract_features([{"pose": s["gt_pose"], "trans": s["gt_trans"]} for s in ref], min_travel)
    gen = {
        k: extract_features([{"pose": s["gen_pose"], "trans": s["gen_trans"]} for s in v], min_travel)[0]
        for k, v in saved.items()
    }
    np.savez(cache, gt=gt, gt_disp=gt_disp, **gen)
    return sevs, patients, gt, gt_disp, gen


def style(ax):
    ax.tick_params(labelsize=7.5)
    ax.set_facecolor(SURFACE)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", type=int, default=100)
    args = parser.parse_args()
    cfg = load_protocol_config(DEFAULT_CONFIG)
    mt = cfg["windowing"]["min_z_travel"]
    sevs, patients, gt, disp, gen = load(cfg, mt)
    out = results_dir("reference_levels")
    rng = np.random.default_rng(0)
    all_cols = list(range(len(FEATURES)))

    # ---- walking: same procedure as gt_noise_floor (per class, all 9 features, macro over classes 0-2)
    class SimpleComparator:
        @staticmethod
        def compute_standardized_wasserstein(p, q):
            return nw1(p, q)

    rows = {}
    for level, splits in (("within", sequence_splits(sevs, args.splits, rng)), ("between", patient_splits(patients))):
        class_df, _ = summarize([split_w1(gt, disp, sevs, a, b, SimpleComparator, mt) for a, b in splits])
        rows[("walking", level)] = class_df.set_index("class")["mean"].to_dict()
    mob = disp >= mt
    for k, d in PRIORS.items():  # as logged by the test pipeline (same as all runs)
        with open(repo_path(d) / "test_metrics.json") as f:
            m = json.load(f)
        per = {c: m[f"test_dist/norm_w1_class{c}"] for c in (0, 1, 2)}
        per["macro"] = m["test_dist/norm_w1_macro"]
        rows[("walking", f"prior {k}")] = per

    # ---- standing still (all stationary test sequences) and class 3: the four stationary features
    for name, idx in (("standing still", np.flatnonzero(~mob)), ("class 3", np.flatnonzero(sevs == 3))):
        rows[(name, "within")] = {"macro": split_half(gt, idx, STATIONARY_IDX, args.splits, rng)}
        for k, g in gen.items():
            rows[(name, f"prior {k}")] = {"macro": group_w1(gt[idx], g[idx], STATIONARY_IDX)}
        print(f"{name}: n = {len(idx)}, patients {sorted(set(patients[idx]))}")

    df = pd.DataFrame([{"group": g, "reference": r, **v} for (g, r), v in rows.items()])
    df.to_csv(out / "reference_levels.csv", index=False)
    print(df.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    # ---- figure 1: what a value means (two normal distributions shifted by d standard deviations)
    within, between = rows[("walking", "within")]["macro"], rows[("walking", "between")]["macro"]
    x = np.linspace(-3.5, 6.2, 800)
    fig, ax = plt.subplots(figsize=(6.3, 2.2))
    ax.fill_between(x, norm.pdf(x), color=GRID, alpha=0.7, lw=0)
    ax.plot(x, norm.pdf(x), color=INK2, lw=1.8, label="real feature distribution")
    for d, color, label in ((within, BLUE, "within patients"), (between, ORANGE, "between patients")):
        overlap = 2 * norm.cdf(-d / 2)  # overlapping area of two unit normals d apart
        ax.plot(
            x, norm.pdf(x - d), color=color, lw=1.8, label=f"{label}: {d:.2f}$\\sigma$ apart, {overlap:.0%} overlap"
        )
    ax.set_yticks([])
    ax.set_xlabel("feature value (in standard deviations of the real data)", fontsize=8)
    ax.legend(fontsize=7.5, frameon=False, loc="upper right", bbox_to_anchor=(1.02, 1.0))
    ax.set_xlim(-3.5, 6.2)
    style(ax)
    fig.tight_layout()
    fig.savefig(out / "reference_overlap.png", dpi=250, facecolor=SURFACE)
    plt.close(fig)

    # ---- figure 2: the levels per group on one log axis
    groups = ["walking", "standing still", "class 3"]
    marks = [
        ("within", "best achievable, within patients", BLUE, "o"),
        ("between", "best achievable, between patients", ORANGE, "o"),
        ("prior standard", "prior only (standard)", GREY, "s"),
        ("prior adaptive", "prior only (adaptive)", GREY, "D"),
    ]
    fig, ax = plt.subplots(figsize=(6.3, 1.9))
    for i, g in enumerate(groups):
        ax.axhline(i, color=GRID, lw=0.8, zorder=0)
        for ref, label, color, m in marks:
            if (g, ref) in rows:
                ax.plot(
                    rows[(g, ref)]["macro"],
                    i,
                    m,
                    color=color,
                    ms=6,
                    mfc=color if ref in ("within", "between") else "white",
                    mew=1.4,
                    label=label if i == 0 else None,
                    zorder=3,
                )
    ax.set_xscale("log")
    ax.set_xticks([0.1, 0.3, 1, 3, 10], ["0.1", "0.3", "1", "3", "10"])
    ax.set_yticks(range(len(groups)), groups, fontsize=8)
    ax.invert_yaxis()
    ax.set_ylim(len(groups) - 0.5, -0.5)
    ax.set_xlabel("normalized $W_1$ (log scale)", fontsize=8)
    ax.legend(fontsize=7, frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.45))
    style(ax)
    ax.grid(axis="x", color=GRID, lw=0.6)
    fig.tight_layout()
    fig.savefig(out / "reference_levels.png", dpi=250, facecolor=SURFACE)
    plt.close(fig)
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
