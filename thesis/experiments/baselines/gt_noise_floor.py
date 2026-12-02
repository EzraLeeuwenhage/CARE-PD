"""Noise floor of the normalised W1 selection metric: ground truth against ground truth.

Generated test sequences are compared with the GT of the same patients (one prefix-conditioned sample per GT
sequence), so the primary floor compares two disjoint random halves of the GT sequences of the same set
(sequence level, split within each class; same procedure as the class-3 energy floor). A patient-level
variant (disjoint patient groups) is reported as context: it adds the variability between patients.
Each half holds about n/2 sequences, so the floor is slightly conservative (larger than at full n).

Output: thesis/results/gt_noise_floor/noise_floor_<mode>.json (and per-class and per-feature CSVs).
The "summary" in the JSON uses the same keys as the run metrics (test_dist/...).

Usage: python -m thesis.experiments.baselines.gt_noise_floor [--config PATH] [--mode test] [--splits 100]
"""

import argparse
import itertools

import numpy as np
import pandas as pd

from thesis.experiments.common import (
    DEFAULT_CONFIG,
    extract_features,
    load_gt_sequences,
    load_protocol_config,
    results_dir,
    save_json,
)
from thesis.src.utils.selection_metrics import FEATURES, STATIONARY_IDX

W1_CLASSES = (0, 1, 2)
MIN_SAMPLES = 5  # same minimum GT reference size as SelectionMetricTracker


def split_w1(feats, disps, sevs, idx_a, idx_b, comparator, min_travel):
    """Symmetric normalized W1 per class and per feature between two GT index sets (mobile sequences only)."""
    per_class, per_feat = {}, {}
    for c in W1_CLASSES:
        a = idx_a[(sevs[idx_a] == c) & (disps[idx_a] >= min_travel)]
        b = idx_b[(sevs[idx_b] == c) & (disps[idx_b] >= min_travel)]
        if len(a) < MIN_SAMPLES or len(b) < MIN_SAMPLES:
            continue
        vals = []
        for j, name in enumerate(FEATURES):
            w = 0.5 * (
                comparator.compute_standardized_wasserstein(feats[a, j], feats[b, j])
                + comparator.compute_standardized_wasserstein(feats[b, j], feats[a, j])
            )
            if np.isfinite(w):
                vals.append(w)
                per_feat[(c, name)] = w
        if vals:
            per_class[c] = float(np.mean(vals))
    return per_class, per_feat


def sequence_splits(sevs, n_splits, rng):
    """Random halves, split within each class so both halves keep the class composition."""
    for _ in range(n_splits):
        a, b = [], []
        for c in np.unique(sevs):
            idx = rng.permutation(np.flatnonzero(sevs == c))
            a.append(idx[: len(idx) // 2])
            b.append(idx[len(idx) // 2 :])
        yield np.concatenate(a), np.concatenate(b)


def patient_splits(patients):
    """All splits of the patients into two equal groups (each unordered split once)."""
    uniq = sorted(set(patients))
    for group in itertools.combinations(uniq, len(uniq) // 2):
        if uniq[0] not in group:
            continue
        in_a = np.isin(patients, group)
        yield np.flatnonzero(in_a), np.flatnonzero(~in_a)


def summarize(results):
    """results: list of (per_class, per_feat) -> per-class / macro / per-feature statistics."""
    class_rows, feat_vals = [], {}
    for c in W1_CLASSES:
        vals = [pc[c] for pc, _ in results if c in pc]
        if vals:
            class_rows.append(
                {
                    "class": c,
                    "mean": np.mean(vals),
                    "std": np.std(vals),
                    "min": np.min(vals),
                    "max": np.max(vals),
                    "n_splits": len(vals),
                }
            )
    # Macro only over splits where every class is available, so it matches the generated-vs-GT macro
    macros = [np.mean([pc[c] for c in W1_CLASSES]) for pc, _ in results if all(c in pc for c in W1_CLASSES)]
    if macros:
        class_rows.append(
            {
                "class": "macro",
                "mean": np.mean(macros),
                "std": np.std(macros),
                "min": np.min(macros),
                "max": np.max(macros),
                "n_splits": len(macros),
            }
        )
    for _, pf in results:
        for key, w in pf.items():
            feat_vals.setdefault(key, []).append(w)
    feat_rows = [
        {"class": c, "feature": f, "mean": np.mean(v), "std": np.std(v), "n_splits": len(v)}
        for (c, f), v in sorted(feat_vals.items(), key=lambda kv: (kv[0][0], FEATURES.index(kv[0][1])))
    ]
    return pd.DataFrame(class_rows), pd.DataFrame(feat_rows)


def main():
    """Computes the noise floor and writes the JSON and CSV files."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--mode", default="test", choices=["train", "eval", "test", "all"])
    parser.add_argument("--splits", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    cfg = load_protocol_config(args.config)
    min_travel = cfg["windowing"].get("min_z_travel", 0.5)
    out_dir = results_dir("gt_noise_floor")

    seqs = load_gt_sequences(cfg, args.mode)
    feats, disps, tracker = extract_features(seqs, min_travel)
    sevs = np.array([s["sev"] for s in seqs])
    patients = np.array([s["patient"] for s in seqs])
    print(
        f"[Noise Floor] {len(seqs)} {args.mode} sequences from {len(set(patients))} patients, "
        f"{int((disps >= min_travel).sum())} mobile"
    )

    rng = np.random.default_rng(args.seed)
    levels = {
        "sequence": list(sequence_splits(sevs, args.splits, rng)),
        "patient": list(patient_splits(patients)),
    }

    report = {"mode": args.mode, "n_sequences": len(seqs), "levels": {}}
    for level, splits in levels.items():
        results = [split_w1(feats, disps, sevs, a, b, tracker.comparator, min_travel) for a, b in splits]
        class_df, feat_df = summarize(results)
        class_df.to_csv(out_dir / f"noise_floor_{args.mode}_{level}_per_class.csv", index=False)
        feat_df.to_csv(out_dir / f"noise_floor_{args.mode}_{level}_per_feature.csv", index=False)
        report["levels"][level] = {"n_splits": len(splits), "per_class": class_df.to_dict(orient="records")}
        print(f"\n[{level}-level, {len(splits)} splits] normalized W1 GT vs GT (mobile)")
        print(class_df.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    # Class-3 normalized energy floor on all class-3 sequences (same computation as the run metrics)
    gt3 = feats[sevs == 3][:, STATIONARY_IDX]
    energy_floor = (
        float(
            np.nanmean(
                [
                    tracker.comparator.compute_energy_noise_floor(gt3[:, j], tracker.noise_floor_splits, tracker.seed)
                    for j in range(gt3.shape[1])
                ]
            )
        )
        if len(gt3) >= 4
        else float("nan")
    )
    print(f"\n[Class 3] normalized energy noise floor: {energy_floor:.3f} ({len(gt3)} sequences)")

    # Summary keyed like the run metrics (sequence level = primary floor)
    seq_rows = {r["class"]: r["mean"] for r in report["levels"]["sequence"]["per_class"]}
    report["summary"] = {f"test_dist/norm_w1_class{c}": float(seq_rows[c]) for c in W1_CLASSES if c in seq_rows}
    if "macro" in seq_rows:
        report["summary"]["test_dist/norm_w1_macro"] = float(seq_rows["macro"])
    report["summary"]["test_dist/norm_energy_class3"] = energy_floor
    save_json(report, out_dir / f"noise_floor_{args.mode}.json")


if __name__ == "__main__":
    main()
