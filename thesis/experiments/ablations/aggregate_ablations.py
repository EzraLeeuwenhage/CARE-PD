"""
Builds the ablation / baseline table from the saved test metrics.

Rows: GT noise floor (sequence level), prior-only baselines, reference (mean of ref seeds), reference seed spread
(|ref_s0 - ref_s1|, the run-to-run variation to compare deltas against), each ablation (core + optional runs that
exist). Δ = value - reference mean.
Metric columns that are empty for every row (e.g. label metrics for the conditional model) are dropped.

Output: thesis/results/ablations/ablation_table.csv and ablation_table.tex

Usage: python -m thesis.experiments.ablations.aggregate_ablations [--config PATH] [--smoke]
"""

import argparse
import json

import numpy as np
import pandas as pd

from thesis.experiments.common import DEFAULT_CONFIG, RESULTS_DIR, results_dir
from thesis.experiments.ablations.run_ablation import ALL_RUNS, build_cfg, metrics_path
from thesis.src.utils.pipeline_utils import load_config

METRICS = [
    ("test_dist/norm_w1_macro", "Norm W1 macro (0-2)"),
    ("test_dist/norm_w1_class0", "Norm W1 cls 0"),
    ("test_dist/norm_w1_class1", "Norm W1 cls 1"),
    ("test_dist/norm_w1_class2", "Norm W1 cls 2"),
    ("test_dist/norm_energy_class3", "Norm energy cls 3"),
    ("eval_stationary/Mean_Norm_Energy_Distance", "Stationary norm energy"),
    ("test_metrics/Overall_MPJAE_deg", "MPJAE (deg)"),
    ("physical_realism/mean_floating_gen", "Floating (m)"),
    ("physical_realism/mean_foot_disp_gen", "Foot disp. (m)"),
    ("test_labels/balanced_accuracy", "Label bal. acc."),
    ("test_labels/macro_roc_auc", "Label macro AUC"),
]


def load(path):
    with open(path) as f:
        return json.load(f)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--smoke", action="store_true", help="Aggregate the '-smoke' runs into results/ablations_smoke/")
    args = parser.parse_args()

    base_cfg = load_config(args.config)
    rows = {}

    floor_path = RESULTS_DIR / "gt_noise_floor" / "noise_floor_test.json"
    if floor_path.exists():
        rows["GT noise floor"] = load(floor_path)["summary"]
    for p in sorted((RESULTS_DIR / "prior_baseline").glob("*/test_metrics.json")):
        rows[p.parent.name.replace("_", " ")] = load(p)

    runs = {}
    for name in ALL_RUNS:
        path = metrics_path(build_cfg(base_cfg, name, smoke=args.smoke))
        if path.exists():
            runs[name] = load(path)

    refs = [runs[n] for n in ("ref_s0", "ref_s1") if n in runs]
    ref_mean, spread = {}, {}
    if refs:
        ref_mean = {k: float(np.mean([r[k] for r in refs if k in r])) for k, _ in METRICS if any(k in r for r in refs)}
        rows["reference (mean of seeds)"] = ref_mean
        if len(refs) == 2:
            spread = {k: abs(refs[0][k] - refs[1][k]) for k, _ in METRICS if k in refs[0] and k in refs[1]}
            rows["reference seed spread"] = spread

    table = [{"run": label, **{col: metrics.get(key, np.nan) for key, col in METRICS}} for label, metrics in rows.items()]
    for name, metrics in runs.items():
        if name.startswith("ref_"):
            continue
        row = {"run": name}
        for key, col in METRICS:
            v = metrics.get(key, np.nan)
            row[col] = v
            if key in ref_mean and np.isfinite(v):
                row[f"Δ {col}"] = v - ref_mean[key]
        table.append(row)

    df = pd.DataFrame(table).dropna(axis=1, how="all")
    out_dir = results_dir("ablations_smoke" if args.smoke else "ablations")
    df.to_csv(out_dir / "ablation_table.csv", index=False)

    # Plain LaTeX tabular (values only), no extra dependencies
    cols = ["run"] + [col for _, col in METRICS if col in df.columns]
    fmt = lambda v: "--" if (isinstance(v, float) and not np.isfinite(v)) else (f"{v:.3f}" if isinstance(v, float) else str(v))
    lines = ["\\begin{tabular}{l" + "r" * (len(cols) - 1) + "}", " & ".join(cols) + " \\\\ \\hline"]
    lines += [" & ".join(fmt(r.get(c, np.nan)) for c in cols) + " \\\\" for r in table]
    lines.append("\\end{tabular}")
    (out_dir / "ablation_table.tex").write_text("\n".join(lines).replace("_", "\\_"))

    print(df.to_string(index=False))
    if spread:
        print(f"\nReference seed spread on norm W1 macro: {spread.get('test_dist/norm_w1_macro', float('nan')):.3f}")
    print(f"Saved: {out_dir / 'ablation_table.csv'} and ablation_table.tex")


if __name__ == "__main__":
    main()
