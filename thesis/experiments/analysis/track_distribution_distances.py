"""
Stationary track and walking strata evaluated per distribution (methodology 6.4.4): generated walks are grouped by
their OWN motion (track, stratum), real walks by theirs; per sequence, walk-away and kept-in-stratum.

For every main run and prior p0 (standard):
  stationary track  normalized W1 on the 4 stationary features: real stationary vs generated stationary, classes
                    pooled ('all') and class 3 (real class 3 vs generated label 3)
  per stratum       normalized W1 (all features; stationary stratum: 4 stationary features), classes pooled:
                    real walks of a stratum vs generated walks labelled with that stratum
  per sequence      walk-away (class-3 test sequences generated as mobile), kept in stratum
The old, paired version (generated walks grouped by the real walk they continue) is printed next to it.

Output: thesis/results/track_distribution_distances/{stationary.csv, strata.csv}
Usage:  python -m thesis.experiments.analysis.track_distribution_distances
"""

import numpy as np
import pandas as pd

from thesis.experiments.analysis.paradigm_detail import window_stratum
from thesis.experiments.analysis.dataset_overview import DISPLAY
from thesis.experiments.analysis.reference_levels import PRIORS
from thesis.experiments.common import (DEFAULT_CONFIG, load_protocol_config, load_saved_test_generations, repo_path,
                                       results_dir)
from thesis.experiments.main_runs.main_runs_stats import RUNS, Data
from thesis.src.evaluate_distributions import DistributionComparator
from thesis.src.utils.selection_metrics import FEATURES, MISSING_PENALTY, STATIONARY_IDX

COMP = DistributionComparator()
STRATA = ["steady walking", "gait initiation", "variable gait", "shuffling", "stationary"]


def group_w1(gt, gen, cols):
    """Mean normalized W1 over features (as SelectionMetricTracker._class_w1)."""
    if len(gen) == 0:
        return np.nan
    vals = []
    for j in cols:
        if np.isnan(gt[:, j]).all():
            continue
        vals.append(MISSING_PENALTY if np.isnan(gen[:, j]).all()
                    else COMP.compute_standardized_wasserstein(gt[:, j], gen[:, j]))
    return float(np.nanmean(vals)) if vals else np.nan


def main():
    cfg = load_protocol_config(DEFAULT_CONFIG)
    data = Data(cfg, results_dir("main_runs_stats") / "features.npz")
    mt = data.min_travel
    gt, gt_disp, gt_lab = data.gt_feat, data.gt_disp, data.gt_label
    ref = load_saved_test_generations(repo_path(f"thesis/data/processed/{RUNS['Conditional one-shot'][0]}"))
    gt_st = np.array([DISPLAY[window_stratum(s["gt_trans"])] for s in ref])

    sources = {name: (data.gen_feat[name], data.gen_disp[name], data.gen_label[name], d) for name, (d, _) in RUNS.items()}
    # prior p0 (standard): features cached by reference_levels, displacement and stratum from its saved generations
    z = np.load(results_dir("reference_levels") / "features.npz")
    prior_seqs = load_saved_test_generations(repo_path(PRIORS["standard"]))
    assert all(np.allclose(a["gt_trans"], b["gt_trans"], atol=1e-3) for a, b in zip(prior_seqs, ref)), "order differs"
    prior_disp = np.array([np.linalg.norm(s["gen_trans"][-1, [0, 2]] - s["gen_trans"][0, [0, 2]]) for s in prior_seqs])
    sources["Prior p0 (standard)"] = (z["standard"], prior_disp, gt_lab, None)

    all_cols = list(range(len(FEATURES)))
    st_rows, strata_rows = [], []
    for name, (gen, gen_disp, gen_lab, folder) in sources.items():
        seqs = prior_seqs if folder is None else load_saved_test_generations(repo_path(f"thesis/data/processed/{folder}"))
        gen_st = np.array([DISPLAY[window_stratum(s["gen_trans"])] for s in seqs])
        rs, qs = gt_disp < mt, gen_disp < mt
        st_rows.append({
            "run": name,
            "all (per distribution)": group_w1(gt[rs], gen[qs], STATIONARY_IDX),
            "all (paired, old)": group_w1(gt[rs], gen[rs], STATIONARY_IDX),
            "class 3 (per distribution)": group_w1(gt[rs & (gt_lab == 3)], gen[qs & (gen_lab == 3)], STATIONARY_IDX),
            "class 3 (paired, old)": group_w1(gt[gt_lab == 3], gen[gt_lab == 3], STATIONARY_IDX),
            "n gen stationary": int(qs.sum()), "n gen class-3 stationary": int((qs & (gen_lab == 3)).sum()),
            "walk-away": f"{int(((gt_lab == 3) & ~qs).sum())}/{int((gt_lab == 3).sum())}",
        })
        for st in STRATA:
            cols = STATIONARY_IDX if st == "stationary" else all_cols
            r, q = gt_st == st, gen_st == st
            strata_rows.append({"run": name, "stratum": st, "n real": int(r.sum()), "n gen": int(q.sum()),
                                "kept": int((r & q).sum()),
                                "per distribution": group_w1(gt[r], gen[q], cols),
                                "paired, old": group_w1(gt[r], gen[r], cols)})

    out = results_dir("track_distribution_distances")
    st_df, strata_df = pd.DataFrame(st_rows), pd.DataFrame(strata_rows)
    st_df.to_csv(out / "stationary.csv", index=False)
    strata_df.to_csv(out / "strata.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(st_df.round(3).to_string(index=False))
        print()
        print(strata_df.round(3).to_string(index=False))
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
