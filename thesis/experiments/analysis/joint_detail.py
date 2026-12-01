"""
Exp 2/3 detail: what the joint gait-severity model does against the class-conditional one-shot model. Saved test
generations and the cached features of main_runs_stats only (no model or GPU).

  1  feature boxplots   GT / class-conditional / joint with the true label / joint with the generated label, per class
                        (mobile sequences). Joint, generated label: sequences grouped by their generated label, as in
                        the selection metric, so the boxes show whether motion and generated label agree
  2  stratum agreement  Section 6.1 rule on the evaluated window of GT and of each generated sequence
  3  label confusion    GT class against generated label (free generation)

Output: thesis/results/joint_detail/{joint_features.png, strata_agreement.csv, label_confusion.csv}
Usage: python -m thesis.experiments.analysis.joint_detail
"""

import argparse
import json

import numpy as np
import pandas as pd

from thesis.experiments.analysis.dataset_overview import DISPLAY
from thesis.experiments.analysis.paradigm_detail import plot_features, window_stratum
from thesis.experiments.common import DEFAULT_CONFIG, load_protocol_config, load_saved_test_generations, repo_path, \
    results_dir
from thesis.experiments.main_runs.main_runs_stats import RUNS

DIRS = {"class-conditional": "Main-cond_oneshot", "joint, true label": "Main-joint_oneshot/forced",
        "joint, generated label": "Main-joint_oneshot"}
FEATURE_RUN = {"class-conditional": "Conditional one-shot", "joint, true label": "Joint, label fixed",
               "joint, generated label": "Joint, label generated"}
COLORS = {"GT": "#898781", "class-conditional": "#2a78d6", "joint, true label": "#1baf7a",
          "joint, generated label": "#eda100"}
BOX_FEATURES = {
    "mean_step_length": "step length (m)",
    "spine_rigidity": "spine rigidity (trunk rotation, deg)",
    "ankle_bradykinesia": "ankle bradykinesia (amplitude AUC)",
    "mean_global_walking_speed": "global walking speed (m/s)",
}


def generated_labels():
    with open(repo_path(f"thesis/data/processed/{DIRS['joint, generated label']}/h36m/gen_labels.json")) as f:
        sevs = json.load(f)["key_to_severity"]
    return np.array([int(sevs[k]) for k in sorted(sevs)])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    args = parser.parse_args()
    cfg = load_protocol_config(args.config)
    out = results_dir("joint_detail")

    seqs = {m: load_saved_test_generations(repo_path(f"thesis/data/processed/{d}")) for m, d in DIRS.items()}
    gt_label = np.array([s["sev"] for s in seqs["class-conditional"]])
    gen_label = generated_labels()
    feats, names = np.load(repo_path("thesis/results/main_runs_stats/features.npz")), list(RUNS)
    sources = {"GT": (feats["gt_feat"], feats["gt_disp"], gt_label)}
    for m, run in FEATURE_RUN.items():
        i = names.index(run)
        sources[m] = (feats[f"feat_{i}"], feats[f"disp_{i}"], gen_label if m == "joint, generated label" else gt_label)
    plot_features(sources, COLORS, BOX_FEATURES, cfg['windowing']['min_z_travel'], out / "joint_features.png")

    gt_st = [DISPLAY[window_stratum(s["gt_trans"])] for s in seqs["class-conditional"]]
    gen_st = {m: [DISPLAY[window_stratum(s["gen_trans"])] for s in seqs[m]] for m in DIRS}
    agree = pd.DataFrame([{"stratum": st, "n": gt_st.count(st),
                           **{m: sum(g == st == h for g, h in zip(gt_st, gen_st[m])) for m in DIRS}}
                          for st in dict.fromkeys(gt_st)]).sort_values("n", ascending=False)
    confusion = pd.crosstab(pd.Series(gt_label, name="GT class"), pd.Series(gen_label, name="generated label"))

    agree.to_csv(out / "strata_agreement.csv", index=False)
    confusion.to_csv(out / "label_confusion.csv")
    print(agree.to_string(index=False))
    print(confusion)
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
