"""
Tables for Exp 1 (AR rollout vs one-shot) and Exp 2/3 (joint vs conditional), from whichever main runs finished.

  Exp 1    cond_oneshot vs cond_ar: generation cost (network evaluations and wall-clock per sequence) next to
           quality. Same backbone, hyperparameters and 50k optimizer steps.
  Exp 2/3  conditional (GT label) vs joint with the GT label fixed (Exp 3, motion precision) vs joint with a
           generated label (Exp 2, label-to-motion consistency: generated motion is grouped by its generated label,
           so per-class norm W1 measures whether the motion matches its own label) + label metrics.

Output: thesis/results/main_runs/{exp1_table.csv/.tex, exp23_table.csv/.tex, exp23_class_w1.png}
Usage: python -m thesis.experiments.main_runs.summarize_main [--config PATH] [--smoke]
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from thesis.experiments.common import DEFAULT_CONFIG, RESULTS_DIR, results_dir
from thesis.experiments.main_runs.run_main import build_main_cfg
from thesis.src.utils.pipeline_utils import load_config

QUALITY = [
    ("test_dist/norm_w1_macro", "Norm W1 macro (0-2)"),
    ("test_dist/norm_w1_class0", "Norm W1 class 0"),
    ("test_dist/norm_w1_class1", "Norm W1 class 1"),
    ("test_dist/norm_w1_class2", "Norm W1 class 2"),
    ("eval_stationary/Mean_Norm_Energy_Distance", "Norm energy stationary"),
    ("test_dist/norm_energy_class3", "Norm energy class 3"),
    ("test_dist/walkaway_class3", "Class 3 walk-away share"),
    ("test_metrics/Overall_MPJAE_deg", "MPJAE (deg)"),
    ("physical_realism/mean_foot_disp_gen", "Foot displacement (m)"),
]
COST = [("test_cost/nfe_per_sequence", "Network evaluations / sequence"),
        ("test_cost/gen_ms_per_sequence", "Generation time / sequence (ms)")]
LABELS = [("test_labels/balanced_accuracy", "Label balanced accuracy (free)"),
          ("test_labels/macro_roc_auc", "Label macro ROC AUC (free)"),
          ("test_labels/quadratic_kappa", "Label quadratic kappa (free)"),
          ("test_labels/class_3_recall", "Class 3 recall (free)"),
          # label head alone: joint model as classifier with the motion on the GT path (from joint_forced_eval)
          ("test_oracle_labels/balanced_accuracy", "Label balanced accuracy (motion on GT path)"),
          ("test_oracle_labels/macro_roc_auc", "Label macro ROC AUC (motion on GT path)"),
          ("test_oracle_labels/class_3_recall", "Class 3 recall (motion on GT path)")]
INK2, MUTED, GRID, SURFACE = "#52514e", "#898781", "#e1e0d9", "#fcfcfb"
COLORS = ["#2a78d6", "#eb6834", "#1baf7a"]


def load_json(path):
    return json.loads(Path(path).read_text()) if Path(path).exists() else None


def table(runs, metrics, floor=None):
    """Rows = metrics, columns = runs (+ GT noise floor where defined)."""
    cols = {name: {label: m.get(key, np.nan) for key, label in metrics} for name, m in runs.items()}
    df = pd.DataFrame(cols)
    if floor:
        df.insert(0, "GT noise floor", [floor.get(key, np.nan) for key, _ in metrics])
    return df


def save_table(df, path_stem):
    df.to_csv(f"{path_stem}.csv")
    fmt = lambda v: "--" if not np.isfinite(v) else (f"{v:.3f}" if abs(v) < 100 else f"{v:.0f}")
    lines = ["\\begin{tabular}{l" + "r" * len(df.columns) + "}", "\\toprule",
             " & ".join(["Metric"] + list(df.columns)) + " \\\\", "\\midrule"]
    lines += [" & ".join([idx] + [fmt(float(v)) for v in row]) + " \\\\" for idx, row in df.iterrows()]
    lines += ["\\bottomrule", "\\end{tabular}"]
    Path(f"{path_stem}.tex").write_text("\n".join(lines).replace("_", "\\_"))


def plot_class_w1(runs, floor, out_path):
    classes = ["Norm W1 class 0", "Norm W1 class 1", "Norm W1 class 2"]
    keys = ["test_dist/norm_w1_class0", "test_dist/norm_w1_class1", "test_dist/norm_w1_class2"]
    x = np.arange(len(classes))
    width = 0.8 / len(runs)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for i, (name, m) in enumerate(runs.items()):
        ax.bar(x + (i - (len(runs) - 1) / 2) * width, [m.get(k, np.nan) for k in keys], width * 0.92,
               color=COLORS[i % len(COLORS)], label=name)
    if floor:
        for j, k in enumerate(keys):
            ax.hlines(floor.get(k, np.nan), j - 0.42, j + 0.42, color=MUTED, ls="--", lw=1.2,
                      label="GT noise floor" if j == 0 else None)
    ax.set_xticks(x, ["Class 0", "Class 1", "Class 2"])
    ax.set_ylabel("norm W1 (lower = better)")
    ax.set_title("Mobile realism per class: conditional vs joint", loc="left", fontweight="bold")
    ax.legend(fontsize=8)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    base = load_config(args.config)
    run_dir = lambda name: Path(build_main_cfg(base, name, smoke=args.smoke)['paths']['output_dir'])
    m = {
        "Conditional one-shot": load_json(run_dir("cond_oneshot") / "test_metrics.json"),
        "Conditional AR": load_json(run_dir("cond_ar") / "test_metrics.json"),
        "Joint, label fixed": load_json(run_dir("joint_oneshot") / "forced" / "test_metrics.json"),
        "Joint, label generated": load_json(run_dir("joint_oneshot") / "test_metrics.json"),
    }
    if m["Joint, label generated"] and m["Joint, label fixed"]:  # label-head metrics sit in the forced run's file
        m["Joint, label generated"].update({k: v for k, v in m["Joint, label fixed"].items()
                                            if k.startswith("test_oracle_labels/")})
    floor_json = load_json(RESULTS_DIR / "gt_noise_floor" / "noise_floor_test.json")
    floor = floor_json["summary"] if floor_json else None
    out_dir = results_dir("main_runs" + ("_smoke" if args.smoke else ""))
    print("Found:", {k: v is not None for k, v in m.items()})

    exp1 = {k: m[k] for k in ("Conditional one-shot", "Conditional AR") if m[k]}
    if exp1:
        df1 = table(exp1, COST + QUALITY, floor)
        save_table(df1, out_dir / "exp1_table")
        print("\n=== Exp 1: AR rollout vs one-shot (same backbone, same step budget) ===")
        print(df1.round(3).to_string())

    exp23 = {k: m[k] for k in ("Conditional one-shot", "Joint, label fixed", "Joint, label generated") if m[k]}
    if exp23:
        df23 = table(exp23, QUALITY + LABELS, floor)
        df23.loc[[label for _, label in LABELS], [c for c in df23.columns if c != "Joint, label generated"]] = np.nan
        save_table(df23, out_dir / "exp23_table")
        print("\n=== Exp 2/3: conditional vs joint (label fixed / label generated) ===")
        print(df23.round(3).to_string())
        plot_class_w1(exp23, floor, out_dir / "exp23_class_w1.png")
    print(f"\nSaved: {out_dir}")


if __name__ == "__main__":
    main()
