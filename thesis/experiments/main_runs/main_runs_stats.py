"""
Uncertainty and detail for the main-run comparisons (Exp 1-3), from the saved test generations only (no model or GPU).

  1. Point estimates per run: norm W1 macro over classes 0-2 on all 9 features and on the 5 severity-valid features
     (metric_validity: epsilon^2 >= 0.4), per class, MPJAE, number of generated sequences that stand still
     (displacement < min_z_travel) and the class-3 walk-away share.
  2. Paired differences with 95% bootstrap intervals, resampling (a) test sequences and (b) test patients (6, so
     coarse). Both runs of a comparison use the same resampled sequences, so the interval is about the difference.
  3. Norm W1 per feature and class, and the dispersion ratio std_gen / std_GT per feature and class.

Runs: Main-cond_oneshot, Main-cond_ar, Main-joint_oneshot/forced (GT label fixed), Main-joint_oneshot (label
generated; its sequences are binned by the generated label, as in the selection metric). GT features are shared
(checked: identical test sequences in every run). Features are cached in features.npz; delete it to re-extract.

Output: thesis/results/main_runs_stats/{point_estimates.csv, differences.csv, per_feature_w1.csv, dispersion.csv,
        main_runs_stats.png, features.npz}
Usage: python -m thesis.experiments.main_runs.main_runs_stats [--config PATH] [--n_boot 1000]
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import wasserstein_distance

from thesis.experiments.common import (DEFAULT_CONFIG, load_protocol_config, load_saved_test_generations,
                                       match_test_metadata, repo_path, results_dir)
from thesis.experiments.common import extract_features as extract_seq_features
from thesis.src.evaluate_smpl import SMPLEvaluator
from thesis.src.utils.selection_metrics import FEATURES, MISSING_PENALTY

RUNS = {  # name: (folder under data/processed, label source for the generated side)
    "Conditional one-shot": ("Main-cond_oneshot", "gt"),
    "Conditional AR": ("Main-cond_ar", "gt"),
    "Joint, label fixed": ("Main-joint_oneshot/forced", "gt"),
    "Joint, label generated": ("Main-joint_oneshot", "gen"),
}
COMPARISONS = [  # (run, reference): difference = run - reference
    ("Conditional AR", "Conditional one-shot"),
    ("Joint, label fixed", "Conditional one-shot"),
    ("Joint, label generated", "Conditional one-shot"),
    ("Joint, label generated", "Joint, label fixed"),
]
# Severity-sensitive set (Section 6.7.1, foundation_check.SEV_FEATURES): Macro (4)
VALID_FEATURES = ("mean_step_length", "mean_global_walking_speed", "ankle_bradykinesia", "spine_rigidity")
VALID_IDX = [FEATURES.index(f) for f in VALID_FEATURES]
W1_CLASSES, MIN_SAMPLES, PREFIX_LEN = (0, 1, 2), 5, 15
INK, INK2, MUTED, GRID, BLUE, ORANGE, SURFACE = "#1f1e1c", "#52514e", "#898781", "#e1e0d9", "#2a78d6", "#e8692f", "#fcfcfb"


def std_w1(gt, gen):
    gt, gen = gt[~np.isnan(gt)], gen[~np.isnan(gen)]
    if len(gt) == 0:
        return np.nan
    if len(gen) == 0:
        return MISSING_PENALTY
    sd = float(np.std(gt))
    return wasserstein_distance(gt, gen) / (sd + 1e-6) if sd > 1e-6 else 0.0


class Data:
    """Features, displacements and labels of GT and every run, plus per-sequence patient and MPJAE."""

    def __init__(self, cfg, cache):
        self.min_travel = cfg['windowing']['min_z_travel']
        saved = {name: load_saved_test_generations(repo_path(f"thesis/data/processed/{d}")) for name, (d, _) in RUNS.items()}
        ref = saved["Conditional one-shot"]
        for name, s in saved.items():
            if len(s) != len(ref) or not all(np.allclose(a["gt_trans"], b["gt_trans"], atol=1e-3) for a, b in zip(s, ref)):
                raise ValueError(f"{name}: test sequences differ from the one-shot run")
        self.patient = np.array([m["patient"] for m in match_test_metadata(ref, cfg)])
        self.gt_label = np.array([s["sev"] for s in ref])
        self.gen_label = {name: self._gen_labels(d, src) for name, (d, src) in RUNS.items()}

        if cache.exists():
            z = np.load(cache)
            self.gt_feat, self.gt_disp = z["gt_feat"], z["gt_disp"]
            self.gen_feat = {n: z[f"feat_{i}"] for i, n in enumerate(RUNS)}
            self.gen_disp = {n: z[f"disp_{i}"] for i, n in enumerate(RUNS)}
            self.mpjae = {n: z[f"mpjae_{i}"] for i, n in enumerate(RUNS)}
        else:
            print("[Stats] Extracting features (GT once, then each run) ...")
            self.gt_feat, self.gt_disp, _ = extract_seq_features(
                [{"pose": s["gt_pose"], "trans": s["gt_trans"]} for s in ref], self.min_travel)
            self.gen_feat, self.gen_disp, self.mpjae = {}, {}, {}
            for name, s in saved.items():
                print(f"  {name}")
                self.gen_feat[name], self.gen_disp[name], _ = extract_seq_features(
                    [{"pose": x["gen_pose"], "trans": x["gen_trans"]} for x in s], self.min_travel)
                self.mpjae[name] = self._mpjae(s)
            np.savez(cache, gt_feat=self.gt_feat, gt_disp=self.gt_disp,
                     **{f"feat_{i}": self.gen_feat[n] for i, n in enumerate(RUNS)},
                     **{f"disp_{i}": self.gen_disp[n] for i, n in enumerate(RUNS)},
                     **{f"mpjae_{i}": self.mpjae[n] for i, n in enumerate(RUNS)})
        self.n_frames = np.array([max(len(s["gt_pose"]) - PREFIX_LEN, 0) for s in ref])

    def _gen_labels(self, folder, source):
        if source == "gt":
            return self.gt_label
        with open(repo_path(f"thesis/data/processed/{folder}/h36m/gen_labels.json")) as f:
            sevs = json.load(f)["key_to_severity"]
        return np.array([int(sevs[k]) for k in sorted(sevs)])

    @staticmethod
    def _mpjae(saved):
        """Per-sequence MPJAE (degrees) over the generated frames, as in the test pipeline."""
        ev = SMPLEvaluator(fps=30, num_workers=1)
        out = []
        for s in saved:
            gt, gen = torch.as_tensor(s["gt_pose"]).float(), torch.as_tensor(s["gen_pose"]).float()
            out.append(float(ev.compute_mpjae(gt[None, PREFIX_LEN:], gen[None, PREFIX_LEN:])) * 180.0 / np.pi
                       if len(gt) > PREFIX_LEN else np.nan)
        return np.array(out)

    def class_feature_w1(self, run, idx):
        """{class: per-feature norm W1 (9,)} on mobile sequences of the resampled indices idx."""
        out = {}
        for c in W1_CLASSES:
            g = idx[(self.gt_label[idx] == c) & (self.gt_disp[idx] >= self.min_travel)]
            q = idx[(self.gen_label[run][idx] == c) & (self.gen_disp[run][idx] >= self.min_travel)]
            if len(g) < MIN_SAMPLES:
                continue
            out[c] = (np.full(len(FEATURES), MISSING_PENALTY) if len(q) == 0 else
                      np.array([std_w1(self.gt_feat[g, j], self.gen_feat[run][q, j]) for j in range(len(FEATURES))]))
        return out

    def summary(self, run, idx):
        """(macro W1 all features, macro W1 valid features, frame-weighted MPJAE); NaN when a class is missing."""
        cw = self.class_feature_w1(run, idx)
        if len(cw) < len(W1_CLASSES):
            return np.nan, np.nan, np.nan
        w = self.n_frames[idx]
        ok = ~np.isnan(self.mpjae[run][idx])
        return (float(np.mean([np.nanmean(v) for v in cw.values()])),
                float(np.mean([np.nanmean(v[VALID_IDX]) for v in cw.values()])),
                float(np.average(self.mpjae[run][idx][ok], weights=w[ok])))


def point_estimates(data):
    idx, rows = np.arange(len(data.gt_label)), []
    for run in RUNS:
        w1_all, w1_valid, mpjae = data.summary(run, idx)
        cw = data.class_feature_w1(run, idx)
        gen3 = data.gen_label[run] == 3
        rows.append({
            "run": run, "norm_w1_macro": w1_all, "norm_w1_macro_sev4": w1_valid, "mpjae_deg": mpjae,
            **{f"norm_w1_class{c}": np.nanmean(v) for c, v in cw.items()},
            **{f"norm_w1_sev4_class{c}": np.nanmean(v[VALID_IDX]) for c, v in cw.items()},
            "n_gen_stationary": int((data.gen_disp[run] < data.min_travel).sum()),
            "n_gt_stationary": int((data.gt_disp < data.min_travel).sum()),
            "n_gen_class3": int(gen3.sum()),
            "class3_walkaway": float((data.gen_disp[run][gen3] >= data.min_travel).mean()) if gen3.any() else np.nan,
        })
    return pd.DataFrame(rows)


def bootstrap(data, n_boot, seed=0):
    """Per resample and run: (w1 all, w1 valid, mpjae), for sequence and patient resampling."""
    rng = np.random.default_rng(seed)
    n = len(data.gt_label)
    patients = np.unique(data.patient)
    by_patient = {p: np.flatnonzero(data.patient == p) for p in patients}
    out = {}
    for scheme in ("sequence", "patient"):
        draws = []
        for _ in range(n_boot):
            if scheme == "sequence":
                idx = rng.integers(0, n, n)
            else:
                idx = np.concatenate([by_patient[p] for p in rng.choice(patients, len(patients))])
            draws.append({run: data.summary(run, idx) for run in RUNS})
        out[scheme] = draws
    return out


def differences(point, boot):
    pe = point.set_index("run")
    rows = []
    for run, ref in COMPARISONS:
        for k, (col, label) in enumerate([("norm_w1_macro", "norm W1 (9 features)"),
                                          ("norm_w1_macro_sev4", "norm W1 (4 severity features)"),
                                          ("mpjae_deg", "MPJAE (deg)")]):
            row = {"comparison": f"{run} - {ref}", "metric": label, "difference": pe.loc[run, col] - pe.loc[ref, col]}
            for scheme, draws in boot.items():
                d = np.array([b[run][k] - b[ref][k] for b in draws])
                d = d[~np.isnan(d)]
                lo, hi = np.percentile(d, [2.5, 97.5]) if len(d) else (np.nan, np.nan)
                row.update({f"{scheme}_lo": lo, f"{scheme}_hi": hi, f"{scheme}_p_gt0": float((d > 0).mean()),
                            f"{scheme}_n_valid": len(d)})
            rows.append(row)
    return pd.DataFrame(rows)


def per_feature_and_dispersion(data):
    idx = np.arange(len(data.gt_label))
    w1_rows, disp_rows = [], []
    for run in RUNS:
        for c, vals in data.class_feature_w1(run, idx).items():
            g = (data.gt_label == c) & (data.gt_disp >= data.min_travel)
            q = (data.gen_label[run] == c) & (data.gen_disp[run] >= data.min_travel)
            for j, f in enumerate(FEATURES):
                w1_rows.append({"run": run, "class": c, "feature": f, "valid": f in VALID_FEATURES, "norm_w1": vals[j]})
                sd_gt, sd_gen = np.nanstd(data.gt_feat[g, j]), np.nanstd(data.gen_feat[run][q, j])
                disp_rows.append({"run": run, "class": c, "feature": f,
                                  "ratio": sd_gen / sd_gt if sd_gt > 1e-9 and q.sum() > 1 else np.nan})
    return pd.DataFrame(w1_rows), pd.DataFrame(disp_rows)


def plot(diff, w1, out_path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.2), gridspec_kw={"width_ratios": [1.1, 1]})
    fig.patch.set_facecolor(SURFACE)

    d = diff[diff.metric != "MPJAE (deg)"].reset_index(drop=True)
    y = np.arange(len(d))[::-1]
    for yi, (_, r) in zip(y, d.iterrows()):
        ax1.plot([r.patient_lo, r.patient_hi], [yi - 0.12] * 2, color=MUTED, lw=2, solid_capstyle="round")
        ax1.plot([r.sequence_lo, r.sequence_hi], [yi + 0.12] * 2, color=BLUE, lw=2, solid_capstyle="round")
        ax1.scatter([r.difference], [yi], color=INK, s=28, zorder=3, edgecolor=SURFACE, linewidth=1.5)
    ax1.axvline(0, color=INK2, lw=1)
    ax1.set_yticks(y)
    ax1.set_yticklabels([f"{r.comparison}\n{r.metric}" for _, r in d.iterrows()], fontsize=8)
    ax1.set_xlabel("difference in norm W1 macro (lower = run closer to GT)")
    ax1.set_title("Paired differences, 95% bootstrap intervals", loc="left", fontweight="bold", fontsize=10)
    ax1.plot([], [], color=BLUE, lw=2, label="resampling sequences")
    ax1.plot([], [], color=MUTED, lw=2, label="resampling patients (6)")
    ax1.legend(frameon=False, fontsize=8, loc="lower right")

    m = w1.groupby(["run", "feature"]).norm_w1.mean().unstack().reindex(index=list(RUNS), columns=list(FEATURES))
    yf = np.arange(len(FEATURES))[::-1]
    markers = ["o", "s", "^", "D"]
    for k, run in enumerate(RUNS):
        ax2.scatter(m.loc[run], yf + (k - 1.5) * 0.15, s=26, marker=markers[k], label=run,
                    color=[BLUE, ORANGE, INK2, MUTED][k], edgecolor=SURFACE, linewidth=0.8, zorder=3)
    ax2.set_yticks(yf)
    ax2.set_yticklabels([f + ("  *" if f in VALID_FEATURES else "") for f in FEATURES], fontsize=8)
    ax2.set_xlabel("norm W1, mean over classes 0-2 (* = severity-valid feature)")
    ax2.set_title("Norm W1 per feature", loc="left", fontweight="bold", fontsize=10)
    ax2.legend(frameon=False, fontsize=8, loc="lower right")

    for ax in (ax1, ax2):
        ax.set_facecolor(SURFACE)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--n_boot", type=int, default=1000)
    args = parser.parse_args()

    out_dir = results_dir("main_runs_stats")
    data = Data(load_protocol_config(args.config), out_dir / "features.npz")
    print("[Stats] test patients per class:",
          {c: sorted(set(data.patient[data.gt_label == c])) for c in range(4)})

    point = point_estimates(data)
    diff = differences(point, bootstrap(data, args.n_boot))
    w1, disp = per_feature_and_dispersion(data)

    point.to_csv(out_dir / "point_estimates.csv", index=False)
    diff.to_csv(out_dir / "differences.csv", index=False)
    w1.to_csv(out_dir / "per_feature_w1.csv", index=False)
    disp.to_csv(out_dir / "dispersion.csv", index=False)
    plot(diff, w1, out_dir / "main_runs_stats.png")

    pd.set_option("display.width", 200)
    print("\nPoint estimates:\n", point.round(3).T.to_string())
    print("\nDifferences:\n", diff.round(3).to_string(index=False))
    geo = disp.assign(log=np.log(disp.ratio)).groupby(["run", "class"]).log.mean().apply(np.exp).unstack()
    print("\nDispersion ratio, geometric mean over features (1 = GT spread):\n", geo.round(3).to_string())
    print(f"\nSaved: {out_dir}")


if __name__ == "__main__":
    main()
