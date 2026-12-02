"""Compares autoregressive (AR) rollout and one-shot generation of the class-conditional model.

Expectation: one-shot keeps the walk globally consistent (speed and step rhythm stay stable over the sequence), while
AR rollout adapts better to the walking phase locally (it re-conditions on its own last frames every window).
Uses only the saved test generations of the two main runs (no model needed).

  1  error over time      MPJAE (12 hard joints, as in the test metric) and root-speed error per 0.5 s bin after the
                          prefix: how fast each method moves away from the GT continuation
  2  global consistency   per 45-frame segment (= one AR window): mean walking speed; per sequence the coefficient of
                          variation over segments and the speed trend (slope), against the same numbers in GT
  3  window seams         joint acceleration at the AR window boundaries (frames 60, 105, 150, 195) relative to other
                          frames; one-shot and GT at the same frames are the control
  4  step rhythm          stride-time CV (same-foot heel-strike intervals) and the share of abnormal strides (< 0.5x or
                          > 1.5x the sequence median: missed or doubled steps), overall and within +-10 frames of a seam
Analyses 2 and 4 use mobile GT sequences (displacement >= min_z_travel) with at least 3 segments after the prefix.
The figure shows analysis 1 only, with two MPJAE references that know nothing about the continuation: the last observed
pose held still, and the GT of another test sequence of the same class (chance). Analyses 2-4 go to the CSVs.

Output: thesis/results/ar_vs_oneshot/{summary.csv, error_over_time.csv, error_baselines.csv, per_sequence.csv,
        ar_vs_oneshot.png}
Usage: python -m thesis.experiments.analysis.ar_vs_oneshot [--oneshot_dir DIR --ar_dir DIR] [--smoke]
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from thesis.experiments.common import (
    DEFAULT_CONFIG,
    load_protocol_config,
    load_saved_test_generations,
    repo_path,
    results_dir,
)

FPS = 30
BIN = 15  # frames per error-over-time bin (0.5 s)
SEG = 45  # frames per consistency segment = new frames per AR window
SEAM_HALF = 10  # frames around a seam counted as "near the seam" for step rhythm
COLORS = {"GT": "#898781", "one-shot": "#2a78d6", "AR": "#eb6834"}
BASELINE_LABELS = {"chance": "chance (other GT sequence, same class)", "frozen pose": "last observed pose held"}
GRID, SURFACE = "#e1e0d9", "#fcfcfb"


def load_h36m(run_dir):
    """Loads the ground-truth and generated H36M joints of a run, in the order of the sorted keys."""
    gt = np.load(Path(run_dir) / "h36m" / "ground_truth_3d_world.npz")
    gen = np.load(Path(run_dir) / "h36m" / "generated_3d_world.npz")
    keys = sorted(k for k in gen.files)
    return [gt[k] for k in keys], [gen[k] for k in keys]


def planar_speed(trans):
    """Planar root speed in m/s of root positions of shape (T, 3)."""
    return np.linalg.norm(np.diff(trans[:, [0, 2]], axis=0), axis=1) * FPS


def seams(T, prefix, window):
    """Frames where one autoregressive window hands over to the next (every `window - prefix` frames)."""
    step = window - prefix
    return [f for f in range(prefix + step, T, step)]


def stride_stats(evaluator, joints, seam_frames):
    """Stride-time CV and abnormal-stride counts (overall / near seams) from same-foot heel-strike intervals."""
    strikes = evaluator.detect_heel_stikes(joints)
    cvs, abnormal, n, abnormal_seam, n_seam = [], 0, 0, 0, 0
    for foot in {j for _, j in strikes}:
        frames = np.array(sorted(f for f, j in strikes if j == foot))
        if len(frames) < 3:
            continue
        iv = np.diff(frames)
        cvs.append(iv.std() / iv.mean())
        med = np.median(iv)
        bad = (iv < 0.5 * med) | (iv > 1.5 * med)
        mid = (frames[:-1] + frames[1:]) / 2
        near = np.array([any(abs(m - s) <= SEAM_HALF for s in seam_frames) for m in mid])
        abnormal += int(bad.sum())
        n += len(iv)
        abnormal_seam += int((bad & near).sum())
        n_seam += int(near.sum())
    return (float(np.mean(cvs)) if cvs else np.nan), abnormal, n, abnormal_seam, n_seam


def analyse(name, run_dir, prefix, window, min_travel, evaluator, smpl_eval):
    """Runs the four analyses of the module docstring on the saved test generations of one run.

    Returns:
        Tuple of two dataframes: the error per time bin, and one row per sequence.
    """
    seqs = load_saved_test_generations(run_dir)
    gt_j, gen_j = load_h36m(run_dir)
    bins, per_seq = [], []
    for i, (s, gj, nj) in enumerate(zip(seqs, gt_j, gen_j)):
        T = len(s["gt_trans"])
        gt_v, gen_v = planar_speed(s["gt_trans"]), planar_speed(s["gen_trans"])
        # 1. error over time
        for b0 in range(prefix, T - BIN + 1, BIN):
            sl = slice(b0, b0 + BIN)
            mpjae = smpl_eval.compute_mpjae(torch.as_tensor(s["gt_pose"][sl]), torch.as_tensor(s["gen_pose"][sl]))
            bins.append(
                {
                    "method": name,
                    "seq": i,
                    "t_s": (b0 - prefix + BIN / 2) / FPS,
                    "mpjae_deg": np.degrees(mpjae),
                    "speed_err": float(np.abs(gen_v[b0 : b0 + BIN - 1].mean() - gt_v[b0 : b0 + BIN - 1].mean())),
                }
            )
        seam_frames = seams(T, prefix, window)
        # 3. window seams: mean joint acceleration magnitude at seams relative to all other frames
        row = {"method": name, "seq": i}
        for src, joints in (("gt", gj), ("gen", nj)):
            acc = np.linalg.norm(joints[2:] - 2 * joints[1:-1] + joints[:-2], axis=-1).mean(axis=1) * FPS**2
            idx = np.arange(1, T - 1)
            at_seam = np.isin(idx, [f + d for f in seam_frames for d in (-1, 0, 1)])
            after_prefix = idx >= prefix
            row[f"{src}_seam_acc_ratio"] = (
                acc[at_seam & after_prefix].mean() / acc[~at_seam & after_prefix].mean() if at_seam.any() else np.nan
            )
        # 2. global consistency + 4. step rhythm (mobile sequences with >= 3 segments)
        gt_disp = np.linalg.norm(s["gt_trans"][-1, [0, 2]] - s["gt_trans"][0, [0, 2]])
        n_seg = (T - prefix) // SEG
        row["mobile_3seg"] = bool(gt_disp >= min_travel and n_seg >= 3)
        if row["mobile_3seg"]:
            for src, v, joints in (("gt", gt_v, gj), ("gen", gen_v, nj)):
                seg_speed = np.array([v[prefix + k * SEG : prefix + (k + 1) * SEG - 1].mean() for k in range(n_seg)])
                row[f"{src}_speed_cv"] = seg_speed.std() / max(seg_speed.mean(), 1e-6)
                row[f"{src}_speed_slope"] = np.polyfit(np.arange(n_seg), seg_speed, 1)[0]
                cv, ab, n, ab_s, n_s = stride_stats(evaluator, joints[prefix:], [f - prefix for f in seam_frames])
                row.update(
                    {
                        f"{src}_stride_cv": cv,
                        f"{src}_abnormal": ab,
                        f"{src}_strides": n,
                        f"{src}_abnormal_seam": ab_s,
                        f"{src}_strides_seam": n_s,
                    }
                )
        per_seq.append(row)
    return pd.DataFrame(bins), pd.DataFrame(per_seq)


def summarize(bins, per_seq):
    """One summary row per method: the error over time and the global-consistency and step-rhythm measures."""
    rows = []
    for method, p in per_seq.groupby("method"):
        b, m = bins[bins.method == method], p[p.mobile_3seg]
        rows.append(
            {
                "method": method,
                "mpjae_first_bin_deg": b[b.t_s == b.t_s.min()].mpjae_deg.mean(),
                "mpjae_last_bins_deg": b[b.t_s >= b.t_s.max() - 1].mpjae_deg.mean(),
                "speed_err_mean": b.speed_err.mean(),
                "n_mobile_3seg": len(m),
                "speed_cv_gen_median": m.gen_speed_cv.median(),
                "speed_cv_gt_median": m.gt_speed_cv.median(),
                "abs_speed_slope_gen_median": m.gen_speed_slope.abs().median(),
                "abs_speed_slope_gt_median": m.gt_speed_slope.abs().median(),
                "seam_acc_ratio_gen": p.gen_seam_acc_ratio.mean(),
                "seam_acc_ratio_gt": p.gt_seam_acc_ratio.mean(),
                "stride_cv_gen_median": m.gen_stride_cv.median(),
                "stride_cv_gt_median": m.gt_stride_cv.median(),
                "abnormal_strides_gen": m.gen_abnormal.sum() / max(m.gen_strides.sum(), 1),
                "abnormal_strides_gt": m.gt_abnormal.sum() / max(m.gt_strides.sum(), 1),
                "abnormal_strides_seam_gen": m.gen_abnormal_seam.sum() / max(m.gen_strides_seam.sum(), 1),
                "abnormal_strides_seam_gt": m.gt_abnormal_seam.sum() / max(m.gt_strides_seam.sum(), 1),
            }
        )
    return pd.DataFrame(rows)


def baseline_bins(seqs, prefix, smpl_eval, seed=0):
    """MPJAE per time bin for two references that know nothing about the continuation.

    They are the last prefix pose held still (frozen) and the ground truth of another test sequence of the same
    class that is at least as long (chance).
    """
    rng = np.random.default_rng(seed)
    sev, lens = np.array([s["sev"] for s in seqs]), np.array([len(s["gt_pose"]) for s in seqs])
    rows = []
    for i, s in enumerate(seqs):
        cand = np.flatnonzero((sev == sev[i]) & (lens >= lens[i]) & (np.arange(len(seqs)) != i))
        other = seqs[rng.choice(cand)]["gt_pose"] if len(cand) else None
        for b0 in range(prefix, lens[i] - BIN + 1, BIN):
            sl, t = slice(b0, b0 + BIN), (b0 - prefix + BIN / 2) / FPS
            gt = torch.as_tensor(s["gt_pose"][sl])
            frozen = torch.as_tensor(np.repeat(s["gt_pose"][prefix - 1 : prefix], BIN, axis=0))
            rows.append(
                {
                    "method": "frozen pose",
                    "seq": i,
                    "t_s": t,
                    "mpjae_deg": np.degrees(smpl_eval.compute_mpjae(gt, frozen)),
                }
            )
            if other is not None:
                rows.append(
                    {
                        "method": "chance",
                        "seq": i,
                        "t_s": t,
                        "mpjae_deg": np.degrees(smpl_eval.compute_mpjae(gt, torch.as_tensor(other[sl]))),
                    }
                )
    return pd.DataFrame(rows)


def plot(bins, base, out_path):
    """Pose and speed error over time (no figure title: the caption carries it)."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    methods = [m for m in COLORS if m in set(bins.method)]
    for ax, col, ylab in (
        (axes[0], "mpjae_deg", "MPJAE (deg)"),
        (axes[1], "speed_err", "|speed gen $-$ speed GT| (m/s)"),
    ):
        for m in methods:
            g = bins[bins.method == m].groupby("t_s")[col].mean()
            ax.plot(g.index, g.values, "o-", ms=3, lw=2, color=COLORS[m], label=m)
        ax.set_xlabel("time after the observed frames (s)")
        ax.set_ylabel(ylab)
    for m, ls in (("chance", "--"), ("frozen pose", ":")):
        g = base[base.method == m].groupby("t_s").mpjae_deg.mean()
        axes[0].plot(g.index, g.values, ls, lw=1.5, color=COLORS["GT"], label=BASELINE_LABELS[m])
    for ax, letter in zip(axes, "ab"):
        ax.legend(fontsize=8, frameon=False)
        ax.text(-0.13, 1.02, f"({letter})", transform=ax.transAxes, fontsize=10, fontweight="bold")
        ax.grid(color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def main():
    """Analyses the saved generations of the one-shot and the AR run and writes the tables and the figure."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--oneshot_dir", default=None, help="Run folder (default: Main-cond_oneshot)")
    parser.add_argument("--ar_dir", default=None, help="Run folder (default: Main-cond_ar)")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    from thesis.experiments.main_runs.run_main import build_main_cfg
    from thesis.src.evaluate_h36m import H36MEvaluator
    from thesis.src.evaluate_smpl import SMPLEvaluator
    from thesis.src.utils.pipeline_utils import load_config

    base = load_config(args.config)
    cfg = load_protocol_config(args.config)
    dirs = {
        "one-shot": repo_path(args.oneshot_dir)
        if args.oneshot_dir
        else Path(build_main_cfg(base, "cond_oneshot", smoke=args.smoke)["paths"]["output_dir"]),
        "AR": repo_path(args.ar_dir)
        if args.ar_dir
        else Path(build_main_cfg(base, "cond_ar", smoke=args.smoke)["paths"]["output_dir"]),
    }
    w = cfg["windowing"]
    evaluator, smpl_eval = H36MEvaluator(fps=FPS), SMPLEvaluator(fps=FPS)
    all_bins, all_seq = [], []
    for name, d in dirs.items():
        print(f"[AR vs one-shot] {name}: {d}")
        b, p = analyse(name, d, w["prefix_length"], w["total_window_size"], w["min_z_travel"], evaluator, smpl_eval)
        all_bins.append(b)
        all_seq.append(p)
    bins, per_seq = pd.concat(all_bins), pd.concat(all_seq)
    summary = summarize(bins, per_seq)

    base = baseline_bins(load_saved_test_generations(dirs["one-shot"]), w["prefix_length"], smpl_eval)
    out_dir = results_dir("ar_vs_oneshot" + ("_smoke" if args.smoke else ""))
    summary.to_csv(out_dir / "summary.csv", index=False)
    bins.to_csv(out_dir / "error_over_time.csv", index=False)
    base.to_csv(out_dir / "error_baselines.csv", index=False)
    per_seq.to_csv(out_dir / "per_sequence.csv", index=False)
    print(summary.round(3).T.to_string())
    plot(bins, base, out_dir / "ar_vs_oneshot.png")
    print(f"Saved: {out_dir}")


if __name__ == "__main__":
    main()
