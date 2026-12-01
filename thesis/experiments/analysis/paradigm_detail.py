"""
Exp 1 detail: how and why AR rollout and one-shot generation differ. Saved test generations, the cached features of
main_runs_stats and the training data only (no model or GPU).

  1  feature boxplots   GT / one-shot / AR per class (mobile sequences) for the features where the two differ most
  2  trajectories       forward speed, hip and knee flexion of one steady-walking test sequence, with the AR seams
  3  speed over time    per 1 s bin after the observed frames (mobile, classes 0-2): Spearman rho between generated
                        and GT speed (does the sequence keep its own speed?), the spread of speed across sequences
                        (does the model average?) and the joint speed relative to the pelvis as a ratio gen / GT
  4  stratum agreement  Section 6.1 rule on the evaluated window of GT and of the generated sequence
  5  gait initiation    mean planar speed over time for GT windows in gait initiation (plateau after the start)
  6  end of recording   speed in the last 10 frames relative to the middle second (one-shot sees where the canvas
                        ends through the padding mask, AR does not)
  7  training data      number of distinct training windows per mode, and how often a still prefix (< 0.131 m/s)
                        is followed by walking (smoothed speed > 0.45 m/s) within the horizon of each mode

Output: thesis/results/paradigm_detail/{paradigm_features.png, paradigm_trajectories.png, speed_over_time.csv,
        strata_agreement.csv, initiation_speed.csv, end_slowing.csv,
        training_windows.csv}
Usage: python -m thesis.experiments.analysis.paradigm_detail [--seq INDEX]
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import spearmanr

from thesis.experiments.analysis.dataset_overview import DISPLAY, build_table
from thesis.experiments.common import (DEFAULT_CONFIG, load_protocol_config, load_saved_test_generations, repo_path,
                                       results_dir)
from thesis.experiments.main_runs.main_runs_stats import RUNS
from thesis.src import walking_strata
from thesis.src.dataloader import load_cached_raw_data
from thesis.src.utils.selection_metrics import FEATURES
from thesis.src.utils.visualization_utils import extract_joint_euler_1d

FPS, PREFIX, WINDOW, BIN = 30, 15, 60, 30
DIRS = {"one-shot": "Main-cond_oneshot", "AR": "Main-cond_ar"}
COLORS = {"GT": "#898781", "one-shot": "#2a78d6", "AR": "#eb6834"}
BOX_FEATURES = {  # feature: y-axis label
    "mean_step_length": "step length (m)",
    "mean_global_walking_speed": "global walking speed (m/s)",
    "ankle_bradykinesia": "ankle bradykinesia (amplitude AUC)",
    "wrist_smoothness_auc": "wrist jitter energy (%)",
}
STILL_SPEED, WALK_SPEED = 0.131, 0.45
GRID, SURFACE = "#e1e0d9", "#fcfcfb"


def smoothed_speed(trans):
    v = np.linalg.norm(np.diff(trans[:, [0, 2]], axis=0), axis=1) * FPS
    return np.convolve(v, np.ones(15) / 15, mode="same")


def local_joint_speed(pose_joints):
    rel = pose_joints - pose_joints[:, :1]
    return np.linalg.norm(np.diff(rel, axis=0), axis=-1).mean(axis=1) * FPS


def window_stratum(trans, skip_termination=True, return_stats=False):
    """Stratum of the evaluated window (first 200 frames) by the rule of Section 6.1 (thesis.src.walking_strata).
    skip_termination is kept for old callers; gait termination is no longer a stratum."""
    out = walking_strata.classify(np.asarray(trans, dtype=np.float64)[:walking_strata.EVAL_LEN])
    return out if return_stats else out[0]


def load(cfg):
    seqs = {m: load_saved_test_generations(repo_path(f"thesis/data/processed/{d}")) for m, d in DIRS.items()}
    joints = {}
    for m, d in DIRS.items():
        z = np.load(repo_path(f"thesis/data/processed/{d}/h36m/generated_3d_world.npz"))
        joints[m] = [z[k] for k in sorted(z.files)]
    z = np.load(repo_path(f"thesis/data/processed/{DIRS['one-shot']}/h36m/ground_truth_3d_world.npz"))
    joints["GT"] = [z[k] for k in sorted(z.files)]
    feats = np.load(repo_path("thesis/results/main_runs_stats/features.npz"))
    names = list(RUNS)
    f = {"GT": (feats["gt_feat"], feats["gt_disp"]),
         "one-shot": (feats[f"feat_{names.index('Conditional one-shot')}"],
                      feats[f"disp_{names.index('Conditional one-shot')}"]),
         "AR": (feats[f"feat_{names.index('Conditional AR')}"], feats[f"disp_{names.index('Conditional AR')}"])}
    ref = seqs["one-shot"]
    meta = pd.DataFrame({"sev": [s["sev"] for s in ref], "frames": [len(s["gt_trans"]) for s in ref],
                         "disp": feats["gt_disp"]})
    meta["mobile"] = (meta.disp >= cfg['windowing']['min_z_travel']) & (meta.sev < 3)
    meta["stratum"] = [DISPLAY[window_stratum(s["gt_trans"])] for s in ref]
    return seqs, joints, f, meta


def plot_features(sources, colors, features, min_travel, out_path):
    """Boxplots per class (mobile sequences, classes 0-2) of `features` {name: y label}. sources: {name: (features
    (N, F), displacement (N,), label (N,))}; the label groups the sequences (GT label, or the generated label)."""
    rows = []
    for src, (x, disp, label) in sources.items():
        for i in np.flatnonzero((label < 3) & (disp >= min_travel)):
            for feat in features:
                rows.append({"feature": feat, "source": src, "class": f"Class {label[i]}",
                             "value": x[i, FEATURES.index(feat)]})
    df = pd.DataFrame(rows)
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, (feat, ylab), letter in zip(axes.flat, features.items(), "abcd"):
        sns.boxplot(data=df[df.feature == feat], x="class", y="value", hue="source", order=["Class 0", "Class 1", "Class 2"],
                    hue_order=list(colors), palette=colors, showfliers=False, width=0.7, ax=ax)
        ax.set_xlabel("")
        ax.set_ylabel(ylab)
        ax.text(-0.14, 1.02, f"({letter})", transform=ax.transAxes, fontsize=11, fontweight="bold")
        ax.get_legend().remove()
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(colors), frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out_path, dpi=200, facecolor="white")
    plt.close(fig)
    sns.reset_orig()


def pick_sequence(seqs, joints, meta):
    """A typical long steady-walking sequence of class 0/1: the one whose late joint-speed ratios (after 3 s) of both
    models lie closest to the median over all such candidates. Deterministic, so the example is not hand-picked."""
    cand = meta[(meta.stratum == "steady walking") & (meta.sev < 2) & (meta.frames >= 180)].index
    late = slice(PREFIX + 90, None)
    ratios = np.array([[local_joint_speed(joints[m][i])[late].mean() / local_joint_speed(joints["GT"][i])[late].mean()
                        for m in DIRS] for i in cand])
    return int(cand[np.argmin(np.abs(ratios - np.median(ratios, axis=0)).sum(axis=1))])


def plot_kinematics(seqs, i, out_path):
    s_os, s_ar = seqs["one-shot"][i], seqs["AR"][i]
    pose = {"GT": s_os["gt_pose"], "one-shot": s_os["gen_pose"], "AR": s_ar["gen_pose"]}
    trans = {"GT": s_os["gt_trans"], "one-shot": s_os["gen_trans"], "AR": s_ar["gen_trans"]}
    T = len(trans["GT"])
    t = np.arange(T) / FPS
    panels = [("forward speed (m/s)", lambda m: np.r_[smoothed_speed(trans[m]), np.nan]),
              ("right hip flexion (deg)", lambda m: extract_joint_euler_1d(pose[m], 2, 0)),
              ("right knee flexion (deg)", lambda m: extract_joint_euler_1d(pose[m], 5, 0))]
    fig, axes = plt.subplots(len(panels), 1, figsize=(10, 7), sharex=True)
    for ax, (ylab, fn), letter in zip(axes, panels, "abc"):
        for m in COLORS:
            ax.plot(t, fn(m), color=COLORS[m], lw=1.8 if m == "GT" else 1.5, ls="-" if m == "GT" else "--", label=m)
        ax.axvspan(0, PREFIX / FPS, color=GRID, alpha=0.8, lw=0)
        for seam in range(WINDOW, T, WINDOW - PREFIX):
            ax.axvline(seam / FPS, color=COLORS["AR"], lw=0.8, ls=":", alpha=0.8)
        ax.set_ylabel(ylab)
        ax.text(-0.09, 1.0, f"({letter})", transform=ax.transAxes, fontsize=10, fontweight="bold")
        ax.grid(color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[-1].set_xlabel("time (s)")
    axes[0].legend(ncol=3, fontsize=8, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def speed_over_time(seqs, joints, meta):
    rows = []
    for i in np.flatnonzero(meta.mobile.values):
        gt_v = smoothed_speed(seqs["one-shot"][i]["gt_trans"])
        gt_l = local_joint_speed(joints["GT"][i])
        for m in DIRS:
            v, loc = smoothed_speed(seqs[m][i]["gen_trans"]), local_joint_speed(joints[m][i])
            for b0 in range(PREFIX, meta.frames[i] - BIN + 1, BIN):
                sl = slice(b0, b0 + BIN - 1)
                rows.append({"method": m, "seq": i, "t_s": (b0 - PREFIX) / FPS + 0.5, "gt_speed": gt_v[sl].mean(),
                             "gen_speed": v[sl].mean(), "joint_speed_ratio": loc[sl].mean() / gt_l[sl].mean()})
    df = pd.DataFrame(rows)
    out = []
    for (m, t), g in df.groupby(["method", "t_s"]):
        out.append({"method": m, "t_s": t, "n": len(g), "rho_gen_gt": spearmanr(g.gen_speed, g.gt_speed)[0],
                    "abs_err": (g.gen_speed - g.gt_speed).abs().mean(), "sd_gen": g.gen_speed.std(),
                    "sd_gt": g.gt_speed.std(), "joint_speed_ratio_median": g.joint_speed_ratio.median()})
    return pd.DataFrame(out)


def strata_agreement(seqs, meta):
    gen = {m: [DISPLAY[window_stratum(s["gen_trans"])] for s in seqs[m]] for m in DIRS}
    rows = []
    for st, g in meta.groupby("stratum"):
        rows.append({"stratum": st, "n": len(g), **{m: int(sum(gen[m][i] == st for i in g.index)) for m in DIRS}})
    return pd.DataFrame(rows).sort_values("n", ascending=False)


def initiation_speed(seqs, meta):
    idx = meta[(meta.stratum == "gait initiation") & (meta.frames > 120)].index
    frames = [15, 30, 45, 60, 75, 90, 105]
    rows = []
    for src, m, key in (("GT", "one-shot", "gt_trans"), ("one-shot", "one-shot", "gen_trans"), ("AR", "AR", "gen_trans")):
        v = np.array([smoothed_speed(seqs[m][i][key])[:120] for i in idx])
        rows.append({"source": src, "n": len(idx), **{f"frame_{f}": v[:, f].mean() for f in frames}})
    return pd.DataFrame(rows)


def end_slowing(seqs, meta):
    """Speed in the last 10 frames relative to the middle second, mobile sequences of at least 120 frames. One-shot sees
    the padding mask and therefore where the recording ends; AR does not."""
    def ratio(trans):
        v = np.convolve(np.linalg.norm(np.diff(trans[:, [0, 2]], axis=0), axis=1) * FPS, np.ones(9) / 9, mode="valid")
        return v[-10:].mean() / v[len(v) // 2 - 15:len(v) // 2 + 15].mean()
    idx = meta[meta.mobile & (meta.frames >= 120)].index
    rows = []
    for src, m, key in (("GT", "one-shot", "gt_trans"), ("one-shot", "one-shot", "gen_trans"), ("AR", "AR", "gen_trans")):
        r = np.array([ratio(seqs[m][i][key]) for i in idx])
        rows.append({"source": src, "n": len(idx), "end_mid_ratio_median": np.median(r), "share_below_0.8": (r < 0.8).mean()})
    return pd.DataFrame(rows)


def training_windows(cfg):
    """Distinct training windows per mode (no oversampling) and the share of still-prefix windows that walk."""
    df, _ = build_table(cfg)
    raw = load_cached_raw_data(repo_path(cfg['data']['smpl_path']))
    w = cfg['windowing']
    windows = {"AR": [], "one-shot": []}
    for _, r in df[df.split == "Train"].iterrows():
        t = raw[f"{r.key}_trans"]
        L = len(t)
        windows["AR"] += [(r["class"], t[s:s + w['total_window_size']])
                          for s in range(0, L - w['total_window_size'] + 1, w['step_size'])]
        n = w['max_sequence_len']
        starts = [0] if L <= n else sorted(set(range(0, L - n + 1, w['full_seq_step_size'])) | {L - n})
        windows["one-shot"] += [(r["class"], t[s:s + n]) for s in starts]
    rows = []
    for m, ws in windows.items():
        still = [(c, x) for c, x in ws
                 if np.linalg.norm(x[PREFIX - 1, [0, 2]] - x[0, [0, 2]]) / ((PREFIX - 1) / FPS) < STILL_SPEED]
        for c in range(4):
            walks = [smoothed_speed(x)[PREFIX:].max() > WALK_SPEED for cc, x in still if cc == c]
            rows.append({"mode": m, "windows": len(ws), "class": c, "still_prefix_windows": len(walks),
                         "share_walks": float(np.mean(walks)) if walks else np.nan})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--seq", type=int, default=None, help="Test sequence for the joint-angle trajectories")
    args = parser.parse_args()
    cfg = load_protocol_config(args.config)
    out = results_dir("paradigm_detail")

    seqs, joints, f, meta = load(cfg)
    gt_label = meta.sev.to_numpy()
    plot_features({k: (x, d, gt_label) for k, (x, d) in f.items()}, COLORS, BOX_FEATURES,
                  cfg['windowing']['min_z_travel'], out / "paradigm_features.png")
    i = args.seq if args.seq is not None else pick_sequence(seqs, joints, meta)
    plot_kinematics(seqs, i, out / "paradigm_trajectories.png")
    print(f"Trajectories: test sequence {i} (class {meta.sev[i]}, {meta.stratum[i]}, {meta.frames[i]} frames)")

    for name, table in (("speed_over_time", speed_over_time(seqs, joints, meta)),
                        ("strata_agreement", strata_agreement(seqs, meta)),
                        ("initiation_speed", initiation_speed(seqs, meta)),
                        ("end_slowing", end_slowing(seqs, meta)),
                        ("training_windows", training_windows(cfg))):
        table.to_csv(out / f"{name}.csv", index=False)
        print(f"\n{name}\n{table.round(3).to_string(index=False)}")
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
