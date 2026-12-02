"""
Comprehensive 15-Frame Prefix Feature Discovery & Conditioning Audit.

Evaluates 16 candidate prefix descriptors (Linear vs. Log-Transformed variances,
terminal velocity surges, isolated lower-limb vs. upper-body activity, and pelvic tilt)
across the 6 walking strata (200f or 60f) to identify features that:
1. Maximally separate 'Strictly_Stationary', 'Gait_Initiation', and 'Sustained_Shuffling'
2. Separate 'Gait_Termination' and 'Mixed_Oscillation' from 'Steady_Mobile'
3. Remain minimally entangled with clinical Severity Class (so they don't overpower c_s).
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import mannwhitneyu, spearmanr, kruskal
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from thesis.src.data_splits import normalize_clip_key
from thesis.src.dataloader import FullSequenceSMPLDataset
from thesis.src.utils.pipeline_utils import load_config

CONFIG_PATH = "thesis/configs/spatiotemporal_3d.yaml"
OUT_PLOT = Path("thesis/visualizations/01_analyses/prefix_15f_conditioning_discovery.png")

FPS = 30
PREFIX_LEN = 15
EPS = 1e-4

# SMPL Anatomical Joint Groups
PELVIS_IDX = 0
SPINE_IDXS = [0, 3, 6, 9]
LEG_IDXS = [1, 2, 4, 5, 7, 8]       # L/R Hip (1,2), Knee (4,5), Ankle (7,8)
L_LEG_IDXS = [1, 4, 7]
R_LEG_IDXS = [2, 5, 8]
ANKLE_IDXS = [7, 8]
UPPER_IDXS = list(range(12, 24))    # Neck, Head, Collars, Shoulders, Elbows, Wrists, Hands

TARGET_STRATA = [
    "Strictly_Stationary",
    "Sustained_Shuffling",
    "Gait_Initiation",
    "Gait_Termination",
    "Mixed_Oscillation",
    "Steady_Mobile",
]


def extract_candidate_prefix_features(
    raw_pose: np.ndarray,
    raw_trans: np.ndarray,
    norm_pose: np.ndarray,
    norm_vel: np.ndarray,
    prefix_len: int = 15,
    fps: int = 30,
) -> dict:
    """Extracts both physical and normalized tensor-friendly prefix features (first 15 frames)."""
    p_raw = raw_pose[:prefix_len]       # (15, 24, 3)
    t_raw = raw_trans[:prefix_len]      # (15, 3)
    p_norm = norm_pose[:prefix_len]     # (15, 24, 3)
    v_norm = norm_vel[:prefix_len]      # (15, 3)

    # 1. Physical Planar Speed & Surge (m/s)
    dx = np.diff(t_raw[:, 0])
    dz = np.diff(t_raw[:, 2])
    v_planar = np.sqrt(dx**2 + dz**2) * fps
    root_speed_mean = float(np.mean(v_planar))
    root_speed_tail = float(np.mean(v_planar[-5:]))
    root_speed_head = float(np.mean(v_planar[:5]))
    root_accel_surge = root_speed_tail - root_speed_head
    root_speed_std = float(np.std(v_planar))

    # 2. Normalized Root Velocity Features (exact tensors seen by backbone)
    norm_vel_mag = np.linalg.norm(v_norm, axis=-1)  # (15,)
    norm_vel_mean = float(np.mean(norm_vel_mag))
    norm_vel_std = float(np.mean(np.std(v_norm, axis=0)))
    log_norm_vel_std = float(np.log(norm_vel_std + EPS))
    norm_vel_surge = float(np.mean(norm_vel_mag[-5:]) - np.mean(norm_vel_mag[:5]))

    # 3. Lower-Limb Locomotor Variance & Angular Velocity (Joints: 1,2,4,5,7,8)
    leg_pose_std_raw = float(np.mean(np.std(p_raw[:, LEG_IDXS, :], axis=0)))
    log_leg_pose_std_raw = float(np.log(leg_pose_std_raw + EPS))

    leg_pose_std_norm = float(np.mean(np.std(p_norm[:, LEG_IDXS, :], axis=0)))
    log_leg_pose_std_norm = float(np.log(leg_pose_std_norm + EPS))

    leg_diff_raw = np.linalg.norm(np.diff(p_raw[:, LEG_IDXS, :], axis=0), axis=-1) * fps  # (14, 6) rad/s
    leg_ang_vel_mean = float(np.mean(leg_diff_raw))
    log_leg_ang_vel = float(np.log(leg_ang_vel_mean + EPS))
    leg_ang_vel_tail = float(np.mean(leg_diff_raw[-5:]))
    leg_ang_accel = float(np.mean(leg_diff_raw[-5:]) - np.mean(leg_diff_raw[:5]))

    # Ankle-specific speed (Joints 7, 8)
    ankle_diff_raw = np.linalg.norm(np.diff(p_raw[:, ANKLE_IDXS, :], axis=0), axis=-1) * fps
    ankle_ang_vel_mean = float(np.mean(ankle_diff_raw))
    log_ankle_ang_vel = float(np.log(ankle_ang_vel_mean + EPS))

    # 4. Upper-Body vs. Lower-Body Ratio (Separates PD resting arm tremor from stepping)
    upper_diff_raw = np.linalg.norm(np.diff(p_raw[:, UPPER_IDXS, :], axis=0), axis=-1) * fps
    upper_ang_vel_mean = float(np.mean(upper_diff_raw))
    leg_to_upper_ratio = float(leg_ang_vel_mean / (upper_ang_vel_mean + 0.05))

    # 5. Bilateral Leg Step Asymmetry (|L - R| / (L + R))
    l_leg_v = float(np.mean(np.linalg.norm(np.diff(p_raw[:, L_LEG_IDXS, :], axis=0), axis=-1)))
    r_leg_v = float(np.mean(np.linalg.norm(np.diff(p_raw[:, R_LEG_IDXS, :], axis=0), axis=-1)))
    lr_asymmetry = float(abs(l_leg_v - r_leg_v) / (l_leg_v + r_leg_v + EPS))

    # 6. Postural Leaning & Pelvis Stability
    pelvis_rot_std = float(np.mean(np.std(p_raw[:, PELVIS_IDX, :], axis=0)))
    log_pelvis_rot_std = float(np.log(pelvis_rot_std + EPS))
    spine_sagittal_lean = float(np.mean(p_raw[:, [0, 3, 6], 0]))  # Pitch axis lean

    return {
        "root_speed_mean": root_speed_mean,
        "root_speed_tail": root_speed_tail,
        "root_accel_surge": root_accel_surge,
        "root_speed_std": root_speed_std,
        "norm_vel_mean": norm_vel_mean,
        "norm_vel_std": norm_vel_std,
        "log_norm_vel_std": log_norm_vel_std,
        "norm_vel_surge": norm_vel_surge,
        "leg_pose_std_raw": leg_pose_std_raw,
        "log_leg_pose_std_raw": log_leg_pose_std_raw,
        "leg_pose_std_norm": leg_pose_std_norm,
        "log_leg_pose_std_norm": log_leg_pose_std_norm,
        "leg_ang_vel_mean": leg_ang_vel_mean,
        "log_leg_ang_vel": log_leg_ang_vel,
        "leg_ang_vel_tail": leg_ang_vel_tail,
        "leg_ang_accel": leg_ang_accel,
        "ankle_ang_vel_mean": ankle_ang_vel_mean,
        "log_ankle_ang_vel": log_ankle_ang_vel,
        "leg_to_upper_ratio": leg_to_upper_ratio,
        "lr_asymmetry": lr_asymmetry,
        "log_pelvis_rot_std": log_pelvis_rot_std,
        "spine_sagittal_lean": spine_sagittal_lean,
    }


def compute_binary_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    u_stat, _ = mannwhitneyu(pos, neg, alternative="greater")
    auc = float(u_stat / (len(pos) * len(neg)))
    return max(auc, 1.0 - auc)


def evaluate_feature_bank(df: pd.DataFrame, feat_cols: list[str]) -> pd.DataFrame:
    """Evaluates each prefix feature across 4 criteria:
    1. Strictly_Stationary vs. Gait_Initiation AUC & Cohen's d
    2. Slow-Prefix (< 0.30 m/s) Stationary vs. Initiation AUC
    3. 6-Strata Kruskal-Wallis H-statistic (Global Strata Separability)
    4. Clinical Severity Correlation |rho| within Steady_Mobile (Lower = less overpowering of c_s)
    """
    sub_si = df[df["stratum"].isin(["Strictly_Stationary", "Gait_Initiation"])].copy()
    y_si = (sub_si["stratum"] == "Gait_Initiation").astype(int).to_numpy()

    # Slow prefix subset: sequences starting near standstill (< 0.30 m/s)
    sub_slow = sub_si[sub_si["root_speed_mean"] < 0.30].copy()
    y_slow = (sub_slow["stratum"] == "Gait_Initiation").astype(int).to_numpy()

    # Steady_Mobile subset for checking severity entanglement
    sub_steady = df[df["stratum"] == "Steady_Mobile"]

    rows = []
    for f in feat_cols:
        v_stat = sub_si[sub_si["stratum"] == "Strictly_Stationary"][f].to_numpy()
        v_init = sub_si[sub_si["stratum"] == "Gait_Initiation"][f].to_numpy()

        # Cohen's d
        pooled_std = np.sqrt((np.var(v_init) + np.var(v_stat)) / 2.0 + 1e-12)
        cohens_d = abs(np.mean(v_init) - np.mean(v_stat)) / pooled_std

        # AUCs
        auc_all_si = compute_binary_auc(y_si, sub_si[f].to_numpy())
        auc_slow_si = compute_binary_auc(y_slow, sub_slow[f].to_numpy()) if len(sub_slow) > 5 else 0.5

        # 6-Strata Kruskal H
        groups = [grp[f].to_numpy() for _, grp in df.groupby("stratum") if len(grp) > 0]
        h_stat, _ = kruskal(*groups)

        # Severity correlation inside Steady_Mobile
        rho_sev, _ = spearmanr(sub_steady[f].to_numpy(), sub_steady["severity"].to_numpy())
        abs_rho_sev = abs(float(rho_sev)) if not np.isnan(rho_sev) else 0.0

        rows.append({
            "Feature": f,
            "Stat Mean": np.mean(v_stat),
            "Init Mean": np.mean(v_init),
            "Cohen_d": round(cohens_d, 2),
            "AUC (Stat vs Init)": round(auc_all_si, 3),
            "AUC (Slow <0.3m/s)": round(auc_slow_si, 3),
            "6-Strata H-Stat": round(float(h_stat), 1),
            "|rho_severity|": round(abs_rho_sev, 3),
        })

    return pd.DataFrame(rows).sort_values("AUC (Slow <0.3m/s)", ascending=False).reset_index(drop=True)


def plot_discovery_dashboard(df: pd.DataFrame, out_path: Path):
    """Plots Linear vs. Log-Space Separability and 2D Regime Decision Boundaries."""
    sns.set_theme(style="whitegrid")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(16, 11))

    palette = {
        "Strictly_Stationary": "#e15759",
        "Sustained_Shuffling": "#edc948",
        "Gait_Initiation": "#4e79a7",
        "Gait_Termination": "#f28e2b",
        "Mixed_Oscillation": "#b07aa1",
        "Steady_Mobile": "#59a14f",
    }

    # Panel 1: Linear Leg Std (Normalized) - Shows compression near zero
    sns.boxplot(
        data=df, x="stratum", y="leg_pose_std_norm", order=TARGET_STRATA,
        palette=palette, showfliers=False, width=0.5, ax=axes[0, 0]
    )
    axes[0, 0].set_title("1. Linear Prefix Leg Angle Std (Compressed Near Zero)", fontsize=12, fontweight="bold")
    axes[0, 0].set_ylabel("Linear Std (Normalized Space)")
    axes[0, 0].set_xlabel("")
    axes[0, 0].tick_params(axis="x", rotation=22)

    # Panel 2: Log-Transformed Leg Std - Shows clean linear separation of Stationary vs Initiation
    sns.boxplot(
        data=df, x="stratum", y="log_leg_pose_std_norm", order=TARGET_STRATA,
        palette=palette, showfliers=False, width=0.5, ax=axes[0, 1]
    )
    axes[0, 1].set_title("2. Log Prefix Leg Angle Std: log(σ_leg + ε) (Clean Separation!)", fontsize=12, fontweight="bold")
    axes[0, 1].set_ylabel("Log Std (log-units)")
    axes[0, 1].set_xlabel("")
    axes[0, 1].tick_params(axis="x", rotation=22)

    # Panel 3: 2D Separation (Log Leg Angle Std vs. Log Root Velocity Std)
    for s in ["Steady_Mobile", "Mixed_Oscillation", "Sustained_Shuffling", "Gait_Initiation", "Strictly_Stationary"]:
        sub = df[df["stratum"] == s]
        alpha = 0.15 if s == "Steady_Mobile" else 0.85
        size = 20 if s == "Steady_Mobile" else 65
        marker = "s" if s == "Strictly_Stationary" else ("X" if s == "Gait_Initiation" else "o")
        axes[1, 0].scatter(
            sub["log_norm_vel_std"], sub["log_leg_pose_std_norm"],
            label=f"{s} ({len(sub)})", color=palette[s], alpha=alpha, s=size, marker=marker, edgecolors="black" if s in ["Strictly_Stationary", "Gait_Initiation"] else "none"
        )
    axes[1, 0].set_title("3. 2D Log-Variance Space: Root Vel Std vs. Leg Pose Std", fontsize=12, fontweight="bold")
    axes[1, 0].set_xlabel("Log Normalized Root Velocity Std: log(σ_vel + ε)")
    axes[1, 0].set_ylabel("Log Normalized Leg Pose Std: log(σ_leg + ε)")
    axes[1, 0].legend(loc="lower right", fontsize=8.5, framealpha=0.9)

    # Panel 4: Prefix Velocity Surge (Initiation vs Termination vs Steady)
    sns.boxplot(
        data=df, x="stratum", y="root_accel_surge", order=TARGET_STRATA,
        palette=palette, showfliers=False, width=0.5, ax=axes[1, 1]
    )
    axes[1, 1].axhline(0.0, color="black", linestyle="--", alpha=0.6)
    axes[1, 1].set_title("4. Prefix Velocity Surge (v_tail[10:15] - v_head[0:5])", fontsize=12, fontweight="bold")
    axes[1, 1].set_ylabel("Velocity Change Across Prefix (m/s)")
    axes[1, 1].set_xlabel("")
    axes[1, 1].tick_params(axis="x", rotation=22)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"\nSaved conditioning discovery plot to: {out_path.resolve()}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-len", type=int, default=200, help="60 or 200 frame strata labels")
    args = parser.parse_args()

    cfg = load_config(CONFIG_PATH)
    cfg["data"]["normalize"] = True
    cfg["data"]["normalize_pose"] = True
    cfg["data"]["normalize_trans"] = True
    cfg["data"]["root_representation"] = "velocity"
    cfg["windowing"]["max_sequence_len"] = args.max_len

    dataset = FullSequenceSMPLDataset(cfg, mode="all")
    normalizer = dataset.normalizer

    strata_path = Path(f"thesis/data/metadata/walking_strata_labels_{args.max_len}f.json")
    if not strata_path.exists():
        strata_path = Path("thesis/data/metadata/walking_strata_labels.json")
    with open(strata_path, "r") as f:
        strata_map = json.load(f)

    records = []
    for key in dataset.valid_keys:
        base_k = normalize_clip_key(key)
        raw_pose = dataset.pose_data[key][:args.max_len]
        raw_trans = dataset.trans_data[key][:args.max_len]
        raw_vel = dataset.trans_feature_data[key][:args.max_len]

        norm_pose = normalizer.normalize_pose(raw_pose)
        norm_vel = normalizer.normalize_trans(raw_vel)

        feats = extract_candidate_prefix_features(raw_pose, raw_trans, norm_pose, norm_vel, prefix_len=PREFIX_LEN, fps=FPS)
        feats["key"] = base_k
        feats["stratum"] = strata_map.get(base_k, "Steady_Mobile")
        feats["severity"] = dataset.key_to_severity.get(base_k, 0)
        records.append(feats)

    df = pd.DataFrame(records)
    feat_cols = [c for c in df.columns if c not in ("key", "stratum", "severity")]

    rank_df = evaluate_feature_bank(df, feat_cols)

    print("\n" + "=" * 120)
    print(f"PREFIX CONDITIONING FEATURE AUDIT (Horizon: {args.max_len}f | Prefix: {PREFIX_LEN}f | N={len(df)})")
    print("=" * 120)
    print(rank_df.to_string(index=False))
    print("=" * 120)

    # Multivariate Cross-Validation on Low-Velocity Ambiguous Subset (< 0.35 m/s)
    sub_ambig = df[
        (df["stratum"].isin(["Strictly_Stationary", "Gait_Initiation", "Sustained_Shuffling"]))
        & (df["root_speed_mean"] < 0.35)
    ].copy()
    sub_ambig["is_mobile_target"] = (sub_ambig["stratum"] != "Strictly_Stationary").astype(int)

    top_candidates = [
        "log_leg_pose_std_norm",
        "log_norm_vel_std",
        "norm_vel_mean",
        "norm_vel_surge",
        "leg_ang_accel",
        "leg_to_upper_ratio",
        "log_pelvis_rot_std",
        "spine_sagittal_lean",
    ]

    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=42)
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, random_state=42))

    X_all = sub_ambig[top_candidates].to_numpy()
    y_all = sub_ambig["is_mobile_target"].to_numpy()
    scores = cross_val_score(clf, X_all, y_all, cv=cv, scoring="roc_auc")
    print(f"\n[Ambiguous Slow-Prefix Subset (v < 0.35 m/s, N={len(sub_ambig)})]")
    print(f"  -> Combined 8-Feature Prefix Classifier CV ROC-AUC: {np.mean(scores):.3f} ± {np.std(scores):.3f}")

    plot_discovery_dashboard(df, OUT_PLOT)


if __name__ == "__main__":
    main()