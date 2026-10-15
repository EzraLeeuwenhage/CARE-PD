"""
Analyzes prefix kinematics (first 15 frames / 0.5s) across all 6 walking strata.
Evaluates whether root planar velocity, ankle angular velocity, and hip positional
variance linearly separate 'Strictly_Stationary' from 'Gait_Initiation' to inform
the generative conditioning MLP.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.spatial.transform import Rotation
from scipy.stats import mannwhitneyu

import itertools
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline


DATA_PATH = Path("thesis/data/raw/PD-GaM/3D_SMPL/PD-GaM_3D_SMPL_rot_trans_canonical.npz")
STRATA_JSON = Path("thesis/data/metadata/walking_strata_labels.json")
LABELS_JSON = Path("thesis/data/metadata/pd_gam_labels.json")
OUT_PLOT = Path("thesis/visualizations/01_analyses/prefix_15f_strata_separation.png")

FPS = 30
PREFIX_LEN = 15  # 0.5 seconds at 30 FPS

# SMPL Joint Indices
L_HIP_IDX = 1
R_HIP_IDX = 2
L_ANKLE_IDX = 7
R_ANKLE_IDX = 8

TARGET_STRATA = [
    "Strictly_Stationary",
    "Gait_Initiation",
    "Steady_Mobile",
    "Sustained_Shuffling",
    "Mixed_Oscillation",
    "Gait_Termination",
]


def compute_joint_angular_speed(joint_rotvecs: np.ndarray, fps: int = 30) -> np.ndarray:
    """Computes frame-to-frame geodesic angular speed on SO(3) in deg/s."""
    if len(joint_rotvecs) < 2:
        return np.array([0.0])

    r = Rotation.from_rotvec(joint_rotvecs)
    r_curr = r[:-1]
    r_next = r[1:]

    # Relative rotation: R_rel = R_curr^T * R_next
    r_rel = r_curr.inv() * r_next
    angle_rad = r_rel.magnitude()
    angle_deg = np.degrees(angle_rad)
    return angle_deg * fps


def extract_prefix_features(pose_seq: np.ndarray, trans_seq: np.ndarray, prefix_len: int = 15, fps: int = 30) -> dict:
    """Extracts kinematic descriptors exclusively from the first prefix_len frames."""
    p_pose = pose_seq[:prefix_len]  # (prefix_len, 24, 3)
    p_trans = trans_seq[:prefix_len]  # (prefix_len, 3)
    T = len(p_trans)

    # Root Planar Velocity (m/s)
    dx = np.diff(p_trans[:, 0])
    dz = np.diff(p_trans[:, 2])
    v_planar = np.sqrt(dx**2 + dz**2) * fps
    mean_root_speed = float(np.mean(v_planar)) if len(v_planar) > 0 else 0.0
    max_root_speed = float(np.max(v_planar)) if len(v_planar) > 0 else 0.0
    var_root_speed = float(np.var(v_planar)) if len(v_planar) > 0 else 0.0
    net_root_displacement = float(np.linalg.norm(p_trans[-1, [0, 2]] - p_trans[0, [0, 2]]))

    # Pelvis / Hip 3D Positional Variance (m^2)
    var_x = float(np.var(p_trans[:, 0]))
    var_y = float(np.var(p_trans[:, 1]))
    var_z = float(np.var(p_trans[:, 2]))
    total_pelvis_var = var_x + var_y + var_z

    # Bilateral Ankle Angular Velocity (deg/s)
    l_ankle_speed = compute_joint_angular_speed(p_pose[:, L_ANKLE_IDX], fps=fps)
    r_ankle_speed = compute_joint_angular_speed(p_pose[:, R_ANKLE_IDX], fps=fps)
    bilateral_ankle_speed = 0.5 * (l_ankle_speed + r_ankle_speed)
    mean_ankle_speed = float(np.mean(bilateral_ankle_speed))
    max_ankle_speed = float(np.max(bilateral_ankle_speed))
    var_ankle_speed = float(np.var(bilateral_ankle_speed)) if len(bilateral_ankle_speed) > 0 else 0.0

    # Bilateral Hip Angular Variance (deg^2)
    l_hip_var = float(np.mean(np.var(np.degrees(p_pose[:, L_HIP_IDX]), axis=0)))
    r_hip_var = float(np.mean(np.var(np.degrees(p_pose[:, R_HIP_IDX]), axis=0)))
    mean_hip_rot_var = 0.5 * (l_hip_var + r_hip_var)

    return {
        "mean_root_speed": mean_root_speed,
        "max_root_speed": max_root_speed,
        "var_root_speed": var_root_speed,
        "net_root_disp": net_root_displacement,
        "total_pelvis_var": total_pelvis_var,
        "pelvis_ml_var": var_x,
        "pelvis_vt_var": var_y,
        "mean_ankle_speed": mean_ankle_speed,
        "max_ankle_speed": max_ankle_speed,
        "var_ankle_speed": var_ankle_speed,
        "mean_hip_rot_var": mean_hip_rot_var,
    }


def load_dataset_prefix_metrics() -> pd.DataFrame:
    """Processes all sequences and compiles prefix metrics into a DataFrame."""
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found at {DATA_PATH}")
    if not STRATA_JSON.exists():
        raise FileNotFoundError(f"Strata mapping not found at {STRATA_JSON}")

    with open(STRATA_JSON, "r") as f:
        strata_map = json.load(f)

    key_to_sev = {}
    if LABELS_JSON.exists():
        with open(LABELS_JSON, "r") as f:
            meta = json.load(f)
            key_to_sev = meta.get("key_to_severity", meta)

    records = []
    with np.load(DATA_PATH, allow_pickle=True) as npz:
        pose_keys = [k for k in npz.files if not k.endswith("_trans")]
        print(f"Extracting 15-frame prefix features from {len(pose_keys)} sequences...")

        for k in pose_keys:
            trans_k = f"{k}_trans"
            if trans_k not in npz:
                continue

            pose_seq = npz[k]
            trans_seq = npz[trans_k]

            if len(pose_seq) < PREFIX_LEN:
                continue

            base_k = k.split("_down")[0] if "_down" in k else k
            base_k = base_k.replace("generated_walk_", "")
            stratum = strata_map.get(base_k, "Unclassified")

            feats = extract_prefix_features(pose_seq, trans_seq, prefix_len=PREFIX_LEN, fps=FPS)
            feats["key"] = base_k
            feats["stratum"] = stratum
            feats["severity"] = key_to_sev.get(base_k, -1)
            records.append(feats)

    df = pd.DataFrame(records)
    return df[df["stratum"].isin(TARGET_STRATA)].copy()


def compute_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Computes Area Under the ROC curve using Wilcoxon-Mann-Whitney U statistic."""
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    u_stat, _ = mannwhitneyu(pos, neg, alternative="greater")
    return float(u_stat / (len(pos) * len(neg)))


def evaluate_separability(df: pd.DataFrame, feat_cols: list[str]) -> pd.DataFrame:
    """Evaluates separation power between Strictly_Stationary and Gait_Initiation."""
    sub = df[df["stratum"].isin(["Strictly_Stationary", "Gait_Initiation"])].copy()
    sub["is_initiation"] = (sub["stratum"] == "Gait_Initiation").astype(int)

    stat_sub = sub[sub["is_initiation"] == 0]
    init_sub = sub[sub["is_initiation"] == 1]

    results = []
    for feat in feat_cols:
        v_stat = stat_sub[feat].to_numpy()
        v_init = init_sub[feat].to_numpy()

        # Effect size (Cohen's d)
        m_diff = np.mean(v_init) - np.mean(v_stat)
        pooled_std = np.sqrt((np.var(v_init) + np.var(v_stat)) / 2.0 + 1e-8)
        cohens_d = m_diff / pooled_std

        # Non-parametric p-value
        _, p_val = mannwhitneyu(v_init, v_stat, alternative="two-sided")

        # ROC-AUC (separability score)
        auc = compute_auc(sub["is_initiation"].to_numpy(), sub[feat].to_numpy())
        auc = max(auc, 1.0 - auc)  # Direction agnostic [0.5 -> 1.0]

        results.append({
            "Feature": feat,
            "Stationary Mean ± Std": f"{np.mean(v_stat):.4f} ± {np.std(v_stat):.4f}",
            "Initiation Mean ± Std": f"{np.mean(v_init):.4f} ± {np.std(v_init):.4f}",
            "Cohen's d": round(cohens_d, 2),
            "p-value": f"{p_val:.2e}",
            "AUC": round(auc, 3),
        })

    return pd.DataFrame(results).sort_values("AUC", ascending=False)


def plot_prefix_analysis(df: pd.DataFrame, out_path: Path):
    """Renders the comprehensive 6-strata comparison and stationary-vs-initiation dashboard

    with background fading, top-level z-ordering, and zoomed low-velocity insets.
    """
    sns.set_theme(style="whitegrid")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    palette = {
        "Strictly_Stationary": "#e15759",
        "Gait_Initiation": "#4e79a7",
        "Steady_Mobile": "#59a14f",
        "Sustained_Shuffling": "#edc948",
        "Mixed_Oscillation": "#b07aa1",
        "Gait_Termination": "#f28e2b",
    }

    # Root Planar Speed Boxplot
    sns.boxplot(
        data=df,
        x="stratum",
        y="mean_root_speed",
        order=TARGET_STRATA,
        palette=palette,
        showfliers=False,
        width=0.5,
        ax=axes[0, 0],
    )
    axes[0, 0].set_title("Prefix Root Planar Speed across Strata (First 15 Frames)", fontsize=12, fontweight="bold")
    axes[0, 0].set_ylabel("Mean Planar Speed (m/s)", fontsize=11)
    axes[0, 0].set_xlabel("")
    axes[0, 0].tick_params(axis="x", rotation=25)
    axes[0, 0].axhline(0.131, color="red", linestyle="--", alpha=0.7, label="Stationary Bound (0.131 m/s)")
    axes[0, 0].legend(loc="upper left")

    # Bilateral Ankle Speed Boxplot
    sns.boxplot(
        data=df,
        x="stratum",
        y="mean_ankle_speed",
        order=TARGET_STRATA,
        palette=palette,
        showfliers=False,
        width=0.5,
        ax=axes[0, 1],
    )
    axes[0, 1].set_title("Prefix Bilateral Ankle Angular Speed (First 15 Frames)", fontsize=12, fontweight="bold")
    axes[0, 1].set_ylabel("Ankle Speed (deg/s)", fontsize=11)
    axes[0, 1].set_xlabel("")
    axes[0, 1].tick_params(axis="x", rotation=25)

    # Helper function to plot layers in explicit order with custom z-orders
    def draw_stratified_scatter(ax, x_col, y_col):
        # Steady Mobile (Faded background)
        df_mob = df[df["stratum"] == "Steady_Mobile"]
        ax.scatter(
            df_mob[x_col], df_mob[y_col],
            c=palette["Steady_Mobile"], label="Steady_Mobile",
            s=25, alpha=0.12, edgecolors="none", zorder=1
        )

        # Strictly Stationary (Bold foreground)
        df_stat = df[df["stratum"] == "Strictly_Stationary"]
        ax.scatter(
            df_stat[x_col], df_stat[y_col],
            c=palette["Strictly_Stationary"], label="Strictly_Stationary",
            marker="s", s=110, alpha=0.95, edgecolors="black", linewidths=1.2, zorder=4
        )

        # Gait Initiation (Top-most foreground)
        df_init = df[df["stratum"] == "Gait_Initiation"]
        ax.scatter(
            df_init[x_col], df_init[y_col],
            c=palette["Gait_Initiation"], label="Gait_Initiation",
            marker="X", s=120, alpha=0.95, edgecolors="black", linewidths=1.2, zorder=5
        )

    # Root Speed vs. Ankle Speed with Zoomed Inset
    ax_bl = axes[1, 0]
    draw_stratified_scatter(ax_bl, "mean_root_speed", "mean_ankle_speed")
    ax_bl.set_title("Prefix 2D Separation: Root Speed vs. Ankle Velocity", fontsize=12, fontweight="bold")
    ax_bl.set_xlabel("Mean Root Planar Speed (m/s)", fontsize=11)
    ax_bl.set_ylabel("Mean Ankle Angular Speed (deg/s)", fontsize=11)
    ax_bl.axvline(0.131, color="red", linestyle="--", alpha=0.5)
    ax_bl.legend(loc="upper left", framealpha=0.9)

    # Inset zoom for Bottom-Left: low-speed zone [0, 0.25 m/s]
    ax_bl_inset = inset_axes(ax_bl, width="42%", height="42%", loc="center right", borderpad=1.5)
    draw_stratified_scatter(ax_bl_inset, "mean_root_speed", "mean_ankle_speed")
    ax_bl_inset.set_xlim(-0.01, 0.25)
    ax_bl_inset.set_ylim(-2, 35)
    ax_bl_inset.axvline(0.131, color="red", linestyle="--", alpha=0.6)
    ax_bl_inset.set_title("Zoom: v ≤ 0.25 m/s", fontsize=9, fontweight="bold")
    ax_bl_inset.tick_params(labelsize=8)
    mark_inset(ax_bl, ax_bl_inset, loc1=2, loc2=4, fc="none", ec="0.4", ls="--")

    # Root Speed vs. Pelvis Positional Variance with Zoomed Inset
    ax_br = axes[1, 1]
    draw_stratified_scatter(ax_br, "mean_root_speed", "total_pelvis_var")
    ax_br.set_title("Prefix 2D Separation: Root Speed vs. Pelvis Positional Variance", fontsize=12, fontweight="bold")
    ax_br.set_xlabel("Mean Root Planar Speed (m/s)", fontsize=11)
    ax_br.set_ylabel("Total Pelvis Variance (m²)", fontsize=11)
    ax_br.axvline(0.131, color="red", linestyle="--", alpha=0.5)
    ax_br.legend(loc="upper left", framealpha=0.9)

    # Inset zoom for Bottom-Right: low-speed variance zone
    ax_br_inset = inset_axes(ax_br, width="42%", height="42%", loc="center right", borderpad=1.5)
    draw_stratified_scatter(ax_br_inset, "mean_root_speed", "total_pelvis_var")
    ax_br_inset.set_xlim(-0.01, 0.25)
    ax_br_inset.set_ylim(-0.0002, 0.004)
    ax_br_inset.axvline(0.131, color="red", linestyle="--", alpha=0.6)
    ax_br_inset.set_title("Zoom: v ≤ 0.25 m/s", fontsize=9, fontweight="bold")
    ax_br_inset.tick_params(labelsize=8)
    mark_inset(ax_br, ax_br_inset, loc1=2, loc2=4, fc="none", ec="0.4", ls="--")

    plt.suptitle("Prefix Kinematics Analysis (Horizon: 15 Frames / 0.5s)", fontsize=15, fontweight="bold", y=0.99)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved updated diagnostic figure to: {out_path.resolve()}")


def evaluate_feature_combinations(
    df: pd.DataFrame, 
    candidate_features: list[str], 
    max_k: int = 3, 
    n_splits: int = 5, 
    n_repeats: int = 10,
    seed: int = 42
) -> pd.DataFrame:
    """Performs an exhaustive subset search across feature combinations,

    ranking them by out-of-fold Cross-Validation ROC-AUC.
    """
    sub = df[df["stratum"].isin(["Strictly_Stationary", "Gait_Initiation"])].copy()
    y = (sub["stratum"] == "Gait_Initiation").astype(int).to_numpy()

    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    clf = make_pipeline(StandardScaler(), LogisticRegression(penalty="l2", C=1.0, solver="lbfgs", random_state=seed))

    results = []

    for k in range(1, max_k + 1):
        for combo in itertools.combinations(candidate_features, k):
            X = sub[list(combo)].to_numpy()

            # Out-of-fold CV ROC-AUC
            scores = cross_val_score(clf, X, y, cv=cv, scoring="roc_auc")
            mean_auc = float(np.mean(scores))
            std_auc = float(np.std(scores))

            # Full-fit coefficients for inspection of feature weights
            clf.fit(X, y)
            coefs = clf.named_steps["logisticregression"].coef_[0]
            coef_str = ", ".join([f"{c:+.2f}" for c in coefs])

            results.append({
                "Size (k)": k,
                "Features": " + ".join(combo),
                "CV AUC (Mean ± Std)": f"{mean_auc:.3f} ± {std_auc:.3f}",
                "Mean CV AUC": mean_auc,
                "Std CV AUC": std_auc,
                "Standardized Weights": f"[{coef_str}]"
            })

    res_df = pd.DataFrame(results).sort_values("Mean CV AUC", ascending=False).reset_index(drop=True)
    return res_df


def main():
    df = load_dataset_prefix_metrics()

    print("\n" + "=" * 80)
    print("PREFIX KINEMATICS SUMMARY ACROSS ALL 6 WALKING STRATA (First 15 Frames / 0.5s)")
    print("=" * 80)
    summary = df.groupby("stratum").agg(
        Count=("key", "count"),
        Root_Speed_Mean=("mean_root_speed", "mean"),
        Root_Speed_Std=("mean_root_speed", "std"),
        Ankle_Speed_Mean=("mean_ankle_speed", "mean"),
        Pelvis_Var_Mean=("total_pelvis_var", lambda x: np.mean(x) * 1e4),  # Scaled to 10^-4 m^2
    ).loc[TARGET_STRATA]

    summary_header = f"{'Stratum':<22} | {'Count':<6} | {'Root Speed (m/s)':<18} | {'Ankle Speed (deg/s)':<20} | {'Pelvis Var (10⁻⁴ m²)':<20}"
    print(summary_header)
    print("-" * len(summary_header))
    for stratum, row in summary.iterrows():
        print(
            f"{stratum:<22} | {int(row['Count']):<6} | "
            f"{row['Root_Speed_Mean']:>7.3f} ± {row['Root_Speed_Std']:<7.3f} | "
            f"{row['Ankle_Speed_Mean']:>9.2f}          | "
            f"{row['Pelvis_Var_Mean']:>9.2f}"
        )
    print("=" * len(summary_header))

    # Evaluate separability between Strictly_Stationary and Gait_Initiation
    feat_cols = [
        "mean_root_speed",
        "max_root_speed",
        "var_root_speed",
        "net_root_disp",
        "mean_ankle_speed",
        "max_ankle_speed",
        "var_ankle_speed",
        "total_pelvis_var",
        "pelvis_ml_var",
        "mean_hip_rot_var",
    ]

    sep_df = evaluate_separability(df, feat_cols)

    print("\n" + "=" * 90)
    print("SEPARABILITY ANALYSIS: 'Strictly_Stationary' vs. 'Gait_Initiation' (N_stat=24, N_init=26)")
    print("=" * 90)
    print(f"{'Feature':<20} | {'Stationary':<20} | {'Initiation':<20} | {'Cohen d':<8} | {'p-val':<9} | {'AUC':<5}")
    print("-" * 90)
    for _, r in sep_df.iterrows():
        cohen_val = r["Cohen's d"]
        print(
            f"{r['Feature']:<20} | {r['Stationary Mean ± Std']:<20} | {r['Initiation Mean ± Std']:<20} | "
            f"{cohen_val:>7.2f} | {r['p-value']:<9} | {r['AUC']:>5.3f}"
        )
    print("=" * 90)

    plot_prefix_analysis(df, OUT_PLOT)

    # evaluate multivariate feature combinations
    kinematic_candidates = [
        "mean_root_speed",
        "max_root_speed",
        "var_root_speed",
        "mean_ankle_speed",
        "max_ankle_speed",
        "var_ankle_speed",
    ]

    combo_df = evaluate_feature_combinations(
        df=df, 
        candidate_features=kinematic_candidates, 
        max_k=3, 
        n_splits=5, 
        n_repeats=10, 
        seed=42
    )

    print("\n" + "=" * 95)
    print("TOP MULTIVARIATE FEATURE COMBINATIONS ('Strictly_Stationary' vs. 'Gait_Initiation')")
    print("Evaluated via Repeated 5-Fold Stratified CV (10 Repeats = 50 Folds)")
    print("=" * 95)
    header = f"{'Rank':<5} | {'k':<3} | {'Mean CV AUC':<12} | {'Weights (Std)':<20} | {'Features'}"
    print(header)
    print("-" * len(header))
    for rank, row in combo_df.head(10).iterrows():
        print(
            f"{rank+1:<5} | {row['Size (k)']:<3} | "
            f"{row['CV AUC (Mean ± Std)']:<12} | "
            f"{row['Standardized Weights']:<20} | "
            f"{row['Features']}"
        )
    print("=" * 95)


if __name__ == "__main__":
    main()