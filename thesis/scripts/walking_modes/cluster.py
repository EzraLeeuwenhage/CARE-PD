from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from thesis.src.data_splits import normalize_clip_key
from thesis.src.dataloader import FullSequenceSMPLDataset
from thesis.src.utils.pipeline_utils import load_config

CONFIG_PATH = "thesis/configs/spatiotemporal_3d.yaml"
OUT_SUBSTRATA_JSON = Path("thesis/data/metadata/walking_strata_subgroups.json")
OUT_CLUSTER_PLOT = Path("thesis/visualizations/01_analyses/trans_trajectory_clustering.png")

V_STAT = 0.131
V_MOB = 0.310
MAX_LEN = 200
FPS = 30


def extract_trans_trajectory_features(trans_slice: np.ndarray, fps: int = 30) -> dict:
    T = trans_slice.shape[0]
    if T < 2:
        return {k: 0.0 for k in [
            "mean_velocity", "max_velocity", "velocity_cv", "acceleration_slope",
            "net_displacement", "tortuosity", "var_lateral", "var_vertical",
            "vert_peak_freq", "frac_cautious", "frac_moderate", "frac_brisk"
        ]}

    dx = np.diff(trans_slice[:, 0])
    dz = np.diff(trans_slice[:, 2])

    # 1. Planar velocities
    v_planar = np.sqrt(dx**2 + dz**2) * fps
    mean_v = float(np.mean(v_planar))
    max_v = float(np.max(v_planar))
    std_v = float(np.std(v_planar))
    cv_v = float(std_v / (mean_v + 1e-6))

    # 2. Pacing acceleration slope (m/s²)
    if len(v_planar) > 5:
        time_axis = np.arange(len(v_planar)) / fps
        slope = float(np.polyfit(time_axis, v_planar, deg=1)[0])
    else:
        slope = 0.0

    # 3. Path geometry and tortuosity (capped to avoid outlier singularities)
    path_len = float(np.sum(v_planar) / fps)
    net_disp = float(np.linalg.norm(trans_slice[-1, [0, 2]] - trans_slice[0, [0, 2]]))
    tortuosity = float(min(path_len / (net_disp + 1e-6), 10.0))

    # 4. Rotation-invariant sway (minor principal axis of ground plane) & vertical variance
    cov_2d = np.cov(trans_slice[:, [0, 2]], rowvar=False)
    eigvals = np.linalg.eigvalsh(cov_2d)
    var_lateral = float(eigvals[0])  # Perpendicular to progression direction
    var_vertical = float(np.var(trans_slice[:, 1]))

    # Dominant step frequency from vertical bounce (FFT with Hanning window to reduce DC leakage)
    if T >= 30:
        y_centered = trans_slice[:, 1] - np.mean(trans_slice[:, 1])
        windowed = y_centered * np.hanning(T)
        fft_vals = np.abs(np.fft.rfft(windowed, n=256))
        fft_freqs = np.fft.rfftfreq(256, d=1.0 / fps)
        step_band = (fft_freqs >= 0.8) & (fft_freqs <= 3.5)
        if np.any(step_band) and np.max(fft_vals[step_band]) > 1e-5:
            vert_peak_freq = float(fft_freqs[step_band][np.argmax(fft_vals[step_band])])
        else:
            vert_peak_freq = 0.0
    else:
        vert_peak_freq = 0.0

    # 5. Velocity regime distribution fractions
    frac_cautious = float(np.mean((v_planar >= V_MOB) & (v_planar < 0.60)))
    frac_moderate = float(np.mean((v_planar >= 0.60) & (v_planar < 1.00)))
    frac_brisk = float(np.mean(v_planar >= 1.00))

    return {
        "mean_velocity": mean_v,
        "max_velocity": max_v,
        "velocity_cv": cv_v,
        "acceleration_slope": slope,
        "net_displacement": net_disp,
        "tortuosity": tortuosity,
        "var_lateral": var_lateral,
        "var_vertical": var_vertical,
        "vert_peak_freq": vert_peak_freq,
        "frac_cautious": frac_cautious,
        "frac_moderate": frac_moderate,
        "frac_brisk": frac_brisk,
    }


def discover_trajectory_clusters(
    feature_df: pd.DataFrame,
    n_clusters_range: range = range(3, 11),
    target_k: int = 4,
    out_plot: Path = OUT_CLUSTER_PLOT,
) -> tuple[np.ndarray, dict[int, str]]:
    """Performs feature standardization, K-Means clustering, and profiles subgroups."""
    exclude = {"key", "base_stratum", "severity", "cluster", "sub_stratum", "pca_1", "pca_2"}
    feature_cols = [c for c in feature_df.columns if c not in exclude]
    X = feature_df[feature_cols].to_numpy()

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Evaluate cluster validity across candidate k
    print("\n--- CLUSTER SEPARATION DIAGNOSTICS (Silhouette Analysis) ---")
    best_k, best_score = target_k, -1.0
    for k in n_clusters_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X_scaled)
        score = silhouette_score(X_scaled, labels)
        print(f"  k = {k} | Silhouette Score: {score:.3f}")
        if score > best_score:
            best_score = score
            best_k = k

    # Fit final clustering with target_k
    k_final = best_k
    print(f"\nFitting final K-Means with k={k_final} on {len(feature_df):,} sequences...")
    kmeans = KMeans(n_clusters=k_final, random_state=42, n_init=20)
    cluster_labels = kmeans.fit_predict(X_scaled)
    feature_df["cluster"] = cluster_labels

    # Biomechanically label each cluster based on centroid properties, appending cluster ID to prevent collisions
    profile = feature_df.groupby("cluster")[feature_cols].mean()
    cluster_names = {}
    for c_id, row in profile.iterrows():
        mean_v = row["mean_velocity"]
        slope = row["acceleration_slope"]
        tort = row["tortuosity"]

        if tort >= 1.12:
            base_name = "Steady_Curvilinear_Weaving"
        elif slope >= 0.08:
            base_name = "Steady_Accelerating"
        elif slope <= -0.08:
            base_name = "Steady_Decelerating"
        elif mean_v >= 1.05:
            base_name = "Steady_Brisk_Locomotion"
        elif mean_v >= 0.70:
            base_name = "Steady_Moderate_Paced"
        else:
            base_name = "Steady_Cautious_Hypokinetic"

        cluster_names[c_id] = f"{base_name}_C{c_id}"

    feature_df["sub_stratum"] = feature_df["cluster"].map(cluster_names)

    # Visualize via PCA projection
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    feature_df["pca_1"] = X_pca[:, 0]
    feature_df["pca_2"] = X_pca[:, 1]

    plot_clustering_dashboard(feature_df, profile, cluster_names, pca, out_plot)

    return cluster_labels, cluster_names


def plot_clustering_dashboard(df: pd.DataFrame, profile: pd.DataFrame, names: dict, pca: PCA, out_path: Path):
    """Plots PCA cluster landscape and feature comparisons."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    unique_subgroups = sorted(df["sub_stratum"].unique())
    palette = dict(zip(unique_subgroups, sns.color_palette("Set2", len(unique_subgroups))))

    # Panel 1: PCA Projection
    for c_id, name in names.items():
        sub = df[df["cluster"] == c_id]
        col = palette[name]
        axes[0].scatter(
            sub["pca_1"],
            sub["pca_2"],
            label=f"{name} (N={len(sub)})",
            s=30,
            alpha=0.75,
            color=[col],
        )

    var_ratio = pca.explained_variance_ratio_ * 100
    axes[0].set_title(
        f"Unsupervised Trajectory Clusters (PCA Projection)\nVar Explained: {var_ratio[0]:.1f}% + {var_ratio[1]:.1f}%",
        fontsize=12,
        fontweight="bold",
    )
    axes[0].set_xlabel("Principal Component 1 (Velocity & Travel Scale)", fontsize=11)
    axes[0].set_ylabel("Principal Component 2 (Tortuosity & Cadence Dynamics)", fontsize=11)
    axes[0].legend(loc="lower right", fontsize=9, framealpha=0.9)
    axes[0].grid(True, linestyle="--", alpha=0.5)

    # Panel 2: Physical Speed Distributions per Subgroup
    sns.boxplot(
        data=df,
        x="sub_stratum",
        y="mean_velocity",
        hue="sub_stratum",
        order=unique_subgroups,
        ax=axes[1],
        palette=palette,
        showfliers=False,
        width=0.5,
        legend=False,
    )
    axes[1].set_title("Mean Planar Speed by Discovered Subgroup (m/s)", fontsize=12, fontweight="bold")
    axes[1].set_ylabel("Mean Planar Speed (m/s)", fontsize=11)
    axes[1].set_xlabel("")
    axes[1].tick_params(axis="x", rotation=25)
    axes[1].grid(axis="y", linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Saved clustering dashboard to: {out_path.resolve()}")


def main():
    cfg = load_config(CONFIG_PATH)
    cfg["data"]["normalize"] = False
    cfg["data"]["root_representation"] = "absolute"
    cfg["model"]["generation_mode"] = "one_shot"
    cfg["windowing"]["max_sequence_len"] = MAX_LEN

    print(f"Loading full dataset via FullSequenceSMPLDataset (mode='all', max_len={MAX_LEN})...")
    dataset = FullSequenceSMPLDataset(cfg, mode="all")

    strata_labels_path = Path("thesis/data/metadata/walking_strata_labels.json")
    with open(strata_labels_path, "r") as f:
        existing_strata = json.load(f)

    records = []
    for idx in range(len(dataset)):
        key, start_idx = dataset.window_indices[idx]
        base_key = normalize_clip_key(key)

        num_frames = dataset.pose_data[key].shape[0]
        T = min(num_frames - start_idx, dataset.max_len)
        trans_slice = dataset.trans_data[key][start_idx : start_idx + T]

        feats = extract_trans_trajectory_features(trans_slice, fps=FPS)
        feats["key"] = base_key
        feats["base_stratum"] = existing_strata.get(base_key, "Steady_Mobile")
        feats["severity"] = dataset.key_to_severity.get(base_key, 0)
        records.append(feats)

    df_all = pd.DataFrame(records)

    # Focus clustering on the 1,616 Steady_Mobile sequences
    df_mobile = df_all[df_all["base_stratum"] == "Steady_Mobile"].copy().reset_index(drop=True)
    print(f"\nIsolating {len(df_mobile):,} 'Steady_Mobile' sequences for trajectory decomposition...")

    # Discover subgroups inside Steady_Mobile
    labels, cluster_names = discover_trajectory_clusters(df_mobile, target_k=4)

    # Print Profile Breakdown Table
    summary = df_mobile.groupby("sub_stratum").agg(
        Count=("key", "count"),
        Speed_Mean=("mean_velocity", "mean"),
        Speed_Std=("mean_velocity", "std"),
        Slope_Mean=("acceleration_slope", "mean"),
        Tortuosity=("tortuosity", "mean"),
        Vert_Freq=("vert_peak_freq", "mean"),
    )

    print("\n" + "=" * 92)
    print("DISCOVERED STEADY_MOBILE SUB-STRATA BREAKDOWN (From 3D Trans Only)")
    print("=" * 92)
    hdr = f"{'Sub-Stratum':<32} | {'Count':<6} | {'Speed (m/s)':<17} | {'Slope (m/s²)':<14} | {'Tortuosity':<10} | {'Cadence (Hz)'}"
    print(hdr)
    print("-" * len(hdr))
    for name, r in summary.iterrows():
        pct = (r["Count"] / len(df_mobile)) * 100
        print(
            f"{name:<32} | {int(r['Count']):<6} | "
            f"{r['Speed_Mean']:>6.3f} ± {r['Speed_Std']:<6.3f}  | "
            f"{r['Slope_Mean']:>+10.3f}   | "
            f"{r['Tortuosity']:>8.3f}  | "
            f"{r['Vert_Freq']:>8.2f} Hz"
        )
    print("=" * 92)

    # Compile unified metadata mapping: preserves rare strata, replaces Steady_Mobile with sub-strata
    updated_strata_map = existing_strata.copy()
    mobile_sub_strata = dict(zip(df_mobile["key"], df_mobile["sub_stratum"]))
    updated_strata_map.update(mobile_sub_strata)

    OUT_SUBSTRATA_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_SUBSTRATA_JSON, "w") as f:
        json.dump(updated_strata_map, f, indent=2)
    print(f"\nSaved updated fine-grained strata map to: {OUT_SUBSTRATA_JSON.resolve()}")


if __name__ == "__main__":
    main()