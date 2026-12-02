"""Matplotlib figures of the evaluation.

They show sequence lengths, stationary-track metrics, plausibility measures over the epochs and kinematic
plots of the anchor sequences.
"""

from pathlib import Path
from typing import Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.spatial.transform import Rotation


def plot_sequence_length_distributions(
    data: Union[dict, pd.DataFrame, object],
    out_dir: Union[str, Path],
    labels: dict = None,
    prefix: str = "",
    dataset_label: str = "",
):
    """Generates sequence length overview and per-class breakdown plots.

    Accepts:
      - Dictionary: pose_dict {seq_key: array_of_shape_(T, ...)} with labels {seq_key: int}
      - DataFrame: containing 'length' and 'severity' columns
      - Dataset: PyTorch Dataset instance (backwards-compatible)
    """
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    lengths = []
    severities = []

    # Fast in-memory dictionary path (Microsecond extraction)
    if isinstance(data, dict):
        labels_dict = labels if labels is not None else {}
        for k, v in data.items():
            if k.endswith("_trans"):
                continue
            lengths.append(int(v.shape[0]))
            severities.append(int(labels_dict.get(k, 0)))
    elif isinstance(data, pd.DataFrame):
        lengths = data["length"].tolist()
        severities = data["severity"].tolist()
    elif hasattr(data, "window_indices") and hasattr(data, "pose_data"):
        for idx, (key, start_idx) in enumerate(data.window_indices):
            raw_len = data.pose_data[key].shape[0]
            max_len = getattr(data, "max_len", getattr(data, "window_size", raw_len))
            eff_len = min(max_len, raw_len - start_idx)
            sev = data.get_severity(idx)
            lengths.append(eff_len)
            severities.append(sev)
    else:
        for idx in range(len(data)):
            item = data[idx]
            lengths.append(int(item["seq_len"]))
            severities.append(int(item["severity"]))

    df = pd.DataFrame({"length": lengths, "severity": severities})
    total_seqs = len(df)
    if total_seqs == 0:
        print(f"[Plot Warning] No sequences found for {dataset_label}. Skipping length plots.")
        return

    palette = {0: "#5b8def", 1: "#f28e2b", 2: "#59a14f", 3: "#e15759"}
    classes = sorted(df["severity"].unique())
    title_suffix = f" ({dataset_label})" if dataset_label else ""

    # Overview plot
    fig, axes = plt.subplots(1, 2, figsize=(16, 5))
    mean_len = df["length"].mean()
    median_len = df["length"].median()

    sns.histplot(
        df["length"],
        kde=True,
        ax=axes[0],
        color="#7ea4e0",
        edgecolor="black",
        line_kws={"linewidth": 2, "color": "#2c64b5"},
    )
    axes[0].axvline(mean_len, color="red", linestyle="--", linewidth=2, label=f"Mean: {mean_len:.1f}")
    axes[0].axvline(median_len, color="green", linestyle=":", linewidth=2, label=f"Median: {median_len:.1f}")
    axes[0].set_title(
        f"Distribution of Sequence Lengths (N={total_seqs}){title_suffix}", fontsize=14, fontweight="bold"
    )
    axes[0].set_xlabel("Sequence Length (Frames)", fontsize=12)
    axes[0].set_ylabel("Frequency", fontsize=12)
    axes[0].legend(loc="upper right")
    axes[0].grid(axis="y", linestyle="--", alpha=0.6)

    for sev in classes:
        sub = df[df["severity"] == sev]
        if len(sub) > 1 and sub["length"].nunique() > 1:
            sns.kdeplot(
                sub["length"],
                ax=axes[1],
                label=f"Class {sev} (N={len(sub)})",
                color=palette.get(sev, "gray"),
                fill=True,
                alpha=0.3,
                linewidth=2,
            )
        elif len(sub) > 0:
            axes[1].axvline(
                sub["length"].iloc[0],
                color=palette.get(sev, "gray"),
                label=f"Class {sev} (Constant: {sub['length'].iloc[0]})",
            )

    axes[1].set_title(f"Sequence Lengths by Severity Class{title_suffix}", fontsize=14, fontweight="bold")
    axes[1].set_xlabel("Sequence Length (Frames)", fontsize=12)
    axes[1].set_ylabel("Density", fontsize=12)
    axes[1].legend(title="Class_Label", loc="upper right")
    axes[1].grid(axis="y", linestyle="--", alpha=0.6)

    plt.tight_layout()
    fig1_path = out_path / f"{prefix}sequence_length_overview.png"
    plt.savefig(fig1_path, dpi=300)
    plt.close()
    print(f"Saved sequence length overview plot to: {fig1_path}")

    # 2x2 Breakdown per severity class
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    axes_flat = axes.flatten()

    for idx, sev in enumerate(classes):
        if idx >= 4:
            break
        ax = axes_flat[idx]
        sub = df[df["severity"] == sev]
        n_samples = len(sub)
        c_mean = sub["length"].mean()
        c_median = sub["length"].median()
        color = palette.get(sev, "gray")

        sns.histplot(
            sub["length"],
            kde=True if sub["length"].nunique() > 1 else False,
            ax=ax,
            color=color,
            alpha=0.4,
            edgecolor="black",
            line_kws={"linewidth": 2, "color": color},
        )
        ax.axvline(c_mean, color="red", linestyle="--", linewidth=1.8, label=f"Mean: {c_mean:.1f}")
        ax.axvline(c_median, color="green", linestyle=":", linewidth=1.8, label=f"Median: {c_median:.1f}")
        ax.set_title(f"Class {sev} (N={n_samples})", fontsize=13, fontweight="bold")
        ax.set_xlabel("Sequence Length (Frames)", fontsize=11)
        ax.set_ylabel("Frequency", fontsize=11)
        ax.legend(loc="upper right")
        ax.grid(axis="y", linestyle="--", alpha=0.6)

    for idx in range(len(classes), 4):
        axes_flat[idx].set_visible(False)

    plt.suptitle(
        f"Sequence Length Distributions by Severity Class{title_suffix}", fontsize=16, fontweight="bold", y=1.01
    )
    plt.tight_layout()
    fig2_path = out_path / f"{prefix}sequence_lengths_by_class.png"
    plt.savefig(fig2_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved 2x2 per-class breakdown plot to: {fig2_path}")


def plot_stationary_sequence_eval_metrics(
    stationary_records, distances_df, output_dir, show_outliers=False, min_travel=0.5
):
    """Plots a 2x2 dashboard of the four stationary-track metrics, without separating the severity classes."""
    df = pd.DataFrame(stationary_records)
    if df.empty:
        print("[Stationary Plot] No stationary records available to plot.")
        return

    # Filter strictly to the unified overall stationary records
    if "Overall" in df["Severity Class"].values:
        df = df[df["Severity Class"] == "Overall"].copy()
    else:
        df["Severity Class"] = "Overall"
    raw_classes = ["Overall"]

    sns.set_theme(style="whitegrid")
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    palette = {"Ground Truth": "cornflowerblue", "Generated": "salmon"}

    metrics_config = [
        {
            "key": "mean_global_walking_speed",
            "name": "Global Walking Speed",
            "title": "Mean Global Walking Speed (H36M)",
            "ylabel": "Speed (m/s)",
            "clinical_note": None,
        },
        {
            "key": "mean_cadence",
            "name": "Mean Cadence",
            "title": "Mean Cadence (H36M)",
            "ylabel": "Cadence (steps/min)",
            "clinical_note": None,
        },
        {
            "key": "ankle_bradykinesia",
            "name": "Ankle Bradykinesia",
            "title": "Min Ankle Bradykinesia (SMPL)",
            "ylabel": "Physical Amplitude AUC (deg/s·Hz)",
            "clinical_note": "Lower = More Severe",
        },
        {
            "key": "wrist_smoothness_auc",
            "name": "Wrist Smoothness AUC",
            "title": "Max Wrist Jitter Energy (SMPL)",
            "ylabel": "Relative Jitter Energy (%)",
            "clinical_note": "Higher = More Severe",
        },
    ]

    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    axes_flat = axes.flatten()

    for idx, cfg in enumerate(metrics_config):
        ax = axes_flat[idx]
        sub_df = df[df["Metric"] == cfg["key"]].copy()

        # Annotate overall sample sizes
        class_label_map = {}
        for c in raw_classes:
            n_gt = len(sub_df[(sub_df["Severity Class"] == c) & (sub_df["Source"] == "Ground Truth")])
            n_gen = len(sub_df[(sub_df["Severity Class"] == c) & (sub_df["Source"] == "Generated")])
            class_label_map[c] = f"Overall\n({n_gt} / {n_gen})"

        sub_df["Class_Label"] = sub_df["Severity Class"].map(class_label_map)
        ordered_labels = [class_label_map[c] for c in raw_classes if c in class_label_map]

        sns.boxplot(
            data=sub_df,
            x="Class_Label",
            y="Value",
            hue="Source",
            order=ordered_labels,
            hue_order=["Ground Truth", "Generated"],
            palette=palette,
            showfliers=show_outliers,
            width=0.35,
            ax=ax,
        )

        if cfg.get("clinical_note"):
            ax.set_title(f"{cfg['title']}\n[{cfg['clinical_note']}]", fontsize=12, fontweight="bold", pad=25)
        else:
            ax.set_title(f"{cfg['title']}", fontsize=12, fontweight="bold", pad=25)

        ax.set_ylabel(cfg["ylabel"], fontsize=11)
        ax.set_xlabel("(Sample sizes: GT / Generated)", fontsize=11)
        ax.grid(axis="y", linestyle="--", alpha=0.5)

        # Plot single unified distance badge
        if distances_df is not None and not distances_df.empty and not sub_df[sub_df["Source"] == "Generated"].empty:
            y_min_auto, y_max_auto = ax.get_ylim()
            y_range = max(y_max_auto - y_min_auto, 1e-5)
            ax.set_ylim(y_min_auto - (y_range * 0.05), y_max_auto + (y_range * 0.32))

            x_ticks = [tick.get_text() for tick in ax.get_xticklabels()]
            for x_idx, label_text in enumerate(x_ticks):
                sev_name = label_text.split("\n")[0]
                match = distances_df[
                    (distances_df["Severity"].astype(str) == sev_name) & (distances_df["Metric"] == cfg["name"])
                ]
                if not match.empty:
                    energy = match.iloc[0]["Norm_Energy"]
                    floor = match.iloc[0]["Norm_Energy_Noise_Floor"]
                    if np.isnan(energy):
                        badge_text = "NE: N/A"
                    else:
                        badge_text = (
                            f"NE: {energy:.2f}\nfloor: {floor:.2f}" if not np.isnan(floor) else f"NE: {energy:.2f}"
                        )
                    ax.text(
                        x_idx,
                        y_max_auto + (y_range * 0.10),
                        badge_text,
                        ha="center",
                        va="bottom",
                        fontsize=9.5,
                        fontweight="bold",
                        bbox=dict(facecolor="#f0f2f5", edgecolor="#777777", boxstyle="round,pad=0.25", alpha=0.9),
                    )

        if ax.get_legend() is not None:
            ax.get_legend().remove()

    handles, labels = axes_flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, title="Data Source", bbox_to_anchor=(1.01, 0.5), loc="center left", borderaxespad=0)

    fig.suptitle(
        f"Stationary Gait Pathology Profile (Displacement < {min_travel:g}m)", fontsize=15, fontweight="bold", y=0.98
    )
    plt.tight_layout()
    save_path = out_dir / "stationary_pathology_overview_comparison.png"
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved Stationary Overview Dashboard to: {save_path}")


def plot_physical_realism_tracking(val_epochs, floating_gt, floating_gen, foot_disp_gt, foot_disp_gen, out_dir):
    """Generates a Matplotlib tracked history plot over all epochs."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(
        val_epochs, floating_gt, color="cornflowerblue", linestyle="--", linewidth=2.5, label="Ground Truth Baseline"
    )
    axes[0].plot(val_epochs, floating_gen, color="salmon", linestyle="-", linewidth=2.5, label="Generated Model")
    axes[0].set_title("Floating over Epochs", fontsize=13, fontweight="bold")
    axes[0].set_xlabel("Epoch", fontweight="bold")
    axes[0].set_ylabel("Mean Floating (m)", fontweight="bold")
    axes[0].legend()
    axes[0].grid(True, linestyle="--", alpha=0.6)

    axes[1].plot(
        val_epochs, foot_disp_gt, color="cornflowerblue", linestyle="--", linewidth=2.5, label="Ground Truth Baseline"
    )
    axes[1].plot(val_epochs, foot_disp_gen, color="salmon", linestyle="-", linewidth=2.5, label="Generated Model")
    axes[1].set_title("Foot Displacement (Skating) over Epochs", fontsize=13, fontweight="bold")
    axes[1].set_xlabel("Epoch", fontweight="bold")
    axes[1].set_ylabel("Mean Displacement (m)", fontweight="bold")
    axes[1].legend()
    axes[1].grid(True, linestyle="--", alpha=0.6)

    plt.tight_layout()
    tracking_path = Path(out_dir) / "physical_realism_tracking.png"
    plt.savefig(tracking_path, dpi=300)
    plt.close()

    return tracking_path


def plot_stationary_norm_energy_tracking(val_epochs, energy_hist, noise_floor_hist, out_dir):
    """Tracks the stationary normalized energy distance over eval epochs against its GT-vs-GT noise floor (dashed)."""
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(
        val_epochs,
        energy_hist,
        color="salmon",
        linestyle="-",
        linewidth=2.5,
        marker="o",
        label="Norm. energy distance (GT vs Generated)",
    )
    ax.plot(
        val_epochs,
        noise_floor_hist,
        color="cornflowerblue",
        linestyle="--",
        linewidth=2.5,
        label="Noise floor (GT vs GT halves)",
    )
    ax.set_title("Stationary Normalized Energy Distance over Epochs", fontsize=13, fontweight="bold")
    ax.set_xlabel("Epoch", fontweight="bold")
    ax.set_ylabel("Normalized Energy Distance (mean of 4 metrics)", fontweight="bold")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.6)

    plt.tight_layout()
    tracking_path = Path(out_dir) / "stationary_norm_energy_tracking.png"
    plt.savefig(tracking_path, dpi=300)
    plt.close()

    return tracking_path


def extract_joint_euler_1d(pose_seq, joint_idx, axis_idx=0):
    """Extracts unwrapped 1D Euler angles (in degrees) for a joint along a given axis."""
    joint_data = pose_seq[:, joint_idx]
    if joint_data.shape[-1] == 3:
        rot = Rotation.from_rotvec(joint_data)
    elif joint_data.shape[-1] == 6:
        x_raw = joint_data[:, :3]
        y_raw = joint_data[:, 3:6]
        x = x_raw / (np.linalg.norm(x_raw, axis=-1, keepdims=True) + 1e-8)
        z = np.cross(x, y_raw)
        z = z / (np.linalg.norm(z, axis=-1, keepdims=True) + 1e-8)
        y = np.cross(z, x)
        rmat = np.stack([x, y, z], axis=-1)
        rot = Rotation.from_matrix(rmat)
    else:
        raise ValueError(f"Unexpected joint vector dimension: {joint_data.shape[-1]}")

    euler_deg = rot.as_euler("xyz", degrees=True)
    unwrapped_rad = np.unwrap(np.radians(euler_deg[:, axis_idx]))
    return np.degrees(unwrapped_rad)


def plot_anchor_kinematics_1d_paper(gt_pose, gt_trans, gen_pose, gen_trans, prefix_len, out_path, seams=(), fps=30):
    """Thesis version of plot_anchor_kinematics_1d, for the printed figures.

    It has A4 text width, no title inside the figure (the caption names the anchor), time in seconds, the observed
    frames shaded and the autoregressive window boundaries dotted.
    """
    J = {"R_Hip": 2, "L_Hip": 1, "R_Knee": 5, "L_Knee": 4}
    signals = [(gt_trans[:, 2] - gt_trans[0, 2], gen_trans[:, 2] - gen_trans[0, 2], "forward\ndistance (m)")]
    for name, label in (
        ("R_Hip", "right hip\nflexion (deg)"),
        ("L_Hip", "left hip\nflexion (deg)"),
        ("R_Knee", "right knee\nflexion (deg)"),
        ("L_Knee", "left knee\nflexion (deg)"),
    ):
        signals.append(
            (extract_joint_euler_1d(gt_pose, J[name], 0), extract_joint_euler_1d(gen_pose, J[name], 0), label)
        )
    t = np.arange(gt_pose.shape[0]) / fps
    fig, axes = plt.subplots(len(signals), 1, figsize=(6.3, 6.6), sharex=True)
    for ax, (gt_sig, gen_sig, ylabel) in zip(axes, signals):
        ax.axvspan(0, prefix_len / fps, color="#d9d8d2", alpha=0.6, lw=0, label="observed frames")
        for s in seams:
            ax.axvline(s / fps, color="#898781", lw=0.7, ls=":")
        ax.plot(t, gt_sig, color="#1f1e1c", lw=1.4, label="real")
        ax.plot(t, gen_sig, color="#c8553d", lw=1.4, label="generated")
        ax.set_ylabel(ylabel, fontsize=8.5)
        ax.tick_params(labelsize=8)
        ax.grid(axis="y", color="#e1e0d9", lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    axes[-1].set_xlabel("time (s)", fontsize=9)
    axes[-1].set_xlim(0, t[-1])
    axes[0].legend(loc="upper left", fontsize=7.5, frameon=False, ncol=3)
    fig.tight_layout(h_pad=0.4)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)
    return out_path


def plot_anchor_kinematics_1d(
    gt_pose, gt_trans, gen_pose, gen_trans, prefix_len, sev_label, out_path, paper=False, seams=()
):
    """Generates a 5-panel stacked plot comparing GT and Generated 1D kinematics."""
    if paper:
        return plot_anchor_kinematics_1d_paper(gt_pose, gt_trans, gen_pose, gen_trans, prefix_len, out_path, seams)
    JOINTS_MAP = {
        "R_Hip": 2,
        "L_Hip": 1,
        "R_Knee": 5,
        "L_Knee": 4,
    }

    t_frames = np.arange(gt_pose.shape[0])

    gt_z = gt_trans[:, 2] - gt_trans[0, 2]
    gen_z = gen_trans[:, 2] - gen_trans[0, 2]

    signals = [
        (gt_z, gen_z, "Root Z Travel (m)", "Forward Travel (Z-axis)"),
        (
            extract_joint_euler_1d(gt_pose, JOINTS_MAP["R_Hip"], 0),
            extract_joint_euler_1d(gen_pose, JOINTS_MAP["R_Hip"], 0),
            "R_Hip Flexion (deg)",
            "Right Hip (X-Euler)",
        ),
        (
            extract_joint_euler_1d(gt_pose, JOINTS_MAP["L_Hip"], 0),
            extract_joint_euler_1d(gen_pose, JOINTS_MAP["L_Hip"], 0),
            "L_Hip Flexion (deg)",
            "Left Hip (X-Euler)",
        ),
        (
            extract_joint_euler_1d(gt_pose, JOINTS_MAP["R_Knee"], 0),
            extract_joint_euler_1d(gen_pose, JOINTS_MAP["R_Knee"], 0),
            "R_Knee Flexion (deg)",
            "Right Knee (X-Euler)",
        ),
        (
            extract_joint_euler_1d(gt_pose, JOINTS_MAP["L_Knee"], 0),
            extract_joint_euler_1d(gen_pose, JOINTS_MAP["L_Knee"], 0),
            "L_Knee Flexion (deg)",
            "Left Knee (X-Euler)",
        ),
    ]

    fig, axes = plt.subplots(5, 1, figsize=(13, 11), sharex=True)
    fig.suptitle(
        f"Kinematic 1D Profiles (GT vs. Generated) | Anchor: {sev_label}", fontsize=13, fontweight="bold", y=0.99
    )

    for ax, (gt_sig, gen_sig, ylabel, subtitle) in zip(axes, signals):
        ax.plot(t_frames, gt_sig, color="cornflowerblue", linewidth=2.0, label="Ground Truth")
        ax.plot(t_frames, gen_sig, color="salmon", linestyle="--", linewidth=2.0, label="Generated")
        ax.axvspan(0, prefix_len, color="gray", alpha=0.18, label="Prefix Horizon (15f)")
        ax.axvline(prefix_len, color="black", linestyle=":", linewidth=1.2)
        ax.set_ylabel(ylabel, fontsize=10, fontweight="bold")
        ax.set_title(subtitle, fontsize=10, loc="left", pad=4)
        ax.grid(True, linestyle="--", alpha=0.5)

    axes[-1].set_xlabel("Frame Index (30 FPS)", fontsize=11, fontweight="bold")
    axes[0].legend(loc="upper left", framealpha=0.85)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path
