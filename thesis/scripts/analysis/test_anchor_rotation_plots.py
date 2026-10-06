"""
Extracts 1D sagittal flexion/extension Euler angles (X-axis) for knees and hips,
alongside root forward translation (Z-axis), for 5 stratified Ground Truth anchors:
- Class 0 (Mobile: travel >= 0.5m)
- Class 1 (Mobile: travel >= 0.5m)
- Class 2 (Mobile: travel >= 0.5m)
- Class 3 (Mobile: travel >= 0.5m)
- Stationary (travel < 0.5m)
"""

from collections import defaultdict
from pathlib import Path
import random
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.transform import Rotation
import torch

from thesis.src.dataloader import FullSequenceSMPLDataset
from thesis.src.utils.pipeline_utils import load_config

# Canonical SMPL joint indices
JOINTS_MAP = {
    "R_Hip": 2,
    "L_Hip": 1,
    "R_Knee": 5,
    "L_Knee": 4,
}


def extract_joint_euler_1d(
    pose_seq: np.ndarray, joint_idx: int, axis_idx: int = 0
) -> np.ndarray:
    """Extracts an unwrapped 1D Euler angle trajectory (in degrees) for a target joint.

    Args:
        pose_seq: Array of shape [T, J, 3] (axis-angle) or [T, J, 6] (continuous
          6D).
        joint_idx: Index of the joint in SMPL skeleton (e.g., 4 for L_Knee).
        axis_idx: 0 for X (sagittal flexion), 1 for Y, 2 for Z.

    Returns:
        1D array of shape [T] containing continuous Euler angles in degrees.
    """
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
        raise ValueError(
            f"Unexpected joint vector dimension: {joint_data.shape[-1]}"
        )

    # Intrinsic 'xyz' Euler decomposition
    euler_deg = rot.as_euler("xyz", degrees=True)

    # Unwrap angles to prevent artificial +/- 180-degree jumps
    unwrapped_rad = np.unwrap(np.radians(euler_deg[:, axis_idx]))
    return np.degrees(unwrapped_rad)


def sample_5_anchors(
    dataset: FullSequenceSMPLDataset, seed: int = 42
) -> dict[str, dict]:
    """Samples exactly 5 stratified anchors from the dataset:

    - 4 Mobile sequences (one per class, displacement >= 0.5m)
    - 1 Stationary sequence (displacement < 0.5m)
    """
    rng = random.Random(seed)
    mobile_candidates = defaultdict(list)
    stationary_candidates = []

    for idx in range(len(dataset)):
        item = dataset[idx]
        seq_len = int(item["seq_len"])
        trans = (
            item["trans"][:seq_len].numpy()
            if torch.is_tensor(item["trans"])
            else item["trans"][:seq_len]
        )
        pose = (
            item["pose"][:seq_len].numpy()
            if torch.is_tensor(item["pose"])
            else item["pose"][:seq_len]
        )
        sev = (
            int(item["severity"])
            if torch.is_tensor(item["severity"])
            else int(item["severity"])
        )
        key = item["key"]

        # Calculate Euclidean displacement over the sequence
        disp = float(np.linalg.norm(trans[-1] - trans[0]))

        seq_dict = {
            "key": key,
            "pose": pose,
            "trans": trans,
            "seq_len": seq_len,
            "severity": sev,
            "displacement": disp,
        }

        if disp >= 0.5:
            mobile_candidates[sev].append(seq_dict)
        else:
            stationary_candidates.append(seq_dict)

    anchors = {}

    # Sample mobile anchors for classes 0, 1, 2, 3
    for c in [0, 1, 2, 3]:
        c_list = mobile_candidates.get(c, [])
        if not c_list:
            raise RuntimeError(
                f"No mobile sequences (disp >= 0.5m) found for Class {c}."
            )
        chosen = rng.choice(c_list)
        anchors[f"Class_{c}"] = chosen

    # Sample stationary anchor
    if not stationary_candidates:
        raise RuntimeError(
            "No stationary sequences (disp < 0.5m) found in dataset."
        )
    chosen_stat = rng.choice(stationary_candidates)
    anchors["Stationary"] = chosen_stat

    return anchors


def plot_anchor_signals(
    anchors: dict[str, dict], output_dir: Path, prefix_len: int = 15
):
    """Renders 5-row stacked 1D kinematic profiles for each anchor."""
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")

    for anchor_label, data in anchors.items():
        pose = data["pose"]
        trans = data["trans"]
        t_frames = np.arange(data["seq_len"])

        # Signals to display
        z_trans_rel = trans[:, 2] - trans[0, 2]  # Relative forward travel (m)
        r_hip_x = extract_joint_euler_1d(pose, JOINTS_MAP["R_Hip"], axis_idx=0)
        l_hip_x = extract_joint_euler_1d(pose, JOINTS_MAP["L_Hip"], axis_idx=0)
        r_knee_x = extract_joint_euler_1d(pose, JOINTS_MAP["R_Knee"], axis_idx=0)
        l_knee_x = extract_joint_euler_1d(pose, JOINTS_MAP["L_Knee"], axis_idx=0)

        fig, axes = plt.subplots(5, 1, figsize=(13, 11), sharex=True)

        rows = [
            (z_trans_rel, "Root Z Travel (m)", "Forward Travel", "#1f77b4"),
            (r_hip_x, "R_Hip Flexion (deg)", "Right Hip (X-Euler)", "#2ca02c"),
            (l_hip_x, "L_Hip Flexion (deg)", "Left Hip (X-Euler)", "#3ca02c"),
            (r_knee_x, "R_Knee Flexion (deg)", "Right Knee (X-Euler)", "#d62728"),
            (l_knee_x, "L_Knee Flexion (deg)", "Left Knee (X-Euler)", "#e6550d"),
        ]

        title_str = (
            f"Ground Truth Kinematic Profile | {anchor_label}\n"
            f"Key: {data['key']} | Frames: {data['seq_len']} | "
            f"Net Displacement: {data['displacement']:.2f}m | Severity: {data['severity']}"
        )
        fig.suptitle(title_str, fontsize=13, fontweight="bold", y=0.99)

        for ax, (signal, ylabel, subtitle, color) in zip(axes, rows):
            ax.plot(t_frames, signal, color=color, linewidth=2.0, label="Ground Truth")
            ax.set_ylabel(ylabel, fontsize=10, fontweight="bold")
            ax.set_title(subtitle, fontsize=10, loc="left", pad=4)
            ax.grid(True, linestyle="--", alpha=0.5)

            # Highlight prefix horizon (15 frames)
            ax.axvspan(
                0,
                prefix_len,
                color="gray",
                alpha=0.18,
                label="Prefix Horizon (15f)",
            )
            ax.axvline(prefix_len, color="black", linestyle=":", linewidth=1.2)

        axes[-1].set_xlabel("Frame Index (30 FPS)", fontsize=11, fontweight="bold")
        axes[0].legend(loc="upper left", framealpha=0.85)

        plt.tight_layout()
        save_path = output_dir / f"gt_kinematics_{anchor_label.lower()}.png"
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved: {save_path}")


def main():
    cfg = load_config("thesis/configs/spatiotemporal_3d.yaml")
    out_dir = Path(cfg["paths"]["output_dir"]).parent.parent.parent/ "visualizations" \
        / "01_analyses" / "gt_kinematics_verification"

    print("Loading FullSequence dataset to sample anchors...")
    dataset = FullSequenceSMPLDataset(cfg, mode="train")

    print("Sampling 5 stratified anchors (4 mobile, 1 stationary)...")
    anchors = sample_5_anchors(dataset, seed=42)

    for name, a in anchors.items():
        print(
            f"  -> {name:<11} | Key: {a['key']} | Travel: {a['displacement']:.2f}m | Frames: {a['seq_len']}"
        )

    print("\nRendering 1D signal plots...")
    prefix_length = cfg["windowing"].get("prefix_length", 15)
    plot_anchor_signals(anchors, output_dir=out_dir, prefix_len=prefix_length)
    print(f"\nAll plots generated in: {out_dir}")


if __name__ == "__main__":
    main()