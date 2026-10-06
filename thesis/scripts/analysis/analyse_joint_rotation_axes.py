"""
Calculates the rotational variance across Euler axes (X, Y, Z) for key
locomotor joints across walking sequences in the dataset to empirically
determine primary anatomical axes of motion.
"""

from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation


DATA_PATH = Path("thesis/data/raw/PD-GaM/3D_SMPL/PD-GaM_3D_SMPL_rot_trans_canonical.npz")

TARGET_JOINTS = {
    "Pelvis": 0,
    "L_Hip": 1,
    "R_Hip": 2,
    "L_Knee": 4,
    "R_Knee": 5,
    "L_Ankle": 7,
    "R_Ankle": 8,
}


def analyze_joint_axes(data_path: Path, min_z_travel: float = 0.5):
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found at {data_path}")

    with np.load(data_path, allow_pickle=True) as npz:
        keys = [k for k in npz.files if not k.endswith("_trans")]
        
        # Accumulators for variance per joint across mobile walking sequences
        joint_variances = {name: [] for name in TARGET_JOINTS}
        valid_seq_count = 0

        for key in keys:
            trans_key = f"{key}_trans"
            if trans_key not in npz.files:
                continue

            trans = npz[trans_key]
            # Filter strictly for walking sequences
            z_travel = abs(trans[-1, 2] - trans[0, 2])
            if z_travel < min_z_travel:
                continue

            valid_seq_count += 1
            pose = npz[key]  # Expected: [T, 24, 3] or [T, 24, 6]

            for joint_name, j_idx in TARGET_JOINTS.items():
                joint_data = pose[:, j_idx]

                if joint_data.shape[-1] == 3:
                    # 3D Axis-Angle / Rotvec representation
                    rot = Rotation.from_rotvec(joint_data)
                elif joint_data.shape[-1] == 6:
                    # 6D Continuous representation -> 3x3 matrix
                    x_raw = joint_data[:, :3]
                    y_raw = joint_data[:, 3:6]
                    x = x_raw / np.linalg.norm(x_raw, axis=-1, keepdims=True)
                    z = np.cross(x, y_raw)
                    z = z / np.linalg.norm(z, axis=-1, keepdims=True)
                    y = np.cross(z, x)
                    rmat = np.stack([x, y, z], axis=-1)
                    rot = Rotation.from_matrix(rmat)
                else:
                    raise ValueError(f"Unexpected joint vector dimension: {joint_data.shape[-1]}")

                # Convert to Euler angles in degrees (standard intrinsic 'xyz')
                euler_deg = rot.as_euler("xyz", degrees=True)

                # Unwrap angles in radians before computing variance to avoid ±180° boundary jumps
                euler_unwrapped = np.degrees(np.unwrap(np.radians(euler_deg), axis=0))

                var_xyz = np.var(euler_unwrapped, axis=0)  # [var_x, var_y, var_z]
                joint_variances[joint_name].append(var_xyz)

    print(f"\nAnalyzed {valid_seq_count} walking sequences (Z-travel >= {min_z_travel}m):")
    print(f"{'Joint':<10} | {'Std X (deg)':<12} | {'Std Y (deg)':<12} | {'Std Z (deg)':<12} | {'% Var (X / Y / Z)':<20} | Dominant")
    print("-" * 85)

    dominant_axes = {}
    for joint_name, var_list in joint_variances.items():
        mean_var = np.mean(var_list, axis=0)
        std_xyz = np.sqrt(mean_var)
        total_var = mean_var.sum() + 1e-8
        var_pct = (mean_var / total_var) * 100

        axes = ["X", "Y", "Z"]
        dominant = axes[int(np.argmax(mean_var))]
        dominant_axes[joint_name] = dominant

        pct_str = f"{var_pct[0]:.1f}% / {var_pct[1]:.1f}% / {var_pct[2]:.1f}%"
        print(f"{joint_name:<10} | {std_xyz[0]:<12.2f} | {std_xyz[1]:<12.2f} | {std_xyz[2]:<12.2f} | {pct_str:<20} | Axis {dominant}")

    print("-" * 85)
    return dominant_axes


if __name__ == "__main__":
    analyze_joint_axes(DATA_PATH)