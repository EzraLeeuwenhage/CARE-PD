"""
Prefix-Anchored Walking Strata Classifier, Purity Auditor & Prior Divergence Analyzer.

Subdivides 200-frame sequence slices into 6 canonical strata by auditing:
1. Prefix [:15] vs. Target [15:] velocity shifts (Initiation / Termination)
2. Hypokinetic locomotion (< 0.62 m/s -> Sustained_Shuffling)
3. Speed variability (CV >= 0.25), mid-walk freezing, and curvilinear paths (Tortuosity >= 1.10 -> Mixed_Oscillation)
4. Prefix Prior Extrapolation MSE (quantifying how well a 15-frame constant-velocity prior predicts the target path)
"""

from __future__ import annotations

import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from thesis.src.dataloader import FullSequenceSMPLDataset, normalize_clip_key
from thesis.src.utils.pipeline_utils import load_config
from thesis.src.generate_prior import generate_normalized_motion_prior


CONFIG_PATH = "thesis/configs/spatiotemporal_3d.yaml"
DATA_PATH = Path("thesis/data/raw/PD-GaM/3D_SMPL/PD-GaM_3D_SMPL_rot_trans_canonical.npz")
OUT_JSON = Path("thesis/data/metadata/walking_strata_labels.json")
BACKUP_JSON = Path("thesis/data/metadata/walking_strata_labels_backup.json")
OUT_PLOT = Path("thesis/visualizations/01_analyses/strata_prefix_prior_audit.png")

# Kinematic & Clinical Thresholds
V_STAT = 0.131         # Standing / postural sway ceiling (m/s)
V_SHUFFLE_MAX = 0.620  # Hypokinetic / cautious shuffling ceiling (m/s, from K-Means C4)
PREFIX_LEN = 15        # Conditioning prefix frames (0.5s at 30 FPS)
MAX_LEN = 200          # Model sequence canvas (frames)
FPS = 30
SMOOTH_WINDOW = 15     # 0.5s smoothing window (matches prefix horizon)


def get_edge_padded_smoothed_velocity(trans: np.ndarray, window_size: int = 15, fps: int = 30) -> tuple[np.ndarray, np.ndarray]:
    """Computes instantaneous and edge-padded moving-average planar speed (avoids zero-padding artifacts)."""
    T = trans.shape[0]
    if T < 2:
        zeros = np.zeros(T)
        return zeros, zeros

    dx = np.diff(trans[:, 0])
    dz = np.diff(trans[:, 2])
    v_inst = np.sqrt(dx**2 + dz**2) * fps
    v_inst = np.pad(v_inst, (0, 1), mode="edge")

    w = min(window_size, T)
    pad_left = w // 2
    pad_right = w - 1 - pad_left
    v_padded = np.pad(v_inst, (pad_left, pad_right), mode="edge")
    kernel = np.ones(w) / w
    v_smooth = np.convolve(v_padded, kernel, mode="valid")
    return v_inst, v_smooth


def compute_prefix_prior_divergence(
    pose_slice: np.ndarray,
    trans_slice: np.ndarray,
    normalizer,
    prefix_len: int = 15,
    prior_noise_scale: float = 1.0,
    num_mc_samples: int = 16,
    seed: int = 42,
) -> dict:
    """Evaluates prior divergence using generate_normalized_motion_prior under
    normalize=True and root_representation='velocity', reconstructing physical
    trajectories via denormalization + cumsum to match model evaluation.
    """
    T = trans_slice.shape[0]
    if T <= prefix_len:
        return {"prior_trans_mse": 0.0, "endpoint_error_m": 0.0, "heading_dev_deg": 0.0}

    target_frames = T - prefix_len

    # 1. Convert physical trans_slice to velocity representation (matching BaseSMPLDataset)
    vel_slice = np.zeros_like(trans_slice)
    vel_slice[1:] = trans_slice[1:] - trans_slice[:-1]

    # 2. Normalize prefix pose and velocity using the dataset's MotionNormalizer
    norm_pose_prefix = normalizer.normalize_pose(pose_slice[:prefix_len])
    norm_vel_prefix = normalizer.normalize_trans(vel_slice[:prefix_len])

    # Expand to (num_mc_samples, prefix_len, ...) to average over stochastic prior draws
    prefix_p_t = torch.tensor(norm_pose_prefix, dtype=torch.float32).unsqueeze(0).repeat(num_mc_samples, 1, 1, 1)
    prefix_v_t = torch.tensor(norm_vel_prefix, dtype=torch.float32).unsqueeze(0).repeat(num_mc_samples, 1, 1)

    gen = torch.Generator().manual_seed(seed)
    priors = generate_normalized_motion_prior(
        prefix_p_t,
        prefix_v_t,
        num_frames=target_frames,
        prior_noise_scale=prior_noise_scale,
        generator=gen,
    )

    # 3. Combine normalized prefix velocity and generated prior target velocity
    full_norm_vel = torch.cat([prefix_v_t, priors["trans"]], dim=1)  # (K, T, 3)

    # 4. Denormalize back to physical velocity and integrate via cumsum (matching _run_oneshot_inference)
    phys_vel = normalizer.denormalize_trans(full_norm_vel)
    root_pos_0 = torch.tensor(trans_slice[0], dtype=torch.float32).view(1, 1, 3)
    prior_phys_trans = torch.cumsum(phys_vel, dim=1) + root_pos_0  # (K, T, 3)

    # 5. Slice target horizon [prefix_len:T] and compute MSE & Endpoint Error against GT
    prior_target = prior_phys_trans[:, prefix_len:, :].numpy()  # (K, T - prefix_len, 3)
    gt_target = trans_slice[prefix_len:][None, :, :]            # (1, T - prefix_len, 3)

    prior_mse = float(np.mean((gt_target - prior_target) ** 2))
    endpoint_err = float(np.mean(np.linalg.norm(gt_target[:, -1, [0, 2]] - prior_target[:, -1, [0, 2]], axis=-1)))

    # 6. Planar heading deviation between prefix drift and net target displacement
    pref_2d = trans_slice[prefix_len - 1, [0, 2]] - trans_slice[0, [0, 2]]
    targ_2d = trans_slice[-1, [0, 2]] - trans_slice[prefix_len - 1, [0, 2]]
    norm_p = float(np.linalg.norm(pref_2d))
    norm_t = float(np.linalg.norm(targ_2d))

    if norm_p > 0.05 and norm_t > 0.20:
        cos_ang = np.clip(np.dot(pref_2d, targ_2d) / (norm_p * norm_t), -1.0, 1.0)
        heading_deg = float(np.degrees(np.arccos(cos_ang)))
    else:
        heading_deg = 0.0

    return {
        "prior_trans_mse": prior_mse,
        "endpoint_error_m": endpoint_err,
        "heading_dev_deg": heading_deg,
    }


def find_longest_run(condition_mask: np.ndarray) -> int:
    """Returns the maximum consecutive True frames in a boolean array."""
    max_run, curr_run = 0, 0
    for val in condition_mask:
        if val:
            curr_run += 1
            max_run = max(max_run, curr_run)
        else:
            curr_run = 0
    return max_run


def classify_sequence_slice(
    pose_slice: np.ndarray,
    trans_slice: np.ndarray,
    normalizer,
    prefix_len: int = 15,
    prior_noise_scale: float = 1.0,
) -> tuple[str, dict]:
    """Classifies a <=200 frame trajectory slice into one of 6 strata using prefix-vs-target kinematics."""
    T = trans_slice.shape[0]
    v_inst, v_smooth = get_edge_padded_smoothed_velocity(trans_slice, window_size=SMOOTH_WINDOW, fps=FPS)
    prior_metrics = compute_prefix_prior_divergence(
        pose_slice, trans_slice, normalizer, prefix_len=prefix_len, prior_noise_scale=prior_noise_scale
    )

    # Path geometry
    path_len = float(np.sum(v_inst) / FPS)
    net_disp = float(np.linalg.norm(trans_slice[-1, [0, 2]] - trans_slice[0, [0, 2]]))
    tortuosity = float(min(path_len / (net_disp + 1e-6), 5.0)) if net_disp >= 0.30 else 1.0

    mean_v = float(np.mean(v_smooth))
    std_v = float(np.std(v_smooth))
    cv_v = float(std_v / (mean_v + 1e-6))

    # Prefix [0:15], Early [0:30], Target [15:], and Terminal [-30:] kinematics
    p_len = min(prefix_len, T)
    w_edge = min(30, max(10, T // 4))
    prefix_v = float(np.mean(v_inst[:p_len]))
    early_v = float(np.mean(v_smooth[:w_edge]))
    tail_v = float(np.mean(v_smooth[-w_edge:]))
    target_v_smooth = v_smooth[p_len:] if T > p_len else v_smooth
    peak_target_v = float(np.percentile(target_v_smooth, 90)) if len(target_v_smooth) > 0 else mean_v

    # Linear acceleration slope across slice (m/s^2)
    time_axis = np.arange(T) / FPS
    slope = float(np.polyfit(time_axis, v_smooth, deg=1)[0]) if T > 10 else 0.0

    # Fractions
    frac_stat = float(np.mean(v_smooth < V_STAT))
    frac_hypo = float(np.mean((v_smooth >= V_STAT) & (v_smooth < V_SHUFFLE_MAX)))

    # Mid-sequence motor block / freeze detection
    mid_v = v_smooth[w_edge:-w_edge] if T > 2 * w_edge else np.array([])
    mid_freeze_run = find_longest_run(mid_v < max(V_STAT * 1.5, 0.45 * mean_v)) if len(mid_v) > 0 else 0

    stats = {
        "frames": T,
        "net_disp": net_disp,
        "mean_v": mean_v,
        "prefix_v": prefix_v,
        "tail_v": tail_v,
        "delta_v_init": peak_target_v - prefix_v,
        "delta_v_term": tail_v - max(prefix_v, early_v),
        "slope": slope,
        "cv_v": cv_v,
        "tortuosity": tortuosity,
        **prior_metrics,
    }

    # 1. Strictly Stationary: Minimal travel and predominantly standing
    if net_disp < 0.50 and (frac_stat >= 0.70 or mean_v < 0.15):
        return "Strictly_Stationary", stats

    # 2. Low-Displacement In-Place Motion (< 0.50m travel, active limb/root movement)
    if net_disp < 0.50:
        if cv_v >= 0.35:
            return "Mixed_Oscillation", stats
        return "Sustained_Shuffling", stats

    # 3. Gait Initiation: Stationary/slow prefix that accelerates significantly into target
    is_slow_start = (prefix_v < 0.45 or early_v < 0.45)
    has_strong_surge = (peak_target_v - prefix_v >= 0.45) or (peak_target_v - early_v >= 0.40)
    is_ramping_walk = (prefix_v < 0.85 and (peak_target_v - prefix_v >= 0.55) and slope >= 0.14)
    if (is_slow_start and has_strong_surge and peak_target_v >= 0.45) or is_ramping_walk:
        return "Gait_Initiation", stats

    # 4. Gait Termination: Mobile start that decelerates to a stop or strong slowdown at end
    entry_ref_v = max(prefix_v, early_v)
    stops_at_end = (entry_ref_v >= 0.40 and tail_v < 0.35)
    strong_decel = (entry_ref_v >= 0.65 and (entry_ref_v - tail_v >= 0.50) and slope <= -0.12 and tail_v < 0.65 * entry_ref_v)
    if stops_at_end or strong_decel:
        return "Gait_Termination", stats

    # 5. Sustained Shuffling / Cautious Hypokinesia: Persistent slow gait (< 0.62 m/s)
    if mean_v < V_SHUFFLE_MAX and (frac_stat + frac_hypo >= 0.60):
        return "Sustained_Shuffling", stats

    # 6. Mixed Oscillation: Mid-walk freezing, high speed variability, or curvilinear turning
    if mid_freeze_run >= 15 or cv_v >= 0.25 or tortuosity >= 1.12 or prior_metrics["heading_dev_deg"] >= 25.0:
        return "Mixed_Oscillation", stats

    # 7. Pure Steady Mobile: Clean, straight, constant-speed locomotion
    return "Steady_Mobile", stats


def plot_audit_dashboard(df: pd.DataFrame, out_path: Path):
    """Renders a 2x2 diagnostic dashboard of counts, speeds, prior divergence, and trajectory space."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(16, 11))

    strata_order = [
        "Steady_Mobile",
        "Mixed_Oscillation",
        "Gait_Initiation",
        "Sustained_Shuffling",
        "Gait_Termination",
        "Strictly_Stationary",
    ]
    palette = {
        "Steady_Mobile": "#59a14f",
        "Mixed_Oscillation": "#b07aa1",
        "Gait_Initiation": "#4e79a7",
        "Sustained_Shuffling": "#edc948",
        "Gait_Termination": "#f28e2b",
        "Strictly_Stationary": "#e15759",
    }

    # Panel 1: Sequence Counts
    counts = df["stratum"].value_counts()
    vals = [counts.get(s, 0) for s in strata_order]
    cols = [palette[s] for s in strata_order]
    bars = axes[0, 0].bar(strata_order, vals, color=cols, edgecolor="black", alpha=0.85)
    axes[0, 0].set_title("Updated Walking Strata Counts (200f Slices)", fontsize=12, fontweight="bold")
    axes[0, 0].set_ylabel("Number of Sequences")
    axes[0, 0].tick_params(axis="x", rotation=22)
    axes[0, 0].grid(axis="y", linestyle="--", alpha=0.5)
    for b in bars:
        h = b.get_height()
        pct = (h / len(df)) * 100
        axes[0, 0].text(b.get_x() + b.get_width() / 2, h + 12, f"{int(h)}\n({pct:.1f}%)", ha="center", fontsize=9, fontweight="bold")
    axes[0, 0].set_ylim(0, max(vals) * 1.18)

    # Panel 2: Prefix Prior Divergence MSE (Log Scale)
    box_mse = [df[df["stratum"] == s]["prior_trans_mse"].to_numpy() for s in strata_order]
    bp1 = axes[0, 1].boxplot(box_mse, labels=strata_order, patch_artist=True, showfliers=False)
    for patch, c in zip(bp1["boxes"], cols):
        patch.set_facecolor(c)
        patch.set_alpha(0.75)
    axes[0, 1].set_yscale("log")
    axes[0, 1].set_title("Prefix Prior Divergence: MSE(x0_extrap, x1_target) [Log Scale]", fontsize=12, fontweight="bold")
    axes[0, 1].set_ylabel("Translation Prior MSE (m²)")
    axes[0, 1].tick_params(axis="x", rotation=22)
    axes[0, 1].grid(axis="y", linestyle="--", alpha=0.5)

    # Panel 3: Prefix Speed vs. Peak Target Speed (Initiation / Termination Separation)
    for s in strata_order:
        sub = df[df["stratum"] == s]
        alpha = 0.25 if s == "Steady_Mobile" else 0.85
        size = 20 if s == "Steady_Mobile" else 45
        axes[1, 0].scatter(sub["prefix_v"], sub["mean_v"], label=f"{s} ({len(sub)})", color=palette[s], alpha=alpha, s=size)
    axes[1, 0].plot([0, 2.0], [0, 2.0], "k--", alpha=0.5, label="v_prefix == v_mean")
    axes[1, 0].set_title("Prefix Speed (15f) vs. Sequence Mean Speed", fontsize=12, fontweight="bold")
    axes[1, 0].set_xlabel("15-Frame Prefix Speed (m/s)")
    axes[1, 0].set_ylabel("Full 200f Slice Mean Speed (m/s)")
    axes[1, 0].legend(loc="upper left", fontsize=8.5, framealpha=0.9)
    axes[1, 0].grid(True, linestyle="--", alpha=0.5)

    # Panel 4: Speed Variability (CV) vs. Acceleration Slope
    for s in strata_order:
        sub = df[df["stratum"] == s]
        alpha = 0.20 if s == "Steady_Mobile" else 0.85
        size = 20 if s == "Steady_Mobile" else 45
        axes[1, 1].scatter(sub["slope"], np.clip(sub["cv_v"], 0, 1.5), label=s, color=palette[s], alpha=alpha, s=size)
    axes[1, 1].axvline(0.0, color="black", linestyle="--", alpha=0.4)
    axes[1, 1].axhline(0.25, color="red", linestyle="--", alpha=0.5, label="CV Purity Bound (0.25)")
    axes[1, 1].set_title("Acceleration Slope vs. Velocity CV (Purity Separation)", fontsize=12, fontweight="bold")
    axes[1, 1].set_xlabel("Acceleration Slope (m/s²)")
    axes[1, 1].set_ylabel("Velocity Coefficient of Variation (CV)")
    axes[1, 1].legend(loc="upper right", fontsize=8.5, framealpha=0.9)
    axes[1, 1].grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Saved diagnostic plot to: {out_path.resolve()}")


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found at {DATA_PATH}")

    if OUT_JSON.exists():
        shutil.copyfile(OUT_JSON, BACKUP_JSON)
        print(f"Backed up existing labels to: {BACKUP_JSON.resolve()}")

    cfg = load_config(CONFIG_PATH)
    cfg["data"]["normalize"] = True
    cfg["data"]["root_representation"] = "velocity"
    cfg["model"]["generation_mode"] = "one_shot"
    cfg["windowing"]["max_sequence_len"] = MAX_LEN

    prior_noise_scale = cfg["training"].get("prior_noise_scale", 1.0)

    dataset = FullSequenceSMPLDataset(cfg, mode="all")
    normalizer = dataset.normalizer

    strata_map = {}
    records = []

    for key in dataset.valid_keys:
        base_key = normalize_clip_key(key)
        raw_pose = dataset.pose_data[key]
        raw_trans = dataset.trans_data[key]
        num_frames = raw_trans.shape[0]
        sev = dataset.key_to_severity.get(base_key, 0)

        # Check terminal 200 frames first on long walks so stopping trials aren't truncated at entry
        chosen_mode = None
        chosen_stats = None
        if num_frames > MAX_LEN:
            tail_pose = raw_pose[-MAX_LEN:]
            tail_trans = raw_trans[-MAX_LEN:]
            tail_mode, tail_stats = classify_sequence_slice(
                tail_pose, tail_trans, normalizer, prefix_len=PREFIX_LEN, prior_noise_scale=prior_noise_scale
            )
            if tail_mode == "Gait_Termination":
                chosen_mode, chosen_stats = tail_mode, tail_stats

        if chosen_mode is None:
            entry_pose = raw_pose[:MAX_LEN]
            entry_trans = raw_trans[:MAX_LEN]
            chosen_mode, chosen_stats = classify_sequence_slice(
                entry_pose, entry_trans, normalizer, prefix_len=PREFIX_LEN, prior_noise_scale=prior_noise_scale
            )

        strata_map[base_key] = chosen_mode
        records.append({
            "key": base_key,
            "stratum": chosen_mode,
            "severity": sev,
            **chosen_stats,
        })

    df = pd.DataFrame(records)

    # Save updated strata labels
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump(strata_map, f, indent=2)

    # Print Prior Divergence & Substrata Summary Table
    print("\n" + "=" * 105)
    print("WALKING STRATA PURITY & PREFIX PRIOR DIVERGENCE REPORT (200f Slices, Prefix=15f)")
    print("=" * 105)
    hdr = (
        f"{'Walking Stratum':<24} | {'Count (%)':<14} | {'Mean Speed':<11} | "
        f"{'Prefix->Targ Δv':<15} | {'Prior MSE (m²)':<14} | {'End Err (m)':<11} | {'Rec. Oversample'}"
    )
    print(hdr)
    print("-" * len(hdr))

    total = len(df)
    steady_cnt = int((df["stratum"] == "Steady_Mobile").sum())

    for stratum, grp in df.groupby("stratum"):
        cnt = len(grp)
        pct = (cnt / total) * 100
        m_v = grp["mean_v"].mean()
        dv = grp["delta_v_init"].mean() if stratum == "Gait_Initiation" else (
            grp["delta_v_term"].mean() if stratum == "Gait_Termination" else (grp["mean_v"] - grp["prefix_v"]).mean()
        )
        p_mse = grp["prior_trans_mse"].median()
        end_err = grp["endpoint_error_m"].median()

        # Recommend oversampling factor to reach ~10-15% representation relative to Steady_Mobile
        rec_mult = 1 if stratum == "Steady_Mobile" else max(2, min(10, int(round((steady_cnt * 0.12) / max(cnt, 1)))))

        print(
            f"{stratum:<24} | {cnt:>4} ({pct:>5.1f}%) | {m_v:>7.2f} m/s | "
            f"{dv:>+10.2f} m/s   | {p_mse:>12.4f}  | {end_err:>8.2f} m  |   x{rec_mult}"
        )
    print("=" * 105)

    # Also show Steady_Mobile breakdown by Severity Class
    df_steady = df[df["stratum"] == "Steady_Mobile"]
    print("\nSTEADY_MOBILE SUB-BREAKDOWN BY CLINICAL SEVERITY:")
    print("-" * 75)
    for sev, grp in df_steady.groupby("severity"):
        print(
            f"  * Steady_Mobile_sev_{sev}  | Count: {len(grp):>4} | "
            f"Speed: {grp['mean_v'].mean():.2f} ± {grp['mean_v'].std():.2f} m/s | "
            f"Prior MSE: {grp['prior_trans_mse'].median():.4f} m²"
        )
    print("-" * 75)
    print(f"\nUpdated strata labels saved to: {OUT_JSON.resolve()}")

    plot_audit_dashboard(df, OUT_PLOT)


if __name__ == "__main__":
    main()