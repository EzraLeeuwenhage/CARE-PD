"""
Prefix-Anchored Walking Strata Classifier, Purity Auditor & Prior Comparison Analyzer.

Evaluates and compares:
1. Old Prior: Constant-momentum extrapolation (generate_normalized_motion_prior)
2. New Prior: Terminal velocity + damped acceleration (test_new_prior)
Under split normalization (normalize_pose vs normalize_trans) across 60f or 200f horizons.
"""

from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch

from thesis.src.dataloader import FullSequenceSMPLDataset, normalize_clip_key
from thesis.src.generate_prior import generate_normalized_motion_prior, test_new_prior
from thesis.src.utils.pipeline_utils import load_config

CONFIG_PATH = "thesis/configs/spatiotemporal_3d.yaml"
DATA_PATH = Path("thesis/data/raw/PD-GaM/3D_SMPL/PD-GaM_3D_SMPL_rot_trans_canonical.npz")

V_STAT = 0.131         # Standing / postural sway ceiling (m/s)
V_SHUFFLE_MAX = 0.620  # Hypokinetic / cautious shuffling ceiling (m/s)
PREFIX_LEN = 15        # Conditioning prefix frames (0.5s at 30 FPS)
FPS = 30
SMOOTH_WINDOW = 15     # 0.5s smoothing window


def get_edge_padded_smoothed_velocity(trans: np.ndarray, window_size: int = 15, fps: int = 30) -> tuple[np.ndarray, np.ndarray]:
    """Computes instantaneous and edge-padded moving-average planar speed."""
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
    normalize_pose: bool = False,
    normalize_trans: bool = True,
    prefix_len: int = 15,
    prior_noise_scale: float = 1.0,
    num_mc_samples: int = 16,
    seed: int = 42,
) -> dict:
    """Evaluates and compares both Old and New prior generators under the split-normalization setup."""
    T = trans_slice.shape[0]
    if T <= prefix_len:
        return {
            "prior_trans_mse_old": 0.0,
            "endpoint_error_m_old": 0.0,
            "prior_trans_mse_new": 0.0,
            "endpoint_error_m_new": 0.0,
            "prior_trans_mse": 0.0,
            "endpoint_error_m": 0.0,
            "heading_dev_deg": 0.0,
        }

    target_frames = T - prefix_len

    # 1. Physical translation to velocity representation
    vel_slice = np.zeros_like(trans_slice)
    vel_slice[1:] = trans_slice[1:] - trans_slice[:-1]

    # 2. Apply split normalization to prefix frames
    if normalize_pose and normalizer is not None:
        norm_pose_prefix = normalizer.normalize_pose(pose_slice[:prefix_len])
    else:
        norm_pose_prefix = pose_slice[:prefix_len]

    if normalize_trans and normalizer is not None:
        norm_vel_prefix = normalizer.normalize_trans(vel_slice[:prefix_len])
    else:
        norm_vel_prefix = vel_slice[:prefix_len]

    prefix_p_t = torch.tensor(norm_pose_prefix, dtype=torch.float32).unsqueeze(0).repeat(num_mc_samples, 1, 1, 1)
    prefix_v_t = torch.tensor(norm_vel_prefix, dtype=torch.float32).unsqueeze(0).repeat(num_mc_samples, 1, 1)

    # 3. Sample Old Prior (Constant Momentum + Clamped Noise)
    gen_old = torch.Generator().manual_seed(seed)
    priors_old = generate_normalized_motion_prior(
        prefix_p_t, prefix_v_t, num_frames=target_frames,
        prior_noise_scale=prior_noise_scale, generator=gen_old
    )

    # 4. Sample New Prior (Terminal Velocity + Damped Acceleration + Adaptive Noise Floor)
    gen_new = torch.Generator().manual_seed(seed)
    priors_new = test_new_prior(
        prefix_p_t, prefix_v_t, num_frames=target_frames,
        prior_noise_scale=prior_noise_scale, generator=gen_new
    )

    full_vel_old = torch.cat([prefix_v_t, priors_old["trans"]], dim=1)
    full_vel_new = torch.cat([prefix_v_t, priors_new["trans"]], dim=1)

    # 5. Denormalize and integrate to physical space via cumsum
    if normalize_trans and normalizer is not None:
        phys_vel_old = normalizer.denormalize_trans(full_vel_old)
        phys_vel_new = normalizer.denormalize_trans(full_vel_new)
    else:
        phys_vel_old = full_vel_old
        phys_vel_new = full_vel_new

    root_pos_0 = torch.tensor(trans_slice[0], dtype=torch.float32).view(1, 1, 3)
    prior_phys_trans_old = torch.cumsum(phys_vel_old, dim=1) + root_pos_0
    prior_phys_trans_new = torch.cumsum(phys_vel_new, dim=1) + root_pos_0

    gt_target = trans_slice[prefix_len:][None, :, :]
    prior_target_old = prior_phys_trans_old[:, prefix_len:, :].numpy()
    prior_target_new = prior_phys_trans_new[:, prefix_len:, :].numpy()

    # Metrics
    mse_old = float(np.mean((gt_target - prior_target_old) ** 2))
    mse_new = float(np.mean((gt_target - prior_target_new) ** 2))

    end_err_old = float(np.mean(np.linalg.norm(gt_target[:, -1, [0, 2]] - prior_target_old[:, -1, [0, 2]], axis=-1)))
    end_err_new = float(np.mean(np.linalg.norm(gt_target[:, -1, [0, 2]] - prior_target_new[:, -1, [0, 2]], axis=-1)))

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
        "prior_trans_mse_old": mse_old,
        "endpoint_error_m_old": end_err_old,
        "prior_trans_mse_new": mse_new,
        "endpoint_error_m_new": end_err_new,
        "prior_trans_mse": mse_new,        # Backward compatibility
        "endpoint_error_m": end_err_new,   # Backward compatibility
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
    normalize_pose: bool = False,
    normalize_trans: bool = True,
    prefix_len: int = 15,
    prior_noise_scale: float = 1.0,
    skip_termination: bool = False,
) -> tuple[str, dict]:
    """Classifies a trajectory slice into one of 6 strata using prefix-vs-target kinematics.
    skip_termination: drop rule 4, so a slice that would be gait termination falls through to the later rules."""
    T = trans_slice.shape[0]
    v_inst, v_smooth = get_edge_padded_smoothed_velocity(trans_slice, window_size=min(SMOOTH_WINDOW, max(3, T // 3)), fps=FPS)
    prior_metrics = compute_prefix_prior_divergence(
        pose_slice, trans_slice, normalizer,
        normalize_pose=normalize_pose, normalize_trans=normalize_trans,
        prefix_len=prefix_len, prior_noise_scale=prior_noise_scale
    )

    path_len = float(np.sum(v_inst) / FPS)
    net_disp = float(np.linalg.norm(trans_slice[-1, [0, 2]] - trans_slice[0, [0, 2]]))
    tortuosity = float(min(path_len / (net_disp + 1e-6), 5.0)) if net_disp >= 0.30 else 1.0

    mean_v = float(np.mean(v_smooth))
    std_v = float(np.std(v_smooth))
    cv_v = float(std_v / (mean_v + 1e-6))

    p_len = min(prefix_len, T)
    w_edge = min(30, max(10, T // 4))
    prefix_v = float(np.mean(v_inst[:p_len]))
    early_v = float(np.mean(v_smooth[:w_edge]))
    tail_v = float(np.mean(v_smooth[-w_edge:]))
    target_v_smooth = v_smooth[p_len:] if T > p_len else v_smooth
    peak_target_v = float(np.percentile(target_v_smooth, 90)) if len(target_v_smooth) > 0 else mean_v

    time_axis = np.arange(T) / FPS
    slope = float(np.polyfit(time_axis, v_smooth, deg=1)[0]) if T > 10 else 0.0

    frac_stat = float(np.mean(v_smooth < V_STAT))
    frac_hypo = float(np.mean((v_smooth >= V_STAT) & (v_smooth < V_SHUFFLE_MAX)))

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
        "mid_freeze_run": mid_freeze_run,
        **prior_metrics,
    }

    # 1. Strictly Stationary
    if net_disp < 0.50 and (frac_stat >= 0.70 or mean_v < 0.15):
        return "Strictly_Stationary", stats

    # 2. Low-Displacement In-Place Motion
    if net_disp < 0.50:
        if cv_v >= 0.35:
            return "Mixed_Oscillation", stats
        return "Sustained_Shuffling", stats

    # 3. Gait Initiation
    is_slow_start = (prefix_v < 0.45 or early_v < 0.45)
    has_strong_surge = (peak_target_v - prefix_v >= 0.45) or (peak_target_v - early_v >= 0.40)
    is_ramping_walk = (prefix_v < 0.85 and (peak_target_v - prefix_v >= 0.55) and slope >= 0.14)
    if (is_slow_start and has_strong_surge and peak_target_v >= 0.45) or is_ramping_walk:
        return "Gait_Initiation", stats

    # 4. Gait Termination
    entry_ref_v = max(prefix_v, early_v)
    stops_at_end = (entry_ref_v >= 0.40 and tail_v < 0.35)
    strong_decel = (entry_ref_v >= 0.65 and (entry_ref_v - tail_v >= 0.50) and slope <= -0.12 and tail_v < 0.65 * entry_ref_v)
    if not skip_termination and (stops_at_end or strong_decel):
        return "Gait_Termination", stats

    # 5. Sustained Shuffling / Hypokinesia
    if mean_v < V_SHUFFLE_MAX and (frac_stat + frac_hypo >= 0.60):
        return "Sustained_Shuffling", stats

    # 6. Mixed Oscillation
    if mid_freeze_run >= 15 or cv_v >= 0.25 or tortuosity >= 1.12 or prior_metrics["heading_dev_deg"] >= 25.0:
        return "Mixed_Oscillation", stats

    # 7. Steady Mobile
    return "Steady_Mobile", stats


def plot_audit_dashboard(df: pd.DataFrame, out_path: Path, max_len: int = 200):
    """Renders 2x2 dashboard including direct Old vs. New prior MSE boxplots."""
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
    axes[0, 0].set_title(f"Updated Walking Strata Counts ({max_len}f Slices)", fontsize=12, fontweight="bold")
    axes[0, 0].set_ylabel("Number of Sequences")
    axes[0, 0].tick_params(axis="x", rotation=22)
    axes[0, 0].grid(axis="y", linestyle="--", alpha=0.5)
    for b in bars:
        h = b.get_height()
        pct = (h / len(df)) * 100
        axes[0, 0].text(b.get_x() + b.get_width() / 2, h + 12, f"{int(h)}\n({pct:.1f}%)", ha="center", fontsize=9, fontweight="bold")
    axes[0, 0].set_ylim(0, max(vals) * 1.18)

    # Panel 2: Grouped Comparison of Old Prior vs New Prior MSE
    plot_data = []
    for s in strata_order:
        sub = df[df["stratum"] == s]
        for v in sub["prior_trans_mse_old"]:
            plot_data.append({"stratum": s, "Prior": "Old Prior", "mse": max(float(v), 1e-6)})
        for v in sub["prior_trans_mse_new"]:
            plot_data.append({"stratum": s, "Prior": "New Prior", "mse": max(float(v), 1e-6)})
    plot_df = pd.DataFrame(plot_data)

    sns.boxplot(
        data=plot_df, x="stratum", y="mse", hue="Prior",
        order=strata_order, palette={"Old Prior": "#9e9e9e", "New Prior": "#4e79a7"},
        ax=axes[0, 1], showfliers=False, width=0.6
    )
    axes[0, 1].set_yscale("log")
    axes[0, 1].set_title(f"Prior MSE Comparison: Old vs. New ({max_len}f) [Log Scale]", fontsize=12, fontweight="bold")
    axes[0, 1].set_ylabel("Translation Prior MSE (m²)")
    axes[0, 1].tick_params(axis="x", rotation=22)
    axes[0, 1].legend(loc="upper right", fontsize=8.5)
    axes[0, 1].grid(axis="y", linestyle="--", alpha=0.5)

    # Panel 3: Prefix Speed vs. Slice Mean Speed
    for s in strata_order:
        sub = df[df["stratum"] == s]
        alpha = 0.25 if s == "Steady_Mobile" else 0.85
        size = 20 if s == "Steady_Mobile" else 45
        axes[1, 0].scatter(sub["prefix_v"], sub["mean_v"], label=f"{s} ({len(sub)})", color=palette[s], alpha=alpha, s=size)
    axes[1, 0].plot([0, 2.0], [0, 2.0], "k--", alpha=0.5, label="v_prefix == v_mean")
    axes[1, 0].set_title("Prefix Speed (15f) vs. Sequence Mean Speed", fontsize=12, fontweight="bold")
    axes[1, 0].set_xlabel("15-Frame Prefix Speed (m/s)")
    axes[1, 0].set_ylabel(f"Full {max_len}f Slice Mean Speed (m/s)")
    axes[1, 0].legend(loc="upper left", fontsize=8.5, framealpha=0.9)
    axes[1, 0].grid(True, linestyle="--", alpha=0.5)

    # Panel 4: Speed Variability vs. Acceleration Slope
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
    parser = argparse.ArgumentParser(description="Prefix-Anchored Strata Classifier & Prior Audit")
    parser.add_argument("--max-len", type=int, default=200, help="Sequence canvas length (60 or 200).")
    args = parser.parse_args()
    max_len = args.max_len

    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found at {DATA_PATH}")

    out_json = Path(f"thesis/data/metadata/walking_strata_labels_{max_len}f.json")
    backup_json = Path(f"thesis/data/metadata/walking_strata_labels_{max_len}f_backup.json")
    out_plot = Path(f"thesis/visualizations/01_analyses/strata_prefix_prior_audit_{max_len}f.png")

    if out_json.exists():
        shutil.copyfile(out_json, backup_json)
        print(f"Backed up existing labels to: {backup_json.resolve()}")

    cfg = load_config(CONFIG_PATH)

    # Read split normalization flags
    default_norm = cfg["data"].get("normalize", False)
    normalize_pose = cfg["data"].get("normalize_pose", default_norm)
    normalize_trans = cfg["data"].get("normalize_trans", default_norm)
    cfg["data"]["normalize_pose"] = normalize_pose
    cfg["data"]["normalize_trans"] = normalize_trans
    cfg["data"]["normalize"] = normalize_pose or normalize_trans
    cfg["data"]["root_representation"] = "velocity"

    cfg["model"]["generation_mode"] = "one_shot" if max_len >= 100 else "ar_rollout"
    cfg["windowing"]["max_sequence_len"] = max_len
    cfg["windowing"]["total_window_size"] = 60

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

        chosen_mode = None
        chosen_stats = None

        # Check terminal slice first on long walks so stopping trials aren't truncated at entry
        if num_frames > max_len:
            tail_pose = raw_pose[-max_len:]
            tail_trans = raw_trans[-max_len:]
            tail_mode, tail_stats = classify_sequence_slice(
                tail_pose, tail_trans, normalizer,
                normalize_pose=normalize_pose, normalize_trans=normalize_trans,
                prefix_len=PREFIX_LEN, prior_noise_scale=prior_noise_scale
            )
            if tail_mode == "Gait_Termination":
                chosen_mode, chosen_stats = tail_mode, tail_stats

        if chosen_mode is None:
            entry_pose = raw_pose[:max_len]
            entry_trans = raw_trans[:max_len]
            chosen_mode, chosen_stats = classify_sequence_slice(
                entry_pose, entry_trans, normalizer,
                normalize_pose=normalize_pose, normalize_trans=normalize_trans,
                prefix_len=PREFIX_LEN, prior_noise_scale=prior_noise_scale
            )

        strata_map[base_key] = chosen_mode
        records.append({
            "key": base_key,
            "stratum": chosen_mode,
            "severity": sev,
            **chosen_stats,
        })

    df = pd.DataFrame(records)

    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(strata_map, f, indent=2)

    # -------------------------------------------------------------
    # PRINT PRIOR COMPARISON SUMMARY TABLE
    # -------------------------------------------------------------
    print("\n" + "=" * 128)
    print(f"WALKING STRATA PURITY & PRIOR COMPARISON REPORT ({max_len}f Slices, Prefix={PREFIX_LEN}f)")
    print("Comparing: Old Prior (generate_normalized_motion_prior) vs. New Prior (test_new_prior)")
    print(f"Normalization Config: normalize_pose={normalize_pose}, normalize_trans={normalize_trans}")
    print("=" * 128)
    hdr = (
        f"{'Walking Stratum':<22} | {'Count (%)':<14} | {'Mean Speed':<11} | "
        f"{'Old MSE':<10} | {'New MSE':<10} | {'MSE Δ (%)':<10} | "
        f"{'Old EndErr':<11} | {'New EndErr':<11} | {'EndErr Δ':<9} | {'Oversample'}"
    )
    print(hdr)
    print("-" * len(hdr))

    total = len(df)
    steady_cnt = int((df["stratum"] == "Steady_Mobile").sum())

    for stratum, grp in df.groupby("stratum"):
        cnt = len(grp)
        pct = (cnt / total) * 100
        m_v = grp["mean_v"].mean()

        old_mse = grp["prior_trans_mse_old"].median()
        new_mse = grp["prior_trans_mse_new"].median()
        mse_diff_pct = ((new_mse - old_mse) / (old_mse + 1e-6)) * 100.0

        old_end = grp["endpoint_error_m_old"].median()
        new_end = grp["endpoint_error_m_new"].median()
        end_diff = new_end - old_end

        rec_mult = 1 if stratum == "Steady_Mobile" else max(2, min(10, int(round((steady_cnt * 0.12) / max(cnt, 1)))))

        print(
            f"{stratum:<22} | {cnt:>4} ({pct:>5.1f}%) | {m_v:>7.2f} m/s | "
            f"{old_mse:>8.4f}   | {new_mse:>8.4f}   | {mse_diff_pct:>+8.1f}%  | "
            f"{old_end:>7.2f} m   | {new_end:>7.2f} m   | {end_diff:>+7.2f} m |  x{rec_mult}"
        )
    print("=" * 128)

    # Steady Mobile Breakdown by Severity
    df_steady = df[df["stratum"] == "Steady_Mobile"]
    print("\nSTEADY_MOBILE SUB-BREAKDOWN BY CLINICAL SEVERITY (Old vs. New Prior):")
    print("-" * 100)
    for sev, grp in df_steady.groupby("severity"):
        old_m = grp["prior_trans_mse_old"].median()
        new_m = grp["prior_trans_mse_new"].median()
        diff_pct = ((new_m - old_m) / (old_m + 1e-6)) * 100.0
        print(
            f"  * Steady_Mobile_sev_{sev}  | Count: {len(grp):>4} | "
            f"Speed: {grp['mean_v'].mean():.2f} ± {grp['mean_v'].std():.2f} m/s | "
            f"Old MSE: {old_m:.4f} m²  -->  New MSE: {new_m:.4f} m² ({diff_pct:+.1f}%)"
        )
    print("-" * 100)

    # Global Dataset Prior Quality Comparison
    overall_old_mse = df["prior_trans_mse_old"].median()
    overall_new_mse = df["prior_trans_mse_new"].median()
    overall_mse_change = ((overall_new_mse - overall_old_mse) / (overall_old_mse + 1e-6)) * 100.0

    overall_old_end = df["endpoint_error_m_old"].median()
    overall_new_end = df["endpoint_error_m_new"].median()
    overall_end_change = overall_new_end - overall_old_end

    print(f"\nOVERALL PRIOR DIVERGENCE COMPARISON ({max_len}f Horizon):")
    print(f"  * Median Prior Translation MSE : {overall_old_mse:.4f} m²  -->  {overall_new_mse:.4f} m² ({overall_mse_change:+.1f}%)")
    print(f"  * Median Endpoint Error         : {overall_old_end:.2f} m   -->  {overall_new_end:.2f} m  ({overall_end_change:+.2f} m)")

    print(f"\nUpdated strata labels saved to: {out_json.resolve()}")
    plot_audit_dashboard(df, out_plot, max_len=max_len)


if __name__ == "__main__":
    main()