"""
Evaluates and compares prior generation quality:
  - Old Baseline: Absolute translation + unbounded drift/cumsum noise.
  - New Method:   Normalized root velocity + stationary Gaussian noise + integration.

Reports Translation Error (m) and Pose MPJAE (deg) stratified by walking mode.
"""

from __future__ import annotations

import copy
import math
from collections import defaultdict
import numpy as np
import torch

from thesis.src.dataloader import get_dataloader
from thesis.src.evaluate_smpl import SMPLEvaluator
from thesis.src.generate_prior import (
    generate_motion_prior,
    generate_normalized_motion_prior,
)

V_STATIONARY = 0.131
V_MOBILITY = 0.310
FPS = 30
SMOOTH_WINDOW = 30


def get_smoothed_planar_velocity(
    data: np.ndarray, is_velocity: bool = False, window_size: int = 30, fps: int = 30
) -> np.ndarray:
    """Computes moving-average horizontal ground speed sqrt(vx^2 + vz^2).

    Accepts either absolute positions [T, 3] or frame displacements (velocities) [T, 3].
    """
    if data.shape[0] < 2:
        return np.zeros(data.shape[0])

    if is_velocity:
        # data is frame-to-frame displacement [T, 3], frame 0 is zero-padded
        dx = data[1:, 0]
        dz = data[1:, 2]
    else:
        # data is absolute coordinates [T, 3]
        dx = np.diff(data[:, 0])
        dz = np.diff(data[:, 2])

    v_inst = np.sqrt(dx**2 + dz**2) * fps
    v_inst = np.pad(v_inst, (0, 1), mode="edge")
    kernel = np.ones(window_size) / window_size
    return np.convolve(v_inst, kernel, mode="same")


def classify_60_frames(v_smooth: np.ndarray) -> str:
    """3-Stratum model for short 60-frame AR windows."""
    mean_v = np.mean(v_smooth)
    if mean_v < V_STATIONARY:
        return "Stationary"
    elif mean_v < V_MOBILITY:
        return "Shuffling"
    return "Mobile"


def classify_200_frames(v_smooth: np.ndarray) -> str:
    """6-Stratum model for 200-frame one-shot sequences."""
    T = len(v_smooth)
    frac_stat = np.mean(v_smooth < V_STATIONARY)
    frac_mob = np.mean(v_smooth >= V_MOBILITY)
    frac_shuff = np.mean((v_smooth >= V_STATIONARY) & (v_smooth < V_MOBILITY))

    if frac_mob >= 0.80:
        return "Steady_Mobile"
    if frac_stat >= 0.80:
        return "Strictly_Stationary"
    if frac_shuff >= 0.60 or (frac_mob < 0.20 and frac_stat < 0.20):
        return "Sustained_Shuffling"

    q = max(int(T * 0.25), 10)
    start_mob = np.mean(v_smooth[:q] >= V_MOBILITY) >= 0.50
    end_mob = np.mean(v_smooth[-q:] >= V_MOBILITY) >= 0.50

    if not start_mob and end_mob:
        return "Gait_Initiation"
    if start_mob and not end_mob:
        return "Gait_Termination"
    return "Mixed_Oscillation"


@torch.no_grad()
def collect_metrics_for_pipeline(cfg, mode, use_new_pipeline, normalizer=None):
    """Evaluates either the old or new prior generation pipeline."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    evaluator = SMPLEvaluator()

    pipeline_cfg = copy.deepcopy(cfg)
    pipeline_cfg["model"]["generation_mode"] = mode

    if use_new_pipeline:
        pipeline_cfg["data"]["root_representation"] = "velocity"
        pipeline_cfg["data"]["normalize"] = True
    else:
        pipeline_cfg["data"]["root_representation"] = "absolute"
        pipeline_cfg["data"]["normalize"] = False

    dataloader = get_dataloader(pipeline_cfg, mode="train", normalizer=normalizer)
    active_normalizer = dataloader.dataset.normalizer

    prefix_len = pipeline_cfg["windowing"]["prefix_length"]
    noise_scale = pipeline_cfg["training"].get("prior_noise_scale", 1.0)
    use_cumsum = pipeline_cfg["training"].get("use_cumsum_prior", True)

    metrics = defaultdict(lambda: {"trans_err": [], "pose_err": []})

    for batch in dataloader:
        seq_lens = batch["seq_len"]
        batch_size = seq_lens.shape[0]

        poses = batch["pose"].to(device)
        trans = batch["trans"].to(device)

        if use_new_pipeline:
            # Normalized + translation Velocity Space
            prefix_norm_pose = poses[:, :prefix_len]
            prefix_norm_vel = trans[:, :prefix_len]

            for i in range(batch_size):
                L = seq_lens[i].item()
                if L <= prefix_len:
                    continue
                suffix_len = L - prefix_len

                # Generate normalized prior for this sequence horizon
                p_norm_pose = prefix_norm_pose[i : i + 1]
                p_norm_vel = prefix_norm_vel[i : i + 1]
                prior_dict = generate_normalized_motion_prior(
                    prefix_norm_pose=p_norm_pose,
                    prefix_norm_vel=p_norm_vel,
                    num_frames=suffix_len,
                    prior_noise_scale=noise_scale,
                )

                # Denormalize both ground truth and prior back to physical space
                gt_pose_phys = active_normalizer.denormalize_pose(poses[i : i + 1, prefix_len:L])
                gen_pose_phys = active_normalizer.denormalize_pose(prior_dict["pose"])

                gt_vel_phys = active_normalizer.denormalize_trans(trans[i : i + 1, prefix_len:L])
                gen_vel_phys = active_normalizer.denormalize_trans(prior_dict["trans"])

                # Integrate velocities into relative displacement trajectories
                gt_disp = torch.cumsum(gt_vel_phys, dim=1)
                gen_disp = torch.cumsum(gen_vel_phys, dim=1)

                # Physical metrics
                trans_dist = torch.norm(gen_disp - gt_disp, p=2, dim=-1).mean().item()
                pose_mpjae = evaluator.compute_mpjae(gt_pose_phys.cpu(), gen_pose_phys.cpu()) * (180.0 / math.pi)

                # Dynamic stratum classification using unnormalized velocities
                raw_vel = active_normalizer.denormalize_trans(trans[i, :L]).cpu().numpy()
                v_smooth = get_smoothed_planar_velocity(raw_vel, is_velocity=True, window_size=SMOOTH_WINDOW, fps=FPS)
                stratum = classify_60_frames(v_smooth) if mode == "ar_rollout" else classify_200_frames(v_smooth)

                metrics[stratum]["trans_err"].append(trans_dist)
                metrics[stratum]["pose_err"].append(pose_mpjae)

        else:
            # Unnormalized + Absolute Coordinate translation space
            anchor = trans[:, 0:1, :].clone()
            anchor[:, :, 1] = 0.0
            trans_centered = trans - anchor

            for i in range(batch_size):
                L = seq_lens[i].item()
                if L <= prefix_len:
                    continue
                suffix_len = L - prefix_len

                p_pose = poses[i : i + 1, :prefix_len]
                p_trans = trans_centered[i : i + 1, :prefix_len]

                prior_dict = generate_motion_prior(
                    prefix_pose=p_pose,
                    prefix_trans=p_trans,
                    num_frames=suffix_len,
                    prior_noise_scale=noise_scale,
                    use_cumsum=use_cumsum,
                )

                gt_trans = trans_centered[i : i + 1, prefix_len:L]
                gen_trans = prior_dict["trans"]

                gt_pose = poses[i : i + 1, prefix_len:L]
                gen_pose = prior_dict["pose"]

                trans_dist = torch.norm(gen_trans - gt_trans, p=2, dim=-1).mean().item()
                pose_mpjae = evaluator.compute_mpjae(gt_pose.cpu(), gen_pose.cpu()) * (180.0 / math.pi)

                raw_trans = trans[i, :L].cpu().numpy()
                v_smooth = get_smoothed_planar_velocity(raw_trans, is_velocity=False, window_size=SMOOTH_WINDOW, fps=FPS)
                stratum = classify_60_frames(v_smooth) if mode == "ar_rollout" else classify_200_frames(v_smooth)

                metrics[stratum]["trans_err"].append(trans_dist)
                metrics[stratum]["pose_err"].append(pose_mpjae)

    return metrics, active_normalizer


def compare_priors(cfg: dict, mode: str):
    """Executes both pipelines and prints a side-by-side comparison table."""
    print(f"\n{'='*95}")
    print(f"RUNNING COMPARISON FOR GENERATION MODE: {mode.upper()}")
    print(f"{'='*95}")

    # Run Old Pipeline
    print("Evaluating Old Pipeline (Absolute Trans, Unnormalized, Cumsum=True)...")
    old_metrics, _ = collect_metrics_for_pipeline(cfg, mode=mode, use_new_pipeline=False)

    # Run New Pipeline
    print("Evaluating New Pipeline (Velocity Trans, Globally Normalized, Stationary Noise)...")
    new_metrics, _ = collect_metrics_for_pipeline(cfg, mode=mode, use_new_pipeline=True)

    all_strata = sorted(set(list(old_metrics.keys()) + list(new_metrics.keys())))

    header = (
        f"{'Walking Stratum':<20} | {'Count':<5} | "
        f"{'Old Trans (m)':<15} | {'New Trans (m)':<15} | "
        f"{'Old MPJAE (deg)':<17} | {'New MPJAE (deg)':<17}"
    )
    print("\n" + header)
    print("-" * len(header))

    for stratum in all_strata:
        count = len(new_metrics[stratum]["trans_err"])

        old_t_m = np.mean(old_metrics[stratum]["trans_err"])
        old_t_s = np.std(old_metrics[stratum]["trans_err"])
        new_t_m = np.mean(new_metrics[stratum]["trans_err"])
        new_t_s = np.std(new_metrics[stratum]["trans_err"])

        old_p_m = np.mean(old_metrics[stratum]["pose_err"])
        old_p_s = np.std(old_metrics[stratum]["pose_err"])
        new_p_m = np.mean(new_metrics[stratum]["pose_err"])
        new_p_s = np.std(new_metrics[stratum]["pose_err"])

        old_t_str = f"{old_t_m:.3f} ± {old_t_s:.3f}"
        new_t_str = f"{new_t_m:.3f} ± {new_t_s:.3f}"
        old_p_str = f"{old_p_m:.2f} ± {old_p_s:.2f}"
        new_p_str = f"{new_p_m:.2f} ± {new_p_s:.2f}"

        print(
            f"{stratum:<20} | {count:<5} | "
            f"{old_t_str:<15} | {new_t_str:<15} | "
            f"{old_p_str:<17} | {new_p_str:<17}"
        )


if __name__ == "__main__":
    base_cfg = {
        "model": {"generation_mode": "ar_rollout"},
        "windowing": {
            "total_window_size": 60,
            "max_sequence_len": 200,
            "prefix_length": 15,
            "step_size": 45,
            "min_z_travel": 0.0,
            "filter_z_travel": False,
            "full_seq_step_size": 200,
        },
        "training": {
            "batch_size": 32,
            "shuffle": False,
            "num_workers": 0,
            "eval_split": 0.0,
            "test_split": 0.0,
            "prior_noise_scale": 1.0,
            "use_cumsum_prior": True,
        },
        "data": {
            "smpl_path": "thesis/data/raw/PD-GaM/3D_SMPL/PD-GaM_3D_SMPL_rot_trans_canonical.npz",
            "severity_labels_path": "thesis/data/metadata/pd_gam_labels.json",
            "num_joints": 24,
            "representation": "3D",
            "patient_prefix": "all",
        },
    }

    compare_priors(base_cfg, mode="ar_rollout")
    compare_priors(base_cfg, mode="one_shot")