#!/usr/bin/env python3
"""Height of a planted ankle in the first frame, measured on the data pipeline of the model.

A foot counts as planted if its speed between frame 0 and 1 is below max(0.5 x the average pelvis speed of the
sequence, 0.1 m/s). The script prints statistics of the heights of these ankles and a recommended threshold
(the 95th percentile plus 1 cm).

Usage: python -m thesis.data_analysis.compute_ankle_height_threshold [--config PATH] [--split eval|test|both]
"""

import argparse

import numpy as np
import torch
from smplx.body_models import SMPL

from thesis.src.dataloader import MotionNormalizer, get_dataloader
from thesis.src.paths import H36M_REGRESSOR_PATH, SMPL_MODEL_PATH
from thesis.src.utils.geometry_utils import batched_forward_to_h36m
from thesis.src.utils.pipeline_utils import load_config

if hasattr(torch.serialization, "add_safe_globals"):
    torch.serialization.add_safe_globals([MotionNormalizer])


def extract_stationary_ankle_heights(dataloader, normalizer, cfg, smpl_model, h36m_regressor, device, fps=30):
    """Collects the height (y) of every ankle that is planted in frame 0.

    Returns:
        Tuple (heights, number of sequences, number of sequences with at least one planted foot).
    """
    PELVIS = 0
    R_ANKLE = 3
    L_ANKLE = 6

    stationary_ankle_heights = []
    total_seqs = 0
    seqs_with_stationary_foot = 0

    root_rep = cfg["data"].get("root_representation", "absolute")
    is_normalized = cfg["data"].get("normalize", False)

    for batch in dataloader:
        batch_size = batch["severity"].shape[0]
        batch_gt_pose = batch["pose"]
        batch_gt_trans = batch["trans"]
        root_pos_0 = batch.get("root_pos_0", None)
        seq_lens = batch["seq_len"]

        # 1. Denormalize pose and translation if normalized
        if is_normalized and normalizer is not None:
            batch_gt_pose = normalizer.denormalize_pose(batch_gt_pose)
            batch_gt_trans = normalizer.denormalize_trans(batch_gt_trans)

        # 2. Reconstruct physical translation trajectory
        if root_rep == "velocity":
            batch_gt_trans = torch.cumsum(batch_gt_trans, dim=1)
            if root_pos_0 is not None:
                batch_gt_trans = batch_gt_trans + root_pos_0.unsqueeze(1)

        # 3. Unpack unpadded sequences for Human3.6M regression
        pose_list, trans_list = [], []
        for b_idx in range(batch_size):
            length = seq_lens[b_idx].item()
            pose_list.append(batch_gt_pose[b_idx : b_idx + 1, :length].to(device))
            trans_list.append(batch_gt_trans[b_idx : b_idx + 1, :length].to(device))

        # 4. Project SMPL to H36M 3D joint space
        h36m_sequences = batched_forward_to_h36m(pose_list, trans_list, smpl_model, h36m_regressor, device)

        # 5. Extract frame-0 velocities and stationary ankle heights
        for seq in h36m_sequences:
            T = seq.shape[0]
            if T < 2:
                continue

            total_seqs += 1

            # Adaptive velocity threshold matching evaluate_h36m.py
            frame_disps = np.linalg.norm(np.diff(seq[:, PELVIS, :], axis=0), axis=-1)
            avg_speed = np.sum(frame_disps) / (T / fps) if T > 0 else 0.0
            v_thresh = max(0.5 * avg_speed, 0.1)

            # Instantaneous 3D velocity between frame 0 and frame 1
            l_ankle_v0 = np.linalg.norm(seq[1, L_ANKLE, :] - seq[0, L_ANKLE, :]) * fps
            r_ankle_v0 = np.linalg.norm(seq[1, R_ANKLE, :] - seq[0, R_ANKLE, :]) * fps

            has_stationary = False

            if l_ankle_v0 < v_thresh:
                stationary_ankle_heights.append(seq[0, L_ANKLE, 1])
                has_stationary = True

            if r_ankle_v0 < v_thresh:
                stationary_ankle_heights.append(seq[0, R_ANKLE, 1])
                has_stationary = True

            if has_stationary:
                seqs_with_stationary_foot += 1

    return np.array(stationary_ankle_heights), total_seqs, seqs_with_stationary_foot


def main():
    """Loads the data pipeline and prints statistics of the planted-ankle heights and a recommended threshold."""
    parser = argparse.ArgumentParser(description="Empirically compute frame-0 stationary ankle height threshold.")
    parser.add_argument(
        "--config", type=str, default="thesis/configs/spatiotemporal_3d.yaml", help="Path to YAML configuration."
    )
    parser.add_argument(
        "--split",
        type=str,
        default="eval",
        choices=["eval", "test", "both"],
        help="Dataset split to evaluate (uses FullSequenceSMPLDataset for natural walk starts).",
    )
    parser.add_argument("--fps", type=int, default=30, help="Frames per second.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Loading environment with configuration: {args.config}")
    print(f"Target Device: {device}")

    # Load Normalizer via training dataset
    train_loader = get_dataloader(cfg, mode="train")
    normalizer = train_loader.dataset.normalizer

    # Prepare loaders for unchunked sequence evaluations
    loaders = []
    if args.split in ["eval", "both"]:
        loaders.append(("Evaluation Split", get_dataloader(cfg, mode="eval", normalizer=normalizer)))
    if args.split in ["test", "both"]:
        loaders.append(("Test Split", get_dataloader(cfg, mode="test", normalizer=normalizer)))

    # Initialize body model and regressor
    smpl_model = SMPL(model_path=SMPL_MODEL_PATH, num_betas=10).eval().to(device)
    h36m_regressor = torch.tensor(np.load(H36M_REGRESSOR_PATH), dtype=torch.float32).to(device)

    all_heights = []
    total_sequences = 0
    total_stationary_seqs = 0

    for split_name, loader in loaders:
        print(f"\nProcessing {split_name} ({len(loader.dataset)} full sequences)...")
        heights, n_seq, n_stat = extract_stationary_ankle_heights(
            loader, normalizer, cfg, smpl_model, h36m_regressor, device, fps=args.fps
        )
        if len(heights) > 0:
            all_heights.extend(heights.tolist())
            total_sequences += n_seq
            total_stationary_seqs += n_stat

    all_heights = np.array(all_heights)
    if len(all_heights) == 0:
        print("\n[Warning] No stationary ankles (velocity < v_thresh) found at frame 0.")
        return

    p50 = np.percentile(all_heights, 50)
    p75 = np.percentile(all_heights, 75)
    p90 = np.percentile(all_heights, 90)
    p95 = np.percentile(all_heights, 95)
    p99 = np.percentile(all_heights, 99)

    print("\n" + "=" * 60)
    print(" FRAME 0 STATIONARY ANKLE HEIGHT STATISTICS (Y-AXIS) ")
    print("=" * 60)
    print(f"Total Sequences Evaluated:        {total_sequences}")
    print(
        f"Sequences with Planted Ankle:    {total_stationary_seqs} "
        f"({total_stationary_seqs / total_sequences * 100:.1f}%)"
    )
    print(f"Total Planted Ankle Observations:{len(all_heights)}")
    print("-" * 60)
    print(f"Mean ± Std:                       {np.mean(all_heights):.4f}m ± {np.std(all_heights):.4f}m")
    print(f"Min / Max:                        {np.min(all_heights):.4f}m / {np.max(all_heights):.4f}m")
    print("-" * 60)
    print(f"Median (50th percentile):         {p50:.4f}m")
    print(f"75th percentile:                  {p75:.4f}m")
    print(f"90th percentile:                  {p90:.4f}m")
    print(f"95th percentile:                  {p95:.4f}m")
    print(f"99th percentile:                  {p99:.4f}m")
    print("=" * 60)

    recommended = round(p95 + 0.01, 2)
    print(f"\nRecommended threshold: {recommended} m (95th percentile + 1 cm margin).")
    print(f"seq[0, self.L_ANKLE, 1] < {recommended}")
    print(f"seq[0, self.R_ANKLE, 1] < {recommended}")


if __name__ == "__main__":
    main()
