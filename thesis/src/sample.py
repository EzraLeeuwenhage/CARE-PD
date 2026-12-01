from pathlib import Path

import numpy as np
import torch
from tqdm.auto import tqdm

from thesis.src.utils.pipeline_utils import compute_label_diagnostics, unpack_inference_outputs


def save_generated_to_npz(full_seq_pose, full_seq_trans, output_dir, filename="generated_PD_walk.npz"):
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    full_path = out_path / filename

    pose_np = full_seq_pose.squeeze(0).cpu().detach().numpy()  # (Total_T, 24, D)
    trans_np = full_seq_trans.squeeze(0).cpu().detach().numpy()  # (Total_T, 3)

    np.savez(full_path, pose=pose_np, trans=trans_np)
    print(f"\nSuccessfully saved generated sequence to: {full_path}")
    print(f"Saved Pose Shape:  {pose_np.shape}")
    print(f"Saved Trans Shape: {trans_np.shape}")


@torch.no_grad()
def generate_trajectories(
    model,
    dataloader,
    num_steps,
    device,
    max_batches=-1,
    desc="Generating",
    is_joint_model=False,
    force_joint_conditioning=False,
):
    """Generates synthetic dataset using model and dataloader."""
    model.eval()

    all_gt_pose, all_gt_trans = [], []
    all_gen_pose, all_gen_trans = [], []
    all_gt_severities, all_gen_severities, all_prior_severities = [], [], []
    all_gen_label_probs = []
    all_keys = []

    for i, batch in enumerate(tqdm(dataloader, desc=desc, leave=False)):
        if max_batches > 0 and i >= int(max_batches):
            break

        batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
        batch_size = batch["severity"].shape[0]

        # Extract sequence keys
        if "key" in batch:
            if isinstance(batch["key"], list):
                all_keys.extend(batch["key"])
            elif isinstance(batch["key"], (torch.Tensor, np.ndarray)):
                all_keys.extend(batch["key"].tolist())
            else:
                all_keys.append(batch["key"])

        # Map batch ground truth to physical space if normalized
        batch_gt_pose = batch["pose"]
        batch_gt_trans = batch["trans"]

        if (
            getattr(model, "normalize_pose", getattr(model, "normalize", False))
            and getattr(model, "normalizer", None) is not None
        ):
            batch_gt_pose = model.normalizer.denormalize_pose(batch_gt_pose)
        if (
            getattr(model, "normalize_trans", getattr(model, "normalize", False))
            and getattr(model, "normalizer", None) is not None
        ):
            batch_gt_trans = model.normalizer.denormalize_trans(batch_gt_trans)

        if getattr(model, "root_representation", "absolute") == "velocity":
            batch_gt_trans = torch.cumsum(batch_gt_trans, dim=1)
            batch_gt_trans = batch_gt_trans + batch["root_pos_0"].unsqueeze(1)

        # Store unpadded ground truth sequences
        for b_idx in range(batch_size):
            length = batch["seq_len"][b_idx].item()
            all_gt_pose.append(batch_gt_pose[b_idx : b_idx + 1, :length].cpu())
            all_gt_trans.append(batch_gt_trans[b_idx : b_idx + 1, :length].cpu())
        all_gt_severities.extend(batch["severity"].cpu().tolist())

        if is_joint_model and model.gen_mode == "one_shot":
            outputs = model._run_oneshot_inference(batch, num_steps, force_joint_conditioning=force_joint_conditioning)
        elif is_joint_model and model.gen_mode == "ar_rollout":
            outputs = model._run_ar_inference(batch, num_steps, force_joint_conditioning=force_joint_conditioning)
        elif not is_joint_model and model.gen_mode == "one_shot":
            outputs = model._run_oneshot_inference(batch, num_steps)
        elif not is_joint_model and model.gen_mode == "ar_rollout":
            outputs = model._run_ar_inference(batch, num_steps)

        gen_pose, gen_trans, gen_labels, y_0_prior, label_probs = unpack_inference_outputs(outputs)
        if label_probs is not None:
            all_gen_label_probs.extend(label_probs.cpu().tolist())

        if is_joint_model and force_joint_conditioning:
            # MGM-Cond: Force the severity score to match the ground truth prefix
            all_prior_severities.extend(batch["severity"].cpu().tolist())
            all_gen_severities.extend(gen_labels.cpu().tolist())

        elif is_joint_model and not force_joint_conditioning:
            # MGM-Joint: Let the model predict its own severity score via jump process
            all_prior_severities.extend(y_0_prior.cpu().tolist())
            all_gen_severities.extend(gen_labels.cpu().tolist())
        else:
            # CFM-Cond: Standard conditional model
            all_prior_severities.extend(batch["severity"].cpu().tolist())
            all_gen_severities.extend(batch["severity"].cpu().tolist())

        # Store unpadded synthetic sequences
        for b_idx in range(batch_size):
            length = batch["seq_len"][b_idx].item()
            all_gen_pose.append(gen_pose[b_idx : b_idx + 1, :length].cpu())
            all_gen_trans.append(gen_trans[b_idx : b_idx + 1, :length].cpu())

    return {
        "gt": {"pose": all_gt_pose, "trans": all_gt_trans},
        "gen": {"pose": all_gen_pose, "trans": all_gen_trans},
        "severities": all_gt_severities,
        "gen_severities": all_gen_severities,
        "prior_severities": all_prior_severities,
        "gen_label_probs": all_gen_label_probs,
        "keys": all_keys,
    }


@torch.no_grad()
def classify_with_oracle_motion(model, dataloader, num_steps, device, prefix="oracle_labels", desc="Classifying"):
    """Joint model as a severity classifier over a (one-shot) dataloader: labels are generated while the motion
    follows the training interpolant to the GT motion (JointBaselineModel._run_oracle_label_inference).

    Measures what the label head learned about p(label | motion), separate from the quality of generated motion.
    Returns (label diagnostics with `prefix`, {"y_true", "y_pred", "y_prob", "keys"}).
    """
    model.eval()
    y_true, y_pred, y_prob, keys = [], [], [], []
    for batch in tqdm(dataloader, desc=desc, leave=False):
        batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
        labels, probs = model._run_oracle_label_inference(batch, num_steps)
        y_true.append(batch["severity"].cpu())
        y_pred.append(labels.cpu())
        y_prob.append(probs.cpu())
        keys += list(batch.get("key", [None] * len(labels)))
    out = {
        "y_true": torch.cat(y_true).numpy(),
        "y_pred": torch.cat(y_pred).numpy(),
        "y_prob": torch.cat(y_prob).numpy(),
        "keys": keys,
    }
    return compute_label_diagnostics(out["y_true"], out["y_pred"], out["y_prob"], prefix=prefix), out
