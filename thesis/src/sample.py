"""Generates walks with a trained model for a whole data loader, and classifies walks with the joint model."""

import numpy as np
import torch
from tqdm.auto import tqdm

from thesis.src.utils.label_metrics import compute_label_diagnostics
from thesis.src.utils.pipeline_utils import unpack_inference_outputs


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
    """Generates one walk per ground-truth sequence of `dataloader` and collects both.

    Args:
        model: Trained conditional or joint model.
        dataloader: Loader of the sequences to continue (the observed prefix is taken from them).
        num_steps: Number of integration steps of the flow.
        device: Device to run on.
        max_batches: Stop after this many batches (-1: all).
        desc: Label of the progress bar.
        is_joint_model: The model also generates the class.
        force_joint_conditioning: Joint model: fix the class to the true one (generate only the motion).

    Returns:
        Dict with `gt` and `gen` ({"pose", "trans"} lists of unpadded sequences in physical space), `severities`,
        `gen_severities`, `prior_severities`, `gen_label_probs` and `keys`.
    """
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
            # Joint model with the class fixed: the severity is forced to the ground-truth class
            all_prior_severities.extend(batch["severity"].cpu().tolist())
            all_gen_severities.extend(gen_labels.cpu().tolist())

        elif is_joint_model and not force_joint_conditioning:
            # Joint model: the model generates its own class with the jump process
            all_prior_severities.extend(y_0_prior.cpu().tolist())
            all_gen_severities.extend(gen_labels.cpu().tolist())
        else:
            # Conditional model: the class is the ground-truth class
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
    """Uses the joint model as a classifier: labels are generated while the motion follows the ground truth.

    The motion follows the training interpolant to the ground-truth motion (see
    JointBaselineModel._run_oracle_label_inference). This measures what the label head learned about
    p(label | motion), apart from the quality of generated motion.

    Returns:
        Tuple (label diagnostics with the prefix `prefix`, {"y_true", "y_pred", "y_prob", "keys"}).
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
