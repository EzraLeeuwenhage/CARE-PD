import json
import os
import re
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from joblib import Parallel, delayed
from sklearn.metrics import (
    balanced_accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)
from smplx.body_models import SMPL

from thesis.src.evaluate_distributions import DistributionComparator
from thesis.src.evaluate_h36m import H36MEvaluator
from thesis.src.evaluate_smpl import SMPLEvaluator
from thesis.src.generate_prior import generate_motion_prior
from thesis.src.utils.geometry_utils import batched_forward_to_h36m
from thesis.src.utils.rendering.render_h36m_gif import render_three_way_gif
from thesis.src.utils.visualization_utils import (
    plot_anchor_kinematics_1d,
    plot_sequence_length_distributions,
    plot_stationary_sequence_eval_metrics,
)
from thesis.src.utils.visualize_metrics.visualize_h36m_metric_dist import (
    plot_pd_feature_comparison_plots,
    prepare_combined_dataframe,
)
from thesis.src.utils.visualize_metrics.visualize_smpl_metric_dist import (
    plot_clinical_metric_distributions,
    plot_smpl_mpjae,
)


# UTILS
def validate_config(cfg):
    valid_reps = ["3D", "6D"]
    rep = cfg["data"].get("representation")
    assert rep in valid_reps, f"[Config Error] data.representation must be one of {valid_reps}, got {rep}"


def load_config(CONFIG_PATH="thesis/configs/spatiotemporal_3d.yaml"):
    with open(CONFIG_PATH) as f:
        cfg = yaml.safe_load(f)
    validate_config(cfg)
    model_name = cfg["model"]["name"]
    cfg["paths"]["output_dir"] = cfg["paths"]["output_dir"].format(model_name=model_name)
    return cfg


def unpack_inference_outputs(outputs):
    """Safely unpacks variable-length inference outputs from conditional and joint models."""
    gen_pose = outputs[0]
    gen_trans = outputs[1]
    # Get severity tensor if it exists (Joint model)
    gen_severity = outputs[2] if len(outputs) > 2 else None
    # Get scalar severity value for logging/rendering
    y_0_prior = outputs[3] if len(outputs) > 3 else None
    # Get soft label posterior (B, num_classes) if labels were sampled (Joint model)
    label_probs = outputs[4] if len(outputs) > 4 else None
    return gen_pose, gen_trans, gen_severity, y_0_prior, label_probs


# LABEL DIAGNOSTICS
def compute_label_diagnostics(y_true, y_pred, y_prob=None, num_classes=4, prefix="label_metrics"):
    """Computes multi-class severity prediction diagnostics beyond accuracy.

    Overall: accuracy, balanced accuracy, macro/weighted F1, quadratic weighted kappa (ordinal),
    mean absolute class error, macro one-vs-rest ROC AUC (from y_prob).
    Per class: precision, recall, F1, support, TP/FP/FN/TN and one-vs-rest ROC AUC.
    Classes absent from y_true get no AUC / recall entries (undefined).
    """
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    labels = list(range(num_classes))
    if len(y_true) == 0:
        return {}

    # Macro F1 over classes occurring in GT or predictions (absent classes would add a spurious F1 of 0)
    present = sorted(set(y_true.tolist()) | set(y_pred.tolist()))
    metrics = {
        f"{prefix}/accuracy": float(np.mean(y_true == y_pred)),
        f"{prefix}/balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        f"{prefix}/macro_f1": float(f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0)),
        f"{prefix}/weighted_f1": float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)),
        f"{prefix}/mean_abs_class_error": float(np.mean(np.abs(y_true - y_pred))),
    }
    if len(np.unique(np.concatenate([y_true, y_pred]))) > 1:
        metrics[f"{prefix}/quadratic_kappa"] = float(
            cohen_kappa_score(y_true, y_pred, labels=labels, weights="quadratic")
        )

    precision, recall, f1, support = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    n_total = cm.sum()
    for c in labels:
        tp = int(cm[c, c])
        fp = int(cm[:, c].sum() - tp)
        fn = int(cm[c, :].sum() - tp)
        metrics[f"{prefix}/class_{c}_TP"] = tp
        metrics[f"{prefix}/class_{c}_FP"] = fp
        metrics[f"{prefix}/class_{c}_FN"] = fn
        metrics[f"{prefix}/class_{c}_TN"] = int(n_total - tp - fp - fn)
        metrics[f"{prefix}/class_{c}_precision"] = float(precision[c])
        metrics[f"{prefix}/class_{c}_support"] = int(support[c])
        if support[c] > 0:
            metrics[f"{prefix}/class_{c}_recall"] = float(recall[c])
            metrics[f"{prefix}/class_{c}_f1"] = float(f1[c])

    if y_prob is not None:
        y_prob = np.asarray(y_prob, dtype=float)
        class_aucs = []
        for c in labels:
            is_pos = y_true == c
            # One-vs-rest AUC only defined if the class has both positives and negatives
            if 0 < is_pos.sum() < len(y_true):
                auc = float(roc_auc_score(is_pos.astype(int), y_prob[:, c]))
                metrics[f"{prefix}/class_{c}_roc_auc"] = auc
                class_aucs.append(auc)
        if class_aucs:
            metrics[f"{prefix}/macro_roc_auc"] = float(np.mean(class_aucs))

    return metrics


_PER_CLASS_LABEL_KEY = re.compile(r"_labels/class_\d+_")


def without_per_class_label_metrics(metrics):
    """Drops the per-class label scalars (TP/FP/FN/TN, precision, recall, F1, AUC, support).

    They stay in the saved test_metrics.json and are shown together in the label summary figure,
    so the W&B charts only carry the overall label metrics.
    """
    return {k: v for k, v in metrics.items() if not _PER_CLASS_LABEL_KEY.search(k)}


def plot_label_summary(y_true, y_pred, diagnostics, prefix, out_path, num_classes=4):
    """One figure for all label metrics: confusion matrix (left) + per-class metric heatmap (right)."""
    labels = list(range(num_classes))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    row_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)

    columns = [("precision", "Precision"), ("recall", "Recall"), ("f1", "F1"), ("roc_auc", "ROC AUC")]
    table = np.array([[diagnostics.get(f"{prefix}/class_{c}_{key}", np.nan) for key, _ in columns] for c in labels])
    support = [int(diagnostics.get(f"{prefix}/class_{c}_support", 0)) for c in labels]

    fig, (ax_cm, ax_tab) = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1.05, 1]})

    ax_cm.imshow(row_norm, cmap="Blues", vmin=0, vmax=1)
    for i in labels:
        for j in labels:
            ax_cm.text(
                j,
                i,
                f"{cm[i, j]}",
                ha="center",
                va="center",
                fontsize=12,
                fontweight="bold",
                color="white" if row_norm[i, j] > 0.55 else "black",
            )
    ax_cm.set_xticks(labels)
    ax_cm.set_yticks(labels)
    ax_cm.set_yticklabels([f"{c} (n={support[c]})" for c in labels])
    ax_cm.set_xlabel("Predicted label", fontsize=11, fontweight="bold")
    ax_cm.set_ylabel("Actual label", fontsize=11, fontweight="bold")
    ax_cm.set_title("Confusion matrix (counts, shade = row share)", fontsize=12, fontweight="bold")

    ax_tab.imshow(np.ma.masked_invalid(table), cmap="YlGn", vmin=0, vmax=1)
    for i in labels:
        for j in range(len(columns)):
            v = table[i, j]
            ax_tab.text(
                j,
                i,
                "–" if np.isnan(v) else f"{v:.2f}",
                ha="center",
                va="center",
                fontsize=12,
                fontweight="bold",
                color="black" if np.isnan(v) or v < 0.75 else "white",
            )
    ax_tab.set_xticks(range(len(columns)))
    ax_tab.set_xticklabels([name for _, name in columns])
    ax_tab.set_yticks(labels)
    ax_tab.set_yticklabels([f"Class {c}" for c in labels])
    ax_tab.set_title("Per-class metrics", fontsize=12, fontweight="bold")

    overall = [
        ("balanced_accuracy", "Bal. acc"),
        ("macro_f1", "Macro F1"),
        ("quadratic_kappa", "QWK"),
        ("macro_roc_auc", "Macro AUC"),
        ("mean_abs_class_error", "MAE"),
    ]
    fig.suptitle(
        "  |  ".join(
            f"{name}: {diagnostics[f'{prefix}/{key}']:.2f}" for key, name in overall if f"{prefix}/{key}" in diagnostics
        ),
        fontsize=12,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_label_roc_curves(y_true, y_prob, out_path, num_classes=4):
    """Plots one-vs-rest ROC curves per severity class for the joint model's label posterior."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    plt.figure(figsize=(6, 5))
    for c in range(num_classes):
        is_pos = y_true == c
        if not (0 < is_pos.sum() < len(y_true)):
            continue
        fpr, tpr, _ = roc_curve(is_pos.astype(int), y_prob[:, c])
        auc = roc_auc_score(is_pos.astype(int), y_prob[:, c])
        plt.plot(fpr, tpr, linewidth=2, label=f"Class {c} (AUC={auc:.2f}, n={int(is_pos.sum())})")
    plt.plot([0, 1], [0, 1], linestyle="--", color="grey", linewidth=1)
    plt.title("One-vs-Rest ROC Curves (Label Posterior)", fontsize=12, fontweight="bold")
    plt.xlabel("False Positive Rate", fontsize=11, fontweight="bold")
    plt.ylabel("True Positive Rate", fontsize=11, fontweight="bold")
    plt.legend(loc="lower right", fontsize=9)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


# GIFS
def render_anchor_gifs(
    anchors, pl_module, is_joint_model, vis_dir, smpl_model, h36m_regressor, display_epoch, paper=False
):
    """Executes inference on anchor sequences, then renders videos and 1D kinematic plots.
    paper: thesis style (no titles inside the figures, report names, A4 width, AR window boundaries marked)."""
    render_tasks = []
    kin_plot_paths = []

    for sev_val, anchor_data in anchors.items():
        is_stratum = anchor_data.get("is_stratum", not isinstance(sev_val, (int, np.integer)))
        gen = torch.Generator(device=pl_module.device).manual_seed(anchor_data["seed"])

        # Run inference based on generation mode and model type
        if pl_module.gen_mode == "one_shot" and is_joint_model:
            outputs = pl_module._run_oneshot_inference(
                anchor_data["batch"],
                num_steps=pl_module.num_steps,
                x_0=anchor_data["x_0"],
                y_0=anchor_data["y_0"],
                generator=gen,
            )
        elif pl_module.gen_mode == "one_shot" and not is_joint_model:
            outputs = pl_module._run_oneshot_inference(
                anchor_data["batch"], num_steps=pl_module.num_steps, x_0=anchor_data["x_0"], generator=gen
            )
        elif pl_module.gen_mode == "ar_rollout" and is_joint_model:
            outputs = pl_module._run_ar_inference(
                anchor_data["batch"], num_steps=pl_module.num_steps, y_0=anchor_data["y_0"], generator=gen
            )
        elif pl_module.gen_mode == "ar_rollout" and not is_joint_model:
            outputs = pl_module._run_ar_inference(anchor_data["batch"], num_steps=pl_module.num_steps, generator=gen)

        gen_full_pose, gen_full_trans, gen_severity, _, _ = unpack_inference_outputs(outputs)
        gen_sev_val = gen_severity[0].item() if gen_severity is not None else None
        # Ground-truth class of the anchor sequence (not obvious from the title for walking-stratum anchors)
        gt_sev_val = int(anchor_data["batch"]["severity"][0].item())

        # Extract valid unpadded frames based on sequence length
        length = anchor_data["batch"]["seq_len"][0].item()
        gt_full_pose = anchor_data["batch"]["pose"][0, :length]
        gt_full_trans = anchor_data["batch"]["trans"][0, :length]

        # Denormalize ground truth and integrate velocities to match generated physical output
        norm_pose_enabled = getattr(pl_module, "normalize_pose", getattr(pl_module, "normalize", False))
        norm_trans_enabled = getattr(pl_module, "normalize_trans", getattr(pl_module, "normalize", False))
        if norm_pose_enabled and getattr(pl_module, "normalizer", None) is not None:
            gt_full_pose = pl_module.normalizer.denormalize_pose(gt_full_pose)
        if norm_trans_enabled and getattr(pl_module, "normalizer", None) is not None:
            gt_full_trans = pl_module.normalizer.denormalize_trans(gt_full_trans)

        if getattr(pl_module, "root_representation", "absolute") == "velocity":
            gt_full_trans = torch.cumsum(gt_full_trans, dim=0)
            gt_full_trans = gt_full_trans + anchor_data["batch"]["root_pos_0"][0]

        gen_full_pose = gen_full_pose[0, :length]
        gen_full_trans = gen_full_trans[0, :length]

        # Render 1D Kinematic profile (GT vs Generated)
        kin_path = vis_dir / f"kinematics_1d_{sev_val}_epoch_{display_epoch}.png"
        sev_label = f"Stratum: {str(sev_val).replace('_', ' ')}" if is_stratum else f"Class {sev_val}"
        seams = (
            list(range(pl_module.AR_window_size, length, pl_module.AR_window_size - pl_module.prefix_len))
            if pl_module.gen_mode == "ar_rollout"
            else []
        )
        plot_anchor_kinematics_1d(
            gt_pose=gt_full_pose.detach().cpu().numpy(),
            gt_trans=gt_full_trans.detach().cpu().numpy(),
            gen_pose=gen_full_pose.detach().cpu().numpy(),
            gen_trans=gen_full_trans.detach().cpu().numpy(),
            prefix_len=pl_module.prefix_len,
            sev_label=sev_label,
            out_path=kin_path,
            paper=paper,
            seams=seams,
        )
        kin_plot_paths.append(kin_path)

        # Reconstruct the exact Prior for visualization
        if pl_module.gen_mode == "one_shot":
            # For one-shot inference, use precomputed x_0 from anchor data
            x0_pose = anchor_data["x_0"]["pose"][0, pl_module.prefix_len : length]
            x0_trans = anchor_data["x_0"]["trans"][0, pl_module.prefix_len : length]

            if norm_pose_enabled and getattr(pl_module, "normalizer", None) is not None:
                x0_pose = pl_module.normalizer.denormalize_pose(x0_pose)
            if norm_trans_enabled and getattr(pl_module, "normalizer", None) is not None:
                x0_trans = pl_module.normalizer.denormalize_trans(x0_trans)

            if getattr(pl_module, "root_representation", "absolute") == "velocity":
                prefix_anchor = gt_full_trans[pl_module.prefix_len - 1 : pl_module.prefix_len]
                prior_target_trans = prefix_anchor + torch.cumsum(x0_trans, dim=0)
            else:
                prior_target_trans = x0_trans

            prior_full_pose = torch.cat([gt_full_pose[: pl_module.prefix_len], x0_pose], dim=0)
            prior_full_trans = torch.cat([gt_full_trans[: pl_module.prefix_len], prior_target_trans], dim=0)
        else:
            # For AR rollout, reconstruct the prior by generating it window-by-window with the same random seed
            prior_gen = torch.Generator(device=pl_module.device).manual_seed(anchor_data["seed"])

            prior_pose = gt_full_pose[: pl_module.prefix_len].unsqueeze(0)
            prior_trans = gt_full_trans[: pl_module.prefix_len].unsqueeze(0)

            curr_idx = pl_module.prefix_len
            while curr_idx < length:
                window_prefix_pose = gen_full_pose[curr_idx - pl_module.prefix_len : curr_idx].unsqueeze(0)
                window_prefix_trans = gen_full_trans[curr_idx - pl_module.prefix_len : curr_idx].unsqueeze(0)
                target_frames = min(pl_module.AR_window_size - pl_module.prefix_len, length - curr_idx)

                use_cumsum = getattr(pl_module, "use_cumsum_prior", False)
                prior_dict = generate_motion_prior(
                    window_prefix_pose,
                    window_prefix_trans,
                    target_frames,
                    prior_noise_scale=pl_module.prior_noise_scale,
                    generator=prior_gen,
                    use_cumsum=use_cumsum,
                )

                prior_pose = torch.cat([prior_pose, prior_dict["pose"]], dim=1)
                prior_trans = torch.cat([prior_trans, prior_dict["trans"]], dim=1)
                curr_idx += target_frames

            prior_full_pose = prior_pose[0]
            prior_full_trans = prior_trans[0]

        triplet_h36m = batched_forward_to_h36m(
            [gt_full_pose, prior_full_pose, gen_full_pose],
            [gt_full_trans, prior_full_trans, gen_full_trans],
            smpl_model,
            h36m_regressor,
            pl_module.device,
        )

        gif_path = vis_dir / f"anchor_class_{sev_val}_epoch_{display_epoch}.gif"
        render_tasks.append(
            (triplet_h36m[0], triplet_h36m[1], triplet_h36m[2], sev_val, gif_path, gen_sev_val, is_stratum, gt_sev_val)
        )

    # Parallel CPU GIF Rendering across all anchors
    gif_workers = max(1, min(pl_module.num_workers, len(render_tasks), os.cpu_count() or 1))
    gif_paths = Parallel(n_jobs=gif_workers, backend="loky")(
        delayed(render_three_way_gif)(
            t[0], t[1], t[2], t[3], t[4], fps=15, gen_severity=t[5], is_stratum=t[6], gt_severity=t[7], paper=paper
        )
        for t in render_tasks
    )

    return gif_paths, kin_plot_paths


# FORMAT CONVERSION
def format_and_convert(data_dict, cfg, is_joint_model=False, save_to_disk=False):
    """Processes generation outputs entirely in-memory. Optionally saves arrays for final tests."""
    rep = cfg["data"].get("representation", "6D")
    out_dir = Path(cfg["paths"]["output_dir"])

    h36m_dir = out_dir / "h36m"
    rep_dir = out_dir / f"{rep}_SMPL"
    if save_to_disk:
        for d in [h36m_dir, rep_dir]:
            d.mkdir(parents=True, exist_ok=True)

    gt_pose_dict, gen_pose_dict = {}, {}
    gt_h36m_dict, gen_h36m_dict = {}, {}
    gt_labels, gen_labels = {"key_to_severity": {}}, {"key_to_severity": {}}
    gen_sevs_list = data_dict["gen_severities"] if is_joint_model else data_dict["severities"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    smpl_model = SMPL(model_path="thesis/data/care_pd_preprocessing/SMPL_NEUTRAL.pkl", num_betas=10).eval().to(device)
    h36m_regressor = torch.tensor(
        np.load("thesis/data/care_pd_preprocessing/J_regressor_h36m_correct.npy"), dtype=torch.float32
    ).to(device)

    gt_h36m_all = batched_forward_to_h36m(
        data_dict["gt"]["pose"], data_dict["gt"]["trans"], smpl_model, h36m_regressor, device
    )
    gen_h36m_all = batched_forward_to_h36m(
        data_dict["gen"]["pose"], data_dict["gen"]["trans"], smpl_model, h36m_regressor, device
    )

    for i, gt_sev in enumerate(data_dict["severities"]):
        seq_key = f"seq_{i:03d}"

        gt_pose_dict[seq_key] = data_dict["gt"]["pose"][i][0].cpu().numpy()
        gt_pose_dict[f"{seq_key}_trans"] = data_dict["gt"]["trans"][i][0].cpu().numpy()
        gen_pose_dict[seq_key] = data_dict["gen"]["pose"][i][0].cpu().numpy()
        gen_pose_dict[f"{seq_key}_trans"] = data_dict["gen"]["trans"][i][0].cpu().numpy()

        gt_h36m_dict[seq_key] = gt_h36m_all[i]
        gen_h36m_dict[seq_key] = gen_h36m_all[i]

        gen_sev = gen_sevs_list[i]
        gt_labels["key_to_severity"][seq_key] = gt_sev
        gen_labels["key_to_severity"][seq_key] = gen_sev

    if save_to_disk:
        np.savez(rep_dir / f"ground_truth_{rep.lower()}.npz", **gt_pose_dict)
        np.savez(rep_dir / f"generated_{rep.lower()}.npz", **gen_pose_dict)
        np.savez(h36m_dir / "ground_truth_3d_world.npz", **gt_h36m_dict)
        np.savez(h36m_dir / "generated_3d_world.npz", **gen_h36m_dict)

        with open(h36m_dir / "gt_labels.json", "w") as f:
            json.dump(gt_labels, f)
        with open(h36m_dir / "gen_labels.json", "w") as f:
            json.dump(gen_labels, f)
        print(f"Saved Final Test Set datasets to disk at {out_dir}")

    return {
        "gt_pose_dict": gt_pose_dict,
        "gen_pose_dict": gen_pose_dict,
        "gt_h36m_dict": gt_h36m_dict,
        "gen_h36m_dict": gen_h36m_dict,
        "gt_key_to_severity": gt_labels["key_to_severity"],
        "gen_key_to_severity": gen_labels["key_to_severity"],
        "out_dir": out_dir,
        "prior_severities": data_dict.get("prior_severities", []),
        "gen_label_probs": data_dict.get("gen_label_probs", []),
    }


# EVALUATE AND PLOT
def evaluate_and_plot_distributions(
    memory_data,
    min_z_travel=0.5,
    is_joint_model=False,
    step_name="Epoch",
    num_workers=4,
    label_metrics_prefix="eval_labels",
):
    """Orchestrates global MPJAE pre-evaluation, splits datasets, and runs isolated tracks."""
    out_dir = memory_data["out_dir"]
    vis_out_dir = out_dir / f"visualizations_{step_name.replace(' ', '_')}"
    vis_out_dir.mkdir(parents=True, exist_ok=True)

    # MPJAE Evaluation (before splitting into standard and stationary sequences)
    smpl_eval = SMPLEvaluator(fps=30, num_workers=num_workers)
    _, global_mpjae_cache = smpl_eval.evaluate_from_memory(
        memory_data["gt_pose_dict"],
        memory_data["gen_pose_dict"],
        memory_data["gt_key_to_severity"],
        compute_mpjae=True,
        compute_clinical=False,
    )
    plot_smpl_mpjae(global_mpjae_cache, vis_out_dir)

    # Sequence Length Distribution Figures (GT & Synthetic)
    plot_sequence_length_distributions(
        data=memory_data["gt_pose_dict"],
        out_dir=vis_out_dir,
        labels=memory_data["gt_key_to_severity"],
        prefix="gt_",
        dataset_label="Ground Truth Baseline",
    )
    plot_sequence_length_distributions(
        data=memory_data["gen_pose_dict"],
        out_dir=vis_out_dir,
        labels=memory_data["gen_key_to_severity"],
        prefix="gen_",
        dataset_label=step_name,
    )

    # Split data into standard and stationary walking sequences
    standard_data, stationary_data = partition_motion_data(memory_data, min_travel=min_z_travel, disp_mode="planar")

    # Eval standard sequences
    metrics_dict = evaluate_standard_track(standard_data, vis_out_dir, num_workers=num_workers)

    # Eval stationary sequences
    stationary_metrics = evaluate_stationary_track(
        stationary_data, vis_out_dir, num_workers=num_workers, min_travel=min_z_travel
    )
    metrics_dict.update(stationary_metrics)

    # Confusion Matrices + Label Diagnostics (Joint Model only)
    if is_joint_model:
        y_true = [v for k, v in memory_data["gt_key_to_severity"].items() if k.startswith("seq_")]
        y_pred = [v for k, v in memory_data["gen_key_to_severity"].items() if k.startswith("seq_")]
        y_prob = memory_data.get("gen_label_probs") or None
        if y_prob is not None and len(y_prob) != len(y_true):
            y_prob = None

        label_diagnostics = compute_label_diagnostics(y_true, y_pred, y_prob, prefix=label_metrics_prefix)
        metrics_dict.update(label_diagnostics)
        print(f"\n  [Label Diagnostics] {step_name}")
        print(classification_report(y_true, y_pred, labels=[0, 1, 2, 3], zero_division=0, digits=3))
        if y_prob is not None:
            plot_label_roc_curves(y_true, y_prob, vis_out_dir / "label_roc_curves.png")

        plot_label_summary(y_true, y_pred, label_diagnostics, label_metrics_prefix, vis_out_dir / "label_summary.png")

    return metrics_dict, vis_out_dir


def partition_motion_data(memory_data, min_travel=0.5, disp_mode="planar"):
    """Partitions memory_data into standard and stationary subsets using SMPL root translations.

    Computes displacement on SMPL trans to maintain exact consistency with dataloader logic.
    """
    gt_poses = memory_data["gt_pose_dict"]
    gen_poses = memory_data["gen_pose_dict"]

    def _calc_disp(trans):
        if disp_mode == "planar":
            return float(np.linalg.norm(trans[-1, [0, 2]] - trans[0, [0, 2]]))
        elif disp_mode == "euclidean":
            return float(np.linalg.norm(trans[-1] - trans[0]))
        elif disp_mode == "z_axis":
            return float(abs(trans[-1, 2] - trans[0, 2]))

    # Identify valid sequence keys (excluding '_trans' suffix keys)
    seq_keys = [k for k in gt_poses.keys() if not k.endswith("_trans")]

    gt_standard_keys, gt_stat_keys = set(), set()
    gen_standard_keys, gen_stat_keys = set(), set()

    for k in seq_keys:
        # Check Ground Truth displacement
        trans_gt = gt_poses[f"{k}_trans"]
        if _calc_disp(trans_gt) >= min_travel:
            gt_standard_keys.add(k)
        else:
            gt_stat_keys.add(k)

        # Check Generated displacement independently
        if f"{k}_trans" in gen_poses:
            trans_gen = gen_poses[f"{k}_trans"]
            if _calc_disp(trans_gen) >= min_travel:
                gen_standard_keys.add(k)
            else:
                gen_stat_keys.add(k)

    def _filter_dict(src_dict, valid_keys):
        return {k: v for k, v in src_dict.items() if (k in valid_keys or k.replace("_trans", "") in valid_keys)}

    standard_data = {
        "gt_pose_dict": _filter_dict(gt_poses, gt_standard_keys),
        "gen_pose_dict": _filter_dict(gen_poses, gen_standard_keys),
        "gt_h36m_dict": _filter_dict(memory_data["gt_h36m_dict"], gt_standard_keys),
        "gen_h36m_dict": _filter_dict(memory_data["gen_h36m_dict"], gen_standard_keys),
        "gt_key_to_severity": {
            k: memory_data["gt_key_to_severity"][k] for k in gt_standard_keys if k in memory_data["gt_key_to_severity"]
        },
        "gen_key_to_severity": {
            k: memory_data["gen_key_to_severity"][k]
            for k in gen_standard_keys
            if k in memory_data["gen_key_to_severity"]
        },
    }

    stationary_data = {
        "gt_pose_dict": _filter_dict(gt_poses, gt_stat_keys),
        "gen_pose_dict": _filter_dict(gen_poses, gen_stat_keys),
        "gt_h36m_dict": _filter_dict(memory_data["gt_h36m_dict"], gt_stat_keys),
        "gen_h36m_dict": _filter_dict(memory_data["gen_h36m_dict"], gen_stat_keys),
        "gt_key_to_severity": {
            k: memory_data["gt_key_to_severity"][k] for k in gt_stat_keys if k in memory_data["gt_key_to_severity"]
        },
        "gen_key_to_severity": {
            k: memory_data["gen_key_to_severity"][k] for k in gen_stat_keys if k in memory_data["gen_key_to_severity"]
        },
    }

    print(
        f"  [Partition] GT: {len(gt_standard_keys)} standard, {len(gt_stat_keys)} Stationary | "
        f"Gen: {len(gen_standard_keys)} standard, {len(gen_stat_keys)} Stationary ({disp_mode} >= {min_travel}m)"
    )

    return standard_data, stationary_data


def evaluate_standard_track(standard_data, vis_out_dir, num_workers=4):
    """Executes kinematics and clinical evaluation exclusively on mobile sequences."""
    h36m_eval = H36MEvaluator(fps=30, min_z_travel=0.0, num_workers=num_workers)
    gt_h36m_data, _ = h36m_eval.evaluate_from_memory(standard_data["gt_h36m_dict"], standard_data["gt_key_to_severity"])
    gen_h36m_data, _ = h36m_eval.evaluate_from_memory(
        standard_data["gen_h36m_dict"], standard_data["gen_key_to_severity"]
    )

    smpl_eval = SMPLEvaluator(fps=30, num_workers=num_workers)
    _, smpl_cache_data = smpl_eval.evaluate_from_memory(
        standard_data["gt_pose_dict"],
        standard_data["gen_pose_dict"],
        labels=standard_data["gt_key_to_severity"],
        gen_labels=standard_data["gen_key_to_severity"],
        compute_mpjae=False,
        compute_clinical=True,
    )

    comparator = DistributionComparator()
    h36m_dist_df = comparator._format_results_to_dataframe(comparator.compare(gt_h36m_data, gen_h36m_data))

    gt_comp, gen_comp = defaultdict(dict), defaultdict(dict)
    clinical_metrics_map = [
        ("Ankle Bradykinesia", "GT_Ankle_Bradykinesia", "Gen_Ankle_Bradykinesia"),
        ("Spine Rigidity", "GT_Spine_Rigidity", "Gen_Spine_Rigidity"),
        ("Wrist Smoothness AUC", "GT_Wrist_Smoothness_AUC", "Gen_Wrist_Smoothness_AUC"),
    ]

    for sev_key, metrics in smpl_cache_data.get("raw_distributions", {}).items():
        c_key = "overall" if sev_key.lower() == "overall" else sev_key.replace("Class ", "")
        for display_name, gt_k, gen_k in clinical_metrics_map:
            # Guard against unpredicted classes with empty arrays
            if gt_k in metrics and gen_k in metrics and len(metrics[gt_k]) > 0 and len(metrics[gen_k]) > 0:
                gt_comp[c_key][display_name] = np.array(metrics[gt_k])
                gen_comp[c_key][display_name] = np.array(metrics[gen_k])

    smpl_dist_df = comparator._format_results_to_dataframe(comparator.compare(gt_comp, gen_comp))

    plot_pd_feature_comparison_plots(prepare_combined_dataframe(gt_h36m_data, gen_h36m_data), h36m_dist_df, vis_out_dir)
    plot_clinical_metric_distributions(smpl_cache_data, vis_out_dir, distances_df=smpl_dist_df)

    metrics_dict = {
        "eval_metrics_distributions/Mean_Norm_Wasserstein_H36M": float(h36m_dist_df["Norm_Wasserstein"].mean()),
        "eval_metrics_distributions/Mean_KS_H36M": float(h36m_dist_df["KS_Stat"].mean()),
        "eval_metrics_distributions/Mean_Norm_Wasserstein_SMPL": float(smpl_dist_df["Norm_Wasserstein"].mean()),
        "eval_metrics_distributions/Mean_KS_SMPL": float(smpl_dist_df["KS_Stat"].mean()),
        "physical_realism/mean_floating_gt": float(np.nanmean(gt_h36m_data["overall"]["floating"])),
        "physical_realism/mean_floating_gen": float(np.nanmean(gen_h36m_data["overall"]["floating"])),
        "physical_realism/mean_foot_disp_gt": float(np.nanmean(gt_h36m_data["overall"]["mean_stance_displacement"])),
        "physical_realism/mean_foot_disp_gen": float(np.nanmean(gen_h36m_data["overall"]["mean_stance_displacement"])),
    }

    return metrics_dict


def evaluate_stationary_track(stationary_data, vis_out_dir, num_workers=4, min_travel=0.5):
    """Evaluates the 4 stationary metrics and renders the 2x2 comparison overview."""
    n_gt_stat = len([k for k in stationary_data["gt_pose_dict"] if not k.endswith("_trans")])
    n_gen_stat = len([k for k in stationary_data["gen_pose_dict"] if not k.endswith("_trans")])
    has_gen_data = n_gen_stat > 0
    print(f"  [Stationary Track] Evaluating {n_gt_stat} GT vs {n_gen_stat} Generated stationary sequences...")

    h36m_eval = H36MEvaluator(fps=30, min_z_travel=0.0, num_workers=num_workers)
    stat_h36m_gt, _ = h36m_eval.evaluate_from_memory(
        stationary_data["gt_h36m_dict"], stationary_data["gt_key_to_severity"]
    )
    stat_h36m_gen, _ = (
        h36m_eval.evaluate_from_memory(stationary_data["gen_h36m_dict"], stationary_data["gen_key_to_severity"])
        if has_gen_data
        else ({}, {})
    )

    smpl_eval = SMPLEvaluator(fps=30, num_workers=num_workers)
    _, stat_smpl_cache = smpl_eval.evaluate_from_memory(
        stationary_data["gt_pose_dict"],
        stationary_data["gen_pose_dict"],
        labels=stationary_data["gt_key_to_severity"],
        gen_labels=stationary_data["gen_key_to_severity"],
        compute_mpjae=False,
        compute_clinical=True,
    )

    stationary_records = []
    gt_stat_comp, gen_stat_comp = defaultdict(dict), defaultdict(dict)
    stat_raw = stat_smpl_cache.get("raw_distributions", {})

    stat_classes = ["overall"] + sorted([k for k in stat_h36m_gt.keys() if k != "overall"])

    for sev_key in stat_classes:
        cls_name = "Overall" if sev_key == "overall" else f"Class {sev_key}"
        c_comp = "overall" if sev_key == "overall" else str(sev_key)

        # Global Speed (H36M)
        v_gt = stat_h36m_gt[sev_key].get("mean_global_walking_speed", [])
        for x in v_gt:
            stationary_records.append(
                {
                    "Severity Class": cls_name,
                    "Source": "Ground Truth",
                    "Metric": "mean_global_walking_speed",
                    "Value": x,
                }
            )
        gt_stat_comp[c_comp]["Global Walking Speed"] = np.array(v_gt)

        if has_gen_data:
            v_gen = stat_h36m_gen.get(sev_key, {}).get("mean_global_walking_speed", [])
            for x in v_gen:
                stationary_records.append(
                    {
                        "Severity Class": cls_name,
                        "Source": "Generated",
                        "Metric": "mean_global_walking_speed",
                        "Value": x,
                    }
                )
            gen_stat_comp[c_comp]["Global Walking Speed"] = np.array(v_gen)

        # Mean Cadence (H36M)
        c_gt = stat_h36m_gt[sev_key].get("mean_cadence", [])
        for x in c_gt:
            stationary_records.append(
                {"Severity Class": cls_name, "Source": "Ground Truth", "Metric": "mean_cadence", "Value": x}
            )
        gt_stat_comp[c_comp]["Mean Cadence"] = np.array(c_gt)

        if has_gen_data:
            c_gen = stat_h36m_gen.get(sev_key, {}).get("mean_cadence", [])
            for x in c_gen:
                stationary_records.append(
                    {"Severity Class": cls_name, "Source": "Generated", "Metric": "mean_cadence", "Value": x}
                )
            gen_stat_comp[c_comp]["Mean Cadence"] = np.array(c_gen)

        # Ankle Bradykinesia (SMPL)
        smpl_k = "Overall" if sev_key == "overall" else f"Class {sev_key}"
        ab_gt = stat_raw.get(smpl_k, {}).get("GT_Ankle_Bradykinesia", [])
        for x in ab_gt:
            stationary_records.append(
                {"Severity Class": cls_name, "Source": "Ground Truth", "Metric": "ankle_bradykinesia", "Value": x}
            )
        gt_stat_comp[c_comp]["Ankle Bradykinesia"] = np.array(ab_gt)

        if has_gen_data:
            ab_gen = stat_raw.get(smpl_k, {}).get("Gen_Ankle_Bradykinesia", [])
            for x in ab_gen:
                stationary_records.append(
                    {"Severity Class": cls_name, "Source": "Generated", "Metric": "ankle_bradykinesia", "Value": x}
                )
            gen_stat_comp[c_comp]["Ankle Bradykinesia"] = np.array(ab_gen)

        # Wrist Smoothness AUC (SMPL)
        wj_gt = stat_raw.get(smpl_k, {}).get("GT_Wrist_Smoothness_AUC", [])
        for x in wj_gt:
            stationary_records.append(
                {"Severity Class": cls_name, "Source": "Ground Truth", "Metric": "wrist_smoothness_auc", "Value": x}
            )
        gt_stat_comp[c_comp]["Wrist Smoothness AUC"] = np.array(wj_gt)

        if has_gen_data:
            wj_gen = stat_raw.get(smpl_k, {}).get("Gen_Wrist_Smoothness_AUC", [])
            for x in wj_gen:
                stationary_records.append(
                    {"Severity Class": cls_name, "Source": "Generated", "Metric": "wrist_smoothness_auc", "Value": x}
                )
            gen_stat_comp[c_comp]["Wrist Smoothness AUC"] = np.array(wj_gen)

    # Compute distances ONLY if Generated data is available
    stat_distances_df = None
    stat_metrics_logged = {}
    if has_gen_data:
        # Normalized energy distance + GT-vs-GT noise floor per metric (unified "overall" stationary set)
        comparator = DistributionComparator()
        stat_rows = [
            {
                "Severity": "Overall",
                "Metric": metric,
                "Norm_Energy": comparator.compute_standardized_energy(
                    gt_samples, gen_stat_comp["overall"].get(metric, np.array([]))
                ),
                "Norm_Energy_Noise_Floor": comparator.compute_energy_noise_floor(gt_samples),
            }
            for metric, gt_samples in gt_stat_comp["overall"].items()
        ]
        stat_distances_df = pd.DataFrame(stat_rows)
        stat_metrics_logged = {
            "eval_stationary/Mean_Norm_Energy_Distance": float(stat_distances_df["Norm_Energy"].mean()),
            "eval_stationary/Norm_Energy_Noise_Floor": float(stat_distances_df["Norm_Energy_Noise_Floor"].mean()),
        }
    else:
        print(
            "  [Stationary Track] Generated stationary data is empty (e.g. initial baseline). Omitting distance "
            "calculation."
        )

    plot_stationary_sequence_eval_metrics(stationary_records, stat_distances_df, vis_out_dir, min_travel=min_travel)

    return stat_metrics_logged
