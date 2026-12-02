"""Converts generated sequences to SMPL / H36M files and evaluates them: walking and stationary tracks."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import classification_report
from smplx.body_models import SMPL

from thesis.src.evaluate_distributions import DistributionComparator
from thesis.src.evaluate_h36m import H36MEvaluator
from thesis.src.evaluate_smpl import SMPLEvaluator
from thesis.src.paths import H36M_REGRESSOR_PATH, SMPL_MODEL_PATH
from thesis.src.utils.geometry_utils import batched_forward_to_h36m
from thesis.src.utils.label_metrics import compute_label_diagnostics, plot_label_roc_curves, plot_label_summary
from thesis.src.utils.visualization_utils import (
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
    smpl_model = SMPL(model_path=SMPL_MODEL_PATH, num_betas=10).eval().to(device)
    h36m_regressor = torch.tensor(np.load(H36M_REGRESSOR_PATH), dtype=torch.float32).to(device)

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
