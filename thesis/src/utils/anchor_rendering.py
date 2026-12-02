"""Renders the anchor sequences (fixed example walks) during validation: kinematic plots and 3-way GIFs."""

import os

import numpy as np
import torch
from joblib import Parallel, delayed

from thesis.src.generate_prior import generate_motion_prior
from thesis.src.utils.geometry_utils import batched_forward_to_h36m
from thesis.src.utils.pipeline_utils import unpack_inference_outputs
from thesis.src.utils.rendering.render_h36m_gif import render_three_way_gif
from thesis.src.utils.visualization_utils import plot_anchor_kinematics_1d


def render_anchor_gifs(
    anchors, pl_module, is_joint_model, vis_dir, smpl_model, h36m_regressor, display_epoch, paper=False
):
    """Runs inference on the anchor sequences, then renders the videos and the 1D kinematic plots.

    `paper=True` gives the thesis style: no titles inside the figures, report names, A4 width and the autoregressive
    window boundaries marked.
    """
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
