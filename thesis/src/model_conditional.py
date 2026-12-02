"""Class-conditional flow-matching model of walks (PyTorch Lightning module).

The model learns a velocity field that moves a prior sample x_0 to a real walk x_1. The observed prefix frames
stay fixed. `model.generation_mode` sets how walks are generated: `one_shot` produces the whole padded
sequence at once, `ar_rollout` produces one window after another from the previous one. Sampling integrates
the learned flow with Euler steps. Validation logs the joint angle error, the translation error and the
distribution distances that select the checkpoint.
"""

import math

import numpy as np
import pytorch_lightning as pl
import torch
import torch.nn.functional as F

from thesis.src.backbone_spatiotemporal import SpatioTemporalBackbone
from thesis.src.dataloader import MotionNormalizer
from thesis.src.evaluate_smpl import SMPLEvaluator
from thesis.src.loss import JOINT_MPJAE_WEIGHTS, KinematicWeightedPoseLoss
from thesis.src.model_backbones import (
    ConditionalBaselineBackbone,
    FlowHead,
    add,
    generate_x0,
    mask,
    mul,
    sub,
)
from thesis.src.utils.selection_metrics import SelectionMetricTracker


class ConditionalBaselineModel(pl.LightningModule):
    """Flow-matching model of walks, conditioned on the severity class.

    Args:
        cfg: Experiment config (see protocol.yaml). The `model`, `data`, `windowing`, `training` and `sampling`
            sections are used.
    """

    def __init__(self, cfg):
        super().__init__()
        self.save_hyperparameters(ignore=["cfg", "normalizer"])
        self.save_hyperparameters({"cfg": cfg, "kinematic_weights": JOINT_MPJAE_WEIGHTS})
        self.cfg = cfg
        self.num_workers = cfg["training"].get("num_workers", 4)
        self.fps = 30

        # Normalization and representation attributes
        self.normalizer: MotionNormalizer = cfg.get("normalizer", None)
        default_norm = cfg["data"].get("normalize", False)
        self.normalize_pose = cfg["data"].get("normalize_pose", default_norm)
        self.normalize_trans = cfg["data"].get("normalize_trans", default_norm)
        self.normalize = self.normalize_pose or self.normalize_trans
        self.root_representation = cfg["data"].get("root_representation", "absolute")
        self.pose_loss_scale = cfg["training"].get("pose_loss_scale", 5.0)
        self.mag_loss_weight = cfg["training"].get("mag_loss_weight", 0.0)

        self.gen_mode = cfg["model"].get("generation_mode", "ar_rollout")
        self.lr = cfg["training"].get("learning_rate", 0.001)
        self.alpha_trans = cfg["training"].get("alpha_trans", 0.15)
        self.alpha_label = cfg["training"].get("alpha_label", 0.50)
        self.track_branch_grads = cfg["training"].get("track_branch_grads", False)
        self.num_steps = cfg["sampling"].get("num_steps", 100)

        # Gradient spike guard: skip optimizer steps whose (pre-clip) grad norm is non-finite or exceeds
        # factor x the median of recent norms. 0 / None = off (the ablations ran without it)
        self.grad_spike_factor = cfg["training"].get("grad_spike_factor", 0.0) or 0.0
        self.grad_spike_window = cfg["training"].get("grad_spike_window", 200)
        self.grad_spike_patience = cfg["training"].get("grad_spike_patience", 100)
        self._recent_grad_norms = []
        self._consecutive_skips = 0

        self.AR_window_size = cfg["windowing"].get("total_window_size", 60)
        self.prefix_len = cfg["windowing"].get("prefix_length", 15)
        self.prior_noise_scale = cfg["training"].get("prior_noise_scale", 1.0)
        self.prior_type = cfg["training"].get("prior_type", "standard")
        self.use_cumsum_prior = cfg["training"].get("use_cumsum_prior", False)
        self.prefix_noise_std = cfg["training"].get("prefix_noise_std", 0.05)

        hidden_dim = cfg["model"].get("hidden_dim", 1024)
        class_embed_dim = cfg["model"].get("class_embed_dim", 64)
        time_embed_dim = cfg["model"].get("time_embed_dim", 64)

        self.backbone_type = cfg["model"].get("backbone_type", "mlp")
        if self.backbone_type == "spatiotemporal":
            self.backbone = SpatioTemporalBackbone(cfg)
            self.flow_head = None
        else:
            self.backbone = ConditionalBaselineBackbone(cfg, hidden_dim, class_embed_dim, time_embed_dim)
            self.flow_head = FlowHead(
                hidden_dim, self.backbone.seq_len, self.backbone.num_joints, self.backbone.pose_dim
            )

        self.evaluator = SMPLEvaluator(num_workers=self.num_workers)

        # Checkpoint selection: macro W1 over classes 0-2 (H36M + SMPL features)
        # + class-3 normalized energy distance monitor
        self.selection_tracker = SelectionMetricTracker(min_travel=cfg["windowing"].get("min_z_travel", 0.5))

        self.pose_loss_fn = KinematicWeightedPoseLoss(
            scale_factor=self.pose_loss_scale,
            pose_dim=self.backbone.pose_dim,
            use_kinematic_weights=cfg["training"].get("kinematic_pose_weights", True),
        )

    def forward(self, x_tau_dict, tau, severity_score, cond_mask=None, pad_mask=None):
        """Predicts the velocity field of a noisy motion state.

        Args:
            x_tau_dict: Noisy state {"pose", "trans"} at flow time `tau`.
            tau: Flow time, shape (B,).
            severity_score: Class of the walk, shape (B,).
            cond_mask: Optional (B, T) mask, True on the observed prefix frames.
            pad_mask: Optional (B, T) mask, True on padded frames.
        """
        if self.flow_head is None:
            return self.backbone(x_tau_dict, tau, severity_score, cond_mask=cond_mask, pad_mask=pad_mask)
        shared_latent = self.backbone(x_tau_dict, tau, severity_score)
        return self.flow_head(shared_latent)

    def _compute_ar_rollout_loss(self, batch):
        """Flow-matching loss for autoregressive training on one window.

        The first `prefix_length` frames of the window are observed and stay fixed; the rest is generated.

        Returns:
            Tuple (pose loss, translation loss) over the generated frames.
        """
        if not self.normalize_trans and self.root_representation == "absolute":
            anchor_trans = batch["trans"][:, 0:1, :].clone()
            anchor_trans[:, :, 1] = 0.0
            trans_input = batch["trans"] - anchor_trans
        else:
            trans_input = batch["trans"]

        x_1 = {"pose": batch["pose"], "trans": trans_input}
        severity_score = batch["severity"]
        batch_size = severity_score.shape[0]

        M_cond = batch["cond_mask"]
        M_targ = ~M_cond

        x_0 = generate_x0(
            x_1,
            self.prefix_len,
            self.prior_noise_scale,
            use_cumsum=self.use_cumsum_prior,
            normalize_pose=self.normalize_pose,
            normalize_trans=self.normalize_trans,
            root_representation=self.root_representation,
            prior_type=self.prior_type,
        )
        tau = torch.rand(batch_size, 1, device=self.device)

        # Adaptive prefix noise: scales with prefix std so stationary prefixes aren't turned into movers
        pose_std = torch.clamp(x_1["pose"][:, : self.prefix_len].std(dim=1, keepdim=True), min=0.02, max=1.0)
        trans_std = torch.clamp(x_1["trans"][:, : self.prefix_len].std(dim=1, keepdim=True), min=0.02, max=1.0)
        x_1_noisy = {
            "pose": x_1["pose"] + torch.randn_like(x_1["pose"]) * (self.prefix_noise_std * pose_std),
            "trans": x_1["trans"] + torch.randn_like(x_1["trans"]) * (self.prefix_noise_std * trans_std),
        }

        # Define x_tau: (x_1 + eps) * M_cond + ((1 - tau) * x_0 + tau * x_1) * M_targ
        x_tau_cond = mask(x_1_noisy, M_cond)
        x_tau_targ = mask(add(mul(x_0, 1 - tau), mul(x_1, tau)), M_targ)
        x_tau = add(x_tau_cond, x_tau_targ)

        # Target Vector Field: (x_1 - x_0) * M_targ
        u_true = mask(sub(x_1, x_0), M_targ)

        # Predict and compute loss
        v_pred = self(x_tau, tau, severity_score, cond_mask=M_cond, pad_mask=None)
        v_pred_masked = mask(v_pred, M_targ)

        _, _, trans_dim = v_pred["trans"].shape
        valid_trans_elements = M_targ.sum() * trans_dim + 1e-8

        loss_pose = self.pose_loss_fn(v_pred_masked["pose"], u_true["pose"], M_targ)
        loss_trans = F.mse_loss(v_pred_masked["trans"], u_true["trans"], reduction="sum") / valid_trans_elements

        # L1 velocity magnitude consistency penalty on root translation to prevent speed/step shrinkage
        if self.mag_loss_weight > 0 and M_targ.any():
            loss_trans = loss_trans + self.mag_loss_weight * F.l1_loss(
                torch.norm(v_pred_masked["trans"], p=2, dim=-1)[M_targ],
                torch.norm(u_true["trans"], p=2, dim=-1)[M_targ],
            )

        self._log_vector_field_diagnostics(v_pred_masked, u_true)

        return loss_pose, loss_trans

    def _compute_one_shot_loss(self, batch):
        """Flow-matching loss for one-shot training on a whole padded sequence.

        The observed prefix and the padding stay fixed.

        Returns:
            Tuple (pose loss, translation loss) over the generated frames.
        """
        x_1 = {"pose": batch["pose"], "trans": batch["trans"]}
        severity_score = batch["severity"]
        batch_size = severity_score.shape[0]

        M_cond = batch["cond_mask"]
        M_pad = batch["pad_mask"]
        M_static = M_cond | M_pad
        M_targ = ~M_static

        x_0 = generate_x0(
            x_1,
            self.prefix_len,
            self.prior_noise_scale,
            use_cumsum=self.use_cumsum_prior,
            normalize_pose=self.normalize_pose,
            normalize_trans=self.normalize_trans,
            root_representation=self.root_representation,
            prior_type=self.prior_type,
        )
        tau = torch.rand(batch_size, 1, device=self.device)

        # Define x_tau: x_1 * M_static + ((1 - tau) * x_0 + tau * x_1) * M_targ
        x_tau_static = mask(x_1, M_static)
        x_tau_targ = mask(add(mul(x_0, 1 - tau), mul(x_1, tau)), M_targ)
        x_tau = add(x_tau_static, x_tau_targ)

        # Target Vector Field: (x_1 - x_0) * M_targ
        u_true = mask(sub(x_1, x_0), M_targ)

        v_pred = self(x_tau, tau, severity_score, cond_mask=M_cond, pad_mask=M_pad)
        v_pred_masked = mask(v_pred, M_targ)

        _, _, trans_dim = v_pred["trans"].shape
        valid_trans_elements = M_targ.sum() * trans_dim + 1e-8

        loss_pose = self.pose_loss_fn(v_pred_masked["pose"], u_true["pose"], M_targ)
        loss_trans = F.mse_loss(v_pred_masked["trans"], u_true["trans"], reduction="sum") / valid_trans_elements

        # L1 velocity magnitude consistency penalty on root translation to prevent speed/step shrinkage
        if self.mag_loss_weight > 0 and M_targ.any():
            loss_trans = loss_trans + self.mag_loss_weight * F.l1_loss(
                torch.norm(v_pred_masked["trans"], p=2, dim=-1)[M_targ],
                torch.norm(u_true["trans"], p=2, dim=-1)[M_targ],
            )

        self._log_vector_field_diagnostics(v_pred_masked, u_true)

        return loss_pose, loss_trans

    def training_step(self, batch, batch_idx):
        """Trains on one batch with (1 - alpha_trans) * pose loss + alpha_trans * translation loss."""
        if self.gen_mode == "one_shot":
            loss_pose, loss_trans = self._compute_one_shot_loss(batch)
        elif self.gen_mode == "ar_rollout":
            loss_pose, loss_trans = self._compute_ar_rollout_loss(batch)

        loss_total = ((1.0 - self.alpha_trans) * loss_pose) + (self.alpha_trans * loss_trans)

        if self.track_branch_grads:
            self._log_separate_gradient_norms(loss_pose, loss_trans)

        current_lr = self.optimizers().param_groups[0]["lr"]
        self.log("train/lr", current_lr, on_step=False, on_epoch=True)
        self.log("train/loss_pose", loss_pose, on_step=False, on_epoch=True)
        self.log("train/loss_trans", loss_trans, on_step=False, on_epoch=True)
        self.log("train/loss_total", loss_total, on_step=False, on_epoch=True)
        return loss_total

    def solve_ODE(self, x_tau, severity_score, M_targ, num_steps=100, cond_mask=None, pad_mask=None):
        """Integrates the flow from the prior sample to a walk with Euler steps.

        Only the frames in `M_targ` move, so the observed prefix and the padding do not drift. Also logs how curved
        the path is (arc length divided by chord length).

        Args:
            x_tau: Starting state {"pose", "trans"} (flow time 0).
            severity_score: Class of the walk, shape (B,).
            M_targ: Boolean mask (B, T) of the frames to generate.
            num_steps: Number of Euler steps.
            cond_mask: Optional (B, T) mask of the observed prefix frames.
            pad_mask: Optional (B, T) mask of padded frames.

        Returns:
            State at flow time 1.
        """
        batch_size = x_tau["pose"].shape[0]
        dt = 1.0 / num_steps

        # Track starting positions
        p_start = x_tau["pose"].clone()
        t_start = x_tau["trans"].clone()

        p_arc_len = torch.zeros(batch_size, device=self.device)
        t_arc_len = torch.zeros(batch_size, device=self.device)

        for step in range(num_steps):
            tau = step * dt
            tau_tensor = torch.full((batch_size, 1), tau, device=self.device)

            v_pred = self(x_tau, tau_tensor, severity_score, cond_mask=cond_mask, pad_mask=pad_mask)
            v_pred_masked = mask(v_pred, M_targ)

            delta_x = mul(v_pred_masked, torch.tensor([dt], device=self.device))
            x_tau = add(x_tau, delta_x)

            # Accumulate Arc lengths separately
            p_arc_len += torch.norm(delta_x["pose"].reshape(batch_size, -1), p=2, dim=-1)
            t_arc_len += torch.norm(delta_x["trans"].reshape(batch_size, -1), p=2, dim=-1)

        # Compute Chord lengths
        p_chord_len = torch.norm((x_tau["pose"] - p_start).reshape(batch_size, -1), p=2, dim=-1)
        t_chord_len = torch.norm((x_tau["trans"] - t_start).reshape(batch_size, -1), p=2, dim=-1)

        self.log("diag/curv_ratio_pose", (p_arc_len / (p_chord_len + 1e-8)).mean(), on_step=False, on_epoch=True)
        self.log("diag/curv_ratio_trans", (t_arc_len / (t_chord_len + 1e-8)).mean(), on_step=False, on_epoch=True)

        return x_tau

    def _run_ar_inference(self, batch, num_steps=100, generator=None):
        """Generates target sequence autoregressively and maps to physical space."""
        true_dict = {"pose": batch["pose"], "trans": batch["trans"]}
        severity_score = batch["severity"]
        batch_size = severity_score.shape[0]
        max_seq_length = batch["seq_len"].max().item()

        gen_pose = true_dict["pose"][:, : self.prefix_len]
        gen_trans = true_dict["trans"][:, : self.prefix_len]
        num_joints, pose_dim = gen_pose.shape[2], gen_pose.shape[3]

        M_cond = torch.zeros((batch_size, self.AR_window_size), dtype=torch.bool, device=self.device)
        M_cond[:, : self.prefix_len] = True
        M_targ = ~M_cond

        while gen_pose.shape[1] < max_seq_length:
            # Create new window with prefix from last (generated) frames
            window_pose = torch.zeros((batch_size, self.AR_window_size, num_joints, pose_dim), device=self.device)
            window_trans = torch.zeros((batch_size, self.AR_window_size, 3), device=self.device)

            window_pose[:, : self.prefix_len] = gen_pose[:, -self.prefix_len :]

            # Anchor translation when using absolute coordinates
            if not self.normalize_trans and self.root_representation == "absolute":
                anchor_trans = gen_trans[:, -self.prefix_len : -self.prefix_len + 1].clone()
                anchor_trans[:, :, 1] = 0.0
                window_trans[:, : self.prefix_len] = gen_trans[:, -self.prefix_len :] - anchor_trans
            else:
                window_trans[:, : self.prefix_len] = gen_trans[:, -self.prefix_len :]

            x1_window = {"pose": window_pose, "trans": window_trans}

            x0_window = generate_x0(
                x1_window,
                self.prefix_len,
                self.prior_noise_scale,
                generator=generator,
                use_cumsum=self.use_cumsum_prior,
                normalize_pose=self.normalize_pose,
                normalize_trans=self.normalize_trans,
                root_representation=self.root_representation,
                prior_type=self.prior_type,
            )
            x_tau = add(mask(x1_window, M_cond), mask(x0_window, M_targ))

            x1 = self.solve_ODE(x_tau, severity_score, M_targ, num_steps, cond_mask=M_cond, pad_mask=None)

            if not self.normalize_trans and self.root_representation == "absolute":
                new_trans = x1["trans"][:, self.prefix_len :] + anchor_trans
            else:
                new_trans = x1["trans"][:, self.prefix_len :]

            gen_pose = torch.cat([gen_pose, x1["pose"][:, self.prefix_len :]], dim=1)
            gen_trans = torch.cat([gen_trans, new_trans], dim=1)

        # Denormalize features back to physical space if normalized
        gen_pose = gen_pose[:, :max_seq_length]
        gen_trans = gen_trans[:, :max_seq_length]
        if self.normalize_pose and self.normalizer is not None:
            gen_pose = self.normalizer.denormalize_pose(gen_pose)
        if self.normalize_trans and self.normalizer is not None:
            gen_trans = self.normalizer.denormalize_trans(gen_trans)

        # Integrate velocities into global positions if using velocity representation
        if self.root_representation == "velocity":
            gen_trans = torch.cumsum(gen_trans, dim=1)
            gen_trans = gen_trans + batch["root_pos_0"].unsqueeze(1)

        return gen_pose[:, :max_seq_length], gen_trans[:, :max_seq_length]

    def _run_oneshot_inference(self, batch, num_steps=100, x_0=None, generator=None):
        """Generates target sequence globally and maps to physical space."""
        true_dict = {"pose": batch["pose"], "trans": batch["trans"]}
        severity_score = batch["severity"]

        M_cond = batch["cond_mask"]
        M_pad = batch["pad_mask"]
        M_static = M_cond | M_pad
        M_targ = ~M_static

        if x_0 is None:
            x_0 = generate_x0(
                true_dict,
                self.prefix_len,
                self.prior_noise_scale,
                generator=generator,
                use_cumsum=self.use_cumsum_prior,
                normalize_pose=self.normalize_pose,
                normalize_trans=self.normalize_trans,
                root_representation=self.root_representation,
                prior_type=self.prior_type,
            )

        x_tau = add(mask(true_dict, M_static), mask(x_0, M_targ))
        gen_dict = self.solve_ODE(x_tau, severity_score, M_targ, num_steps, cond_mask=M_cond, pad_mask=M_pad)

        gen_pose = gen_dict["pose"]
        gen_trans = gen_dict["trans"]

        # Denormalize features back to physical space if normalized
        if self.normalize_pose and self.normalizer is not None:
            gen_pose = self.normalizer.denormalize_pose(gen_pose)
        if self.normalize_trans and self.normalizer is not None:
            gen_trans = self.normalizer.denormalize_trans(gen_trans)

        # Integrate velocities into global positions if using velocity representation
        if self.root_representation == "velocity":
            gen_trans = torch.cumsum(gen_trans, dim=1)
            gen_trans = gen_trans + batch["root_pos_0"].unsqueeze(1)

        return gen_pose, gen_trans

    def _compute_window_ar_metrics(self, batch, gen_pose, gen_trans):
        """Computes per-window MPJAE and Translation MSE across sequence windows."""
        seq_lens = batch["seq_len"]
        step_size = self.AR_window_size - self.prefix_len
        prefix_len = self.prefix_len
        metrics = {}

        # Window 0: [prefix_len : prefix_len + step_size]
        w0_end = prefix_len + step_size
        w0_mask = seq_lens >= w0_end
        if w0_mask.any():
            w0_gt_p = batch["pose"][w0_mask, prefix_len:w0_end].cpu()
            w0_gen_p = gen_pose[w0_mask, prefix_len:w0_end].cpu()
            metrics["val/mpjae_win0_deg"] = self.evaluator.compute_mpjae(w0_gt_p, w0_gen_p) * (180.0 / math.pi)

            w0_gt_t = batch["trans"][w0_mask, prefix_len:w0_end]
            w0_gen_t = gen_trans[w0_mask, prefix_len:w0_end]
            metrics["val/trans_mse_win0"] = F.mse_loss(w0_gen_t, w0_gt_t)

        # Window 1: [prefix_len + step_size : prefix_len + 2 * step_size]
        w1_end = prefix_len + 2 * step_size
        w1_mask = seq_lens >= w1_end
        if w1_mask.any():
            w1_start = prefix_len + step_size
            w1_gt_p = batch["pose"][w1_mask, w1_start:w1_end].cpu()
            w1_gen_p = gen_pose[w1_mask, w1_start:w1_end].cpu()
            metrics["val/mpjae_win1_deg"] = self.evaluator.compute_mpjae(w1_gt_p, w1_gen_p) * (180.0 / math.pi)

            w1_gt_t = batch["trans"][w1_mask, w1_start:w1_end]
            w1_gen_t = gen_trans[w1_mask, w1_start:w1_end]
            metrics["val/trans_mse_win1"] = F.mse_loss(w1_gen_t, w1_gt_t)

        # Last Window: terminal window per sequence for sequences with >= 2 windows
        last_gt_p, last_gen_p = [], []
        last_gt_t, last_gen_t = [], []
        for i in range(batch["pose"].shape[0]):
            length = seq_lens[i].item()
            n_wins = (length - prefix_len) // step_size
            if n_wins >= 2:
                w_start = prefix_len + (n_wins - 1) * step_size
                w_end = w_start + step_size
                last_gt_p.append(batch["pose"][i : i + 1, w_start:w_end])
                last_gen_p.append(gen_pose[i : i + 1, w_start:w_end])
                last_gt_t.append(batch["trans"][i : i + 1, w_start:w_end])
                last_gen_t.append(gen_trans[i : i + 1, w_start:w_end])

        if len(last_gt_p) > 0:
            last_gt_p_cat = torch.cat(last_gt_p, dim=0).cpu()
            last_gen_p_cat = torch.cat(last_gen_p, dim=0).cpu()
            metrics["val/mpjae_last_win_deg"] = self.evaluator.compute_mpjae(last_gt_p_cat, last_gen_p_cat) * (
                180.0 / math.pi
            )

            last_gt_t_cat = torch.cat(last_gt_t, dim=0)
            last_gen_t_cat = torch.cat(last_gen_t, dim=0)
            metrics["val/trans_mse_last_win"] = F.mse_loss(last_gen_t_cat, last_gt_t_cat)

        return metrics

    def validation_step(self, batch, batch_idx):
        """Validation step comparing physical outputs against ground truth."""
        seq_len = batch["seq_len"]
        batch_size = batch["severity"].shape[0]

        if self.gen_mode == "one_shot":
            gen_pose, gen_trans = self._run_oneshot_inference(batch, self.num_steps)
        elif self.gen_mode == "ar_rollout":
            gen_pose, gen_trans = self._run_ar_inference(batch, self.num_steps)

        # Denormalize batch ground truth if normalized
        gt_pose = batch["pose"]
        gt_trans = batch["trans"]
        if self.normalize_pose and self.normalizer is not None:
            gt_pose = self.normalizer.denormalize_pose(gt_pose)
        if self.normalize_trans and self.normalizer is not None:
            gt_trans = self.normalizer.denormalize_trans(gt_trans)

        # Integrate velocities into global positions if using velocity representation
        if self.root_representation == "velocity":
            gt_trans = torch.cumsum(gt_trans, dim=1)
            gt_trans = gt_trans + batch["root_pos_0"].unsqueeze(1)

        gt_pose_list, gen_pose_list, gt_trans_list, gen_trans_list = [], [], [], []
        for i in range(batch_size):
            length = seq_len[i].item()
            gt_pose_list.append(gt_pose[i : i + 1, self.prefix_len : length])
            gen_pose_list.append(gen_pose[i : i + 1, self.prefix_len : length])
            gt_trans_list.append(gt_trans[i : i + 1, self.prefix_len : length])
            gen_trans_list.append(gen_trans[i : i + 1, self.prefix_len : length])

        gt_pose_flat = torch.cat(gt_pose_list, dim=1).cpu()
        gen_pose_flat = torch.cat(gen_pose_list, dim=1).cpu()
        gt_trans_flat = torch.cat(gt_trans_list, dim=1)
        gen_trans_flat = torch.cat(gen_trans_list, dim=1)

        val_mpjae_deg = self.evaluator.compute_mpjae(gt_pose_flat, gen_pose_flat) * (180.0 / math.pi)
        val_trans_mse = F.mse_loss(gen_trans_flat, gt_trans_flat)

        self.log("val/mpjae_deg", val_mpjae_deg, on_step=False, on_epoch=True, sync_dist=True)
        self.log("val/trans_mse", val_trans_mse, on_step=False, on_epoch=True, sync_dist=True)

        # Conditional model: generated label equals the conditioning label
        self._track_distribution_batch(batch, gt_pose, gen_pose, gt_trans, gen_trans, batch["severity"])

        # Compute temporal window metrics for both AR and One-Shot
        gt_batch = {"pose": gt_pose, "trans": gt_trans, "seq_len": seq_len}
        for k, v in self._compute_window_ar_metrics(gt_batch, gen_pose, gen_trans).items():
            self.log(k, v, on_step=False, on_epoch=True, sync_dist=True)

        return val_mpjae_deg

    def _track_distribution_batch(self, batch, gt_pose, gen_pose, gt_trans, gen_trans, gen_sev):
        if self.trainer.sanity_checking:
            return
        self.selection_tracker.add_batch(
            gt_pose,
            gen_pose,
            gt_trans,
            gen_trans,
            batch["seq_len"],
            batch["severity"],
            gen_sev,
            keys=batch.get("key"),
        )

    def on_validation_epoch_start(self):
        """Clears the distribution tracker."""
        self.selection_tracker.reset()

    def on_validation_epoch_end(self):
        """Logs the distribution-distance metrics that drive checkpoint selection."""
        if self.trainer.sanity_checking:
            return
        for k, v in self.selection_tracker.compute(prefix="val_dist").items():
            self.log(k, float(v), on_step=False, on_epoch=True)
        self.selection_tracker.reset()

    def configure_optimizers(self):
        """Adam with a linear warm-up followed by cosine decay of the learning rate (per epoch)."""
        optimizer = torch.optim.Adam(self.parameters(), lr=self.lr)

        max_epochs = self.cfg["training"].get("epochs", 1000)
        warmup_epochs = self.cfg["training"].get("warmup_epochs", 30)
        eta_min = self.cfg["training"].get("eta_min", 6e-5)

        warmup_scheduler = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.1, total_iters=warmup_epochs)

        cosine_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max_epochs - warmup_epochs, eta_min=eta_min
        )

        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer,
            schedulers=[warmup_scheduler, cosine_scheduler],
            milestones=[warmup_epochs],
        )

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "epoch",
                "frequency": 1,
            },
        }

    def on_before_optimizer_step(self, optimizer):
        """Logs total parameter gradient norm (before clipping) and applies the gradient spike guard.

        Clipping alone does not stop a spike: Adam normalizes the clipped gradient per parameter, so a step in a
        corrupted direction still moves the weights by about the full learning rate. Skipped steps set every grad
        to None, which Adam treats as "no update" (moments and step counts untouched).
        """
        params = [p for p in self.parameters() if p.grad is not None]
        if not params:
            return
        grad_norm_total = torch.linalg.vector_norm(
            torch.stack([torch.linalg.vector_norm(p.grad.detach()) for p in params])
        )
        self.log("train/grad_norm_total", grad_norm_total, on_step=False, on_epoch=True)
        self.log("train/grad_norm_max", grad_norm_total, on_step=False, on_epoch=True, reduce_fx="max")

        if not self.grad_spike_factor:
            return
        norm = grad_norm_total.item()
        history = self._recent_grad_norms
        warm = len(history) >= min(50, self.grad_spike_window)
        is_spike = not math.isfinite(norm) or (warm and norm > self.grad_spike_factor * float(np.median(history)))
        self.log("train/skipped_steps", float(is_spike), on_step=False, on_epoch=True, reduce_fx="sum")
        if is_spike:
            for p in params:
                p.grad = None
            # Every step skipped = the weights are frozen in a diverged state: stop and test the best checkpoint
            self._consecutive_skips += 1
            if self._consecutive_skips >= self.grad_spike_patience and not self.trainer.should_stop:
                print(
                    f"[Spike guard] {self._consecutive_skips} consecutive steps skipped at step "
                    f"{self.global_step}: training diverged, stopping"
                )
                self.trainer.should_stop = True
            return
        self._consecutive_skips = 0
        history.append(norm)
        if len(history) > self.grad_spike_window:
            history.pop(0)

    def _log_vector_field_diagnostics(self, v_pred_masked, u_true):
        """Logs vector field magnitude and directional cosine similarity diagnostics."""
        with torch.no_grad():
            batch_size = v_pred_masked["pose"].shape[0]

            # Pose diagnostics
            v_pose_mag = torch.norm(v_pred_masked["pose"], p=2, dim=-1).mean()
            u_pose_mag = torch.norm(u_true["pose"], p=2, dim=-1).mean()
            self.log("diag/v_pose_mag", v_pose_mag, on_step=False, on_epoch=True)
            self.log("diag/u_pose_mag", u_pose_mag, on_step=False, on_epoch=True)

            v_pose_flat = v_pred_masked["pose"].reshape(batch_size, -1)
            u_pose_flat = u_true["pose"].reshape(batch_size, -1)
            pose_cos_sim = F.cosine_similarity(v_pose_flat, u_pose_flat, dim=-1).mean()
            self.log("diag/pose_cos_sim", pose_cos_sim, on_step=False, on_epoch=True)

            # Translation diagnostics
            v_trans_mag = torch.norm(v_pred_masked["trans"], p=2, dim=-1).mean()
            u_trans_mag = torch.norm(u_true["trans"], p=2, dim=-1).mean()
            self.log("diag/v_trans_mag", v_trans_mag, on_step=False, on_epoch=True)
            self.log("diag/u_trans_mag", u_trans_mag, on_step=False, on_epoch=True)

            v_trans_flat = v_pred_masked["trans"].reshape(batch_size, -1)
            u_trans_flat = u_true["trans"].reshape(batch_size, -1)
            trans_cos_sim = F.cosine_similarity(v_trans_flat, u_trans_flat, dim=-1).mean()
            self.log("diag/trans_cos_sim", trans_cos_sim, on_step=False, on_epoch=True)

            backbone = getattr(self.backbone, "_orig_mod", self.backbone)
            if hasattr(backbone, "_last_cond_stats") and backbone._last_cond_stats:
                for k, v in backbone._last_cond_stats.items():
                    self.log(k, v, on_step=False, on_epoch=True)

    def _log_separate_gradient_norms(self, loss_pose, loss_trans):
        """Logs L2 gradient norms for pose and translation losses separately."""
        params = [p for p in self.parameters() if p.requires_grad]
        grads_pose = torch.autograd.grad(loss_pose, params, retain_graph=True, allow_unused=True)
        grad_norm_pose = torch.sqrt(sum(g.detach().norm(2) ** 2 for g in grads_pose if g is not None))
        grads_trans = torch.autograd.grad(loss_trans, params, retain_graph=True, allow_unused=True)
        grad_norm_trans = torch.sqrt(sum(g.detach().norm(2) ** 2 for g in grads_trans if g is not None))

        self.log("train/grad_norm_pose", grad_norm_pose, on_step=False, on_epoch=True)
        self.log("train/grad_norm_trans", grad_norm_trans, on_step=False, on_epoch=True)

    def on_save_checkpoint(self, checkpoint):
        """Strips '_orig_mod.' prefixes added by torch.compile before saving."""
        state_dict = checkpoint.get("state_dict", {})
        cleaned_state_dict = {k.replace("._orig_mod.", "."): v for k, v in state_dict.items()}
        checkpoint["state_dict"] = cleaned_state_dict

    def on_load_checkpoint(self, checkpoint):
        """Matches checkpoint keys to this model, compiled or not.

        Checkpoints are saved without '_orig_mod.' prefixes. When training resumes into a model whose backbone is
        already torch.compile'd (trainer.fit(ckpt_path=...)), the prefix is added back so the keys match.
        """
        own_keys = set(self.state_dict().keys())

        def match(key):
            key = key.replace("._orig_mod.", ".")
            compiled = key.replace("backbone.", "backbone._orig_mod.", 1)
            return compiled if (key not in own_keys and compiled in own_keys) else key

        checkpoint["state_dict"] = {match(k): v for k, v in checkpoint.get("state_dict", {}).items()}
