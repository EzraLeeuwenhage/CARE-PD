"""Joint gait-severity model: generates a walk and its severity class together.

The motion follows the flow of the conditional model. The class follows a jump process on the four classes
(see `ctmc_jump_step`), driven by a second head on the same latent vector. Both are trained together. The
class can also be fixed to the true one, to generate only the motion (`force_joint_conditioning`).
"""

import math

import torch
import torch.nn.functional as F

from thesis.src.generate_prior import generate_label_prior
from thesis.src.loss import KinematicWeightedPoseLoss
from thesis.src.model_backbones import (
    FlowHead,
    JointBaselineBackbone,
    JumpHead,
    add,
    generate_x0,
    mask,
    mul,
    sub,
)
from thesis.src.model_conditional import ConditionalBaselineModel
from thesis.src.utils.label_metrics import compute_label_diagnostics, without_per_class_label_metrics


def ctmc_jump_step(y_current, logits, tau, dt, num_classes):
    """Simulates one CTMC step of the mixture-path jump process over [tau, tau + dt).

    The jump head is trained with cross-entropy, so softmax(logits) estimates the posterior
    p_{1|t}(z | x_tau). For the mixture path with kappa_tau = tau, the marginal generator is
    Q(j; y) = kappa_dot / (1 - kappa) * p_{1|t}(j | x_tau) = p_{1|t}(j | x_tau) / (1 - tau)  (j != y).
    Equivalently: sample z ~ p_{1|t} and jump to z with probability
    (kappa_{tau+dt} - kappa_tau) / (1 - kappa_tau) = dt / (1 - tau).
    """
    logits = logits.float()
    if logits.dim() > 2:
        logits = logits.view(y_current.shape[0], num_classes)

    posterior = F.softmax(logits, dim=-1)
    z = torch.multinomial(posterior, num_samples=1).squeeze(-1)

    # Exact for the conditional mixture path; reaches 1 on the final step so y_1 ~ p_{1|t}
    jump_prob = min(1.0, dt / max(1.0 - tau, 1e-8))
    do_jump = torch.rand(y_current.shape[0], device=y_current.device) < jump_prob
    return torch.where(do_jump, z, y_current)


class JointBaselineModel(ConditionalBaselineModel):
    """Conditional model extended with a label head, so that class and motion are generated together.

    The total loss is (1 - alpha_label) * motion loss + alpha_label * label cross-entropy, with the motion loss as in
    ConditionalBaselineModel.

    Args:
        cfg: Experiment config (see protocol.yaml).
    """

    def __init__(self, cfg):
        super().__init__(cfg)
        self.alpha_trans = cfg["training"].get("alpha_trans", 0.15)
        self.alpha_label = cfg["training"].get("alpha_label", 0.50)
        self.num_classes = cfg["model"].get("num_classes", 4)

        hidden_dim = cfg["model"].get("hidden_dim", 256 if self.backbone_type == "spatiotemporal" else 1024)

        if self.backbone_type != "spatiotemporal":
            class_embed_dim = cfg["model"].get("class_embed_dim", 64)
            time_embed_dim = cfg["model"].get("time_embed_dim", 64)
            self.backbone = JointBaselineBackbone(cfg, hidden_dim, class_embed_dim, time_embed_dim)
            self.flow_head = FlowHead(
                hidden_dim, self.backbone.seq_len, self.backbone.num_joints, self.backbone.pose_dim
            )

        self.jump_head = JumpHead(hidden_dim, num_classes=self.num_classes)

        self.pose_loss_fn = KinematicWeightedPoseLoss(
            scale_factor=self.pose_loss_scale, pose_dim=self.backbone.pose_dim
        )

    def forward(self, x_tau_dict, t, y_tau, cond_mask=None, pad_mask=None, **kwargs):
        """Predicts the velocity field and the class logits of a noisy motion state and a noisy label.

        Args:
            x_tau_dict: Noisy state {"pose", "trans"} at flow time `t`.
            t: Flow time, shape (B,).
            y_tau: Current label state, shape (B,).
            cond_mask: Optional (B, T) mask, True on the observed prefix frames.
            pad_mask: Optional (B, T) mask, True on padded frames.
            **kwargs: Ignored.

        Returns:
            Tuple (velocity field {"pose", "trans"}, class logits (B, num_classes)).
        """
        if self.flow_head is None:
            # SpatioTemporalBackbone path
            outputs = self.backbone(x_tau_dict, t, y_tau, cond_mask=cond_mask, pad_mask=pad_mask)
            u_theta = {"pose": outputs["pose"], "trans": outputs["trans"]}
            Q_theta = self.jump_head(outputs["latent"])
            return u_theta, Q_theta
        else:
            # MLP path
            shared_latent = self.backbone(x_tau_dict, t, y_tau)
            u_theta = self.flow_head(shared_latent)
            Q_theta = self.jump_head(shared_latent)
            return u_theta, Q_theta

    def _compute_ar_rollout_loss(self, batch):
        if not self.normalize_trans and self.root_representation == "absolute":
            anchor_trans = batch["trans"][:, 0:1, :].clone()
            anchor_trans[:, :, 1] = 0.0
            trans_input = batch["trans"] - anchor_trans
        else:
            trans_input = batch["trans"]

        x_1 = {"pose": batch["pose"], "trans": trans_input}
        y_target = batch["severity"]
        batch_size = y_target.shape[0]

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

        canvas_cond = mask(x_1_noisy, M_cond)
        canvas_targ = mask(add(mul(x_0, 1 - tau), mul(x_1, tau)), M_targ)
        x_tau = add(canvas_cond, canvas_targ)

        u_true = mask(sub(x_1, x_0), M_targ)

        # Discrete CTMC Jump Mixture Path
        mask_jump = torch.rand(batch_size, device=self.device) < tau.squeeze(-1)
        y_random = torch.randint(0, self.num_classes, (batch_size,), device=self.device)
        y_tau = torch.where(mask_jump, y_target, y_random)

        v_pred, Q_pred = self(x_tau, tau, y_tau, cond_mask=M_cond, pad_mask=None)
        v_pred_masked = mask(v_pred, M_targ)

        _, _, trans_dim = v_pred["trans"].shape
        valid_trans_elements = M_targ.sum() * trans_dim + 1e-8

        loss_pose = self.pose_loss_fn(v_pred_masked["pose"], u_true["pose"], M_targ)
        loss_trans = F.mse_loss(v_pred_masked["trans"], u_true["trans"], reduction="sum") / valid_trans_elements

        # L1 velocity magnitude consistency penalty on root translation
        if self.mag_loss_weight > 0 and M_targ.any():
            loss_trans = loss_trans + self.mag_loss_weight * F.l1_loss(
                torch.norm(v_pred_masked["trans"], p=2, dim=-1)[M_targ],
                torch.norm(u_true["trans"], p=2, dim=-1)[M_targ],
            )

        self._log_vector_field_diagnostics(v_pred_masked, u_true)
        loss_label = F.cross_entropy(Q_pred, y_target)

        return loss_pose, loss_trans, loss_label

    def _compute_one_shot_loss(self, batch):
        x_1 = {"pose": batch["pose"], "trans": batch["trans"]}
        y_target = batch["severity"]
        batch_size = y_target.shape[0]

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

        canvas_static = mask(x_1, M_static)
        canvas_targ = mask(add(mul(x_0, 1 - tau), mul(x_1, tau)), M_targ)
        x_tau = add(canvas_static, canvas_targ)

        u_true = mask(sub(x_1, x_0), M_targ)

        # Discrete CTMC Jump Mixture Path
        mask_jump = torch.rand(batch_size, device=self.device) < tau.squeeze(-1)
        y_random = torch.randint(0, self.num_classes, (batch_size,), device=self.device)
        y_tau = torch.where(mask_jump, y_target, y_random)

        v_pred, Q_pred = self(x_tau, tau, y_tau, cond_mask=M_cond, pad_mask=M_pad)
        v_pred_masked = mask(v_pred, M_targ)

        _, _, trans_dim = v_pred["trans"].shape
        valid_trans_elements = M_targ.sum() * trans_dim + 1e-8

        loss_pose = self.pose_loss_fn(v_pred_masked["pose"], u_true["pose"], M_targ)
        loss_trans = F.mse_loss(v_pred_masked["trans"], u_true["trans"], reduction="sum") / valid_trans_elements

        # L1 velocity magnitude consistency penalty on root translation
        if self.mag_loss_weight > 0 and M_targ.any():
            loss_trans = loss_trans + self.mag_loss_weight * F.l1_loss(
                torch.norm(v_pred_masked["trans"], p=2, dim=-1)[M_targ],
                torch.norm(u_true["trans"], p=2, dim=-1)[M_targ],
            )

        self._log_vector_field_diagnostics(v_pred_masked, u_true)
        loss_label = F.cross_entropy(Q_pred, y_target)

        return loss_pose, loss_trans, loss_label

    def training_step(self, batch, batch_idx):
        """Trains on one batch with the weighted sum of motion loss and label loss.

        The motion loss is (1 - alpha_trans) * pose loss + alpha_trans * translation loss, the total is
        (1 - alpha_label) * motion loss + alpha_label * label loss.
        """
        gen_mode = self.cfg["model"].get("generation_mode", "ar_rollout")

        if gen_mode == "one_shot":
            loss_pose, loss_trans, loss_label = self._compute_one_shot_loss(batch)
        else:
            loss_pose, loss_trans, loss_label = self._compute_ar_rollout_loss(batch)

        loss_motion = ((1.0 - self.alpha_trans) * loss_pose) + (self.alpha_trans * loss_trans)
        loss_total = ((1.0 - self.alpha_label) * loss_motion) + (self.alpha_label * loss_label)

        if self.track_branch_grads:
            self._log_separate_gradient_norms(loss_pose, loss_trans)

        current_lr = self.optimizers().param_groups[0]["lr"]
        self.log("train/lr", current_lr, on_step=False, on_epoch=True)
        self.log("train/loss_pose", loss_pose, on_step=False, on_epoch=True)
        self.log("train/loss_trans", loss_trans, on_step=False, on_epoch=True)

        self.log("train/loss_motion", loss_motion, on_step=False, on_epoch=True)
        self.log("train/loss_label", loss_label, on_step=False, on_epoch=True)
        self.log("train/loss_total", loss_total, on_step=False, on_epoch=True)
        return loss_total

    def solve_ODE(self, x_tau, y_tau, M_targ, num_steps=100, sample_labels=True, cond_mask=None, pad_mask=None):
        """Euler ODE Solver strictly masking velocity updates to prevent prefix drift + label sampling.

        Returns (x_1, y_1, label_probs), where label_probs is the jump-head softmax posterior averaged
        over all integration steps (soft score for ROC AUC), or None when labels are not sampled.
        """
        batch_size = x_tau["pose"].shape[0]
        dt = 1.0 / num_steps

        # Track starting positions
        p_start = x_tau["pose"].clone()
        t_start = x_tau["trans"].clone()

        p_arc_len = torch.zeros(batch_size, device=self.device)
        t_arc_len = torch.zeros(batch_size, device=self.device)
        label_prob_sum = torch.zeros(batch_size, self.num_classes, device=self.device) if sample_labels else None

        for step in range(num_steps):
            tau = step * dt
            tau_tensor = torch.full((batch_size, 1), tau, device=self.device)

            u_theta, Q_theta = self(x_tau, tau_tensor, y_tau, cond_mask=cond_mask, pad_mask=pad_mask)
            v_pred_masked = mask(u_theta, M_targ)

            delta_x = mul(v_pred_masked, torch.tensor([dt], device=self.device))
            x_tau = add(x_tau, delta_x)

            p_arc_len += torch.norm(delta_x["pose"].reshape(batch_size, -1), p=2, dim=-1)
            t_arc_len += torch.norm(delta_x["trans"].reshape(batch_size, -1), p=2, dim=-1)

            if sample_labels:
                label_prob_sum += F.softmax(Q_theta.float().view(batch_size, self.num_classes), dim=-1)
                y_tau = ctmc_jump_step(y_tau, Q_theta, tau, dt, self.num_classes)

        # Compute Chord lengths
        p_chord_len = torch.norm((x_tau["pose"] - p_start).reshape(batch_size, -1), p=2, dim=-1)
        t_chord_len = torch.norm((x_tau["trans"] - t_start).reshape(batch_size, -1), p=2, dim=-1)

        self.log("diag/curv_ratio_pose", (p_arc_len / (p_chord_len + 1e-8)).mean(), on_step=False, on_epoch=True)
        self.log("diag/curv_ratio_trans", (t_arc_len / (t_chord_len + 1e-8)).mean(), on_step=False, on_epoch=True)

        label_probs = label_prob_sum / num_steps if sample_labels else None
        return x_tau, y_tau, label_probs

    def _run_oneshot_inference(
        self, batch, num_steps=100, force_joint_conditioning=False, x_0=None, y_0=None, generator=None
    ):
        """Generates the target sequence and discrete labels globally in a single pass."""
        true_dict = {"pose": batch["pose"], "trans": batch["trans"]}
        batch_size = batch["severity"].shape[0]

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

        if force_joint_conditioning:
            y_tau = batch["severity"].clone()
            sample_labels = False
            y_0_prior = y_tau.clone()
        else:
            if y_0 is None:
                y_0 = generate_label_prior(batch_size, self.num_classes, self.device, generator=generator)
            y_tau = y_0.clone()
            sample_labels = True
            y_0_prior = y_0.clone()

        gen_dict, gen_labels, label_probs = self.solve_ODE(
            x_tau, y_tau, M_targ, num_steps, sample_labels=sample_labels, cond_mask=M_cond, pad_mask=M_pad
        )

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

        return gen_pose, gen_trans, gen_labels, y_0_prior, label_probs

    @torch.no_grad()
    def _run_oracle_label_inference(self, batch, num_steps=100, x_0=None, y_0=None, generator=None):
        """Joint model as a severity classifier (one-shot batches).

        The CTMC label process runs as in free generation, but the motion follows the training interpolant
        x_tau = (1 - tau) x_0 + tau x_1 towards the GT motion instead of the generated motion. So the jump head sees
        exactly its training inputs and motion errors cannot feed back into the label. (Reading the head at tau ~ 1
        with the GT motion would mostly measure copying of y_tau, which equals the target with probability tau.)
        Returns (labels, label_probs) as in free generation: final label and step-averaged jump-head posterior.
        """
        x_1 = {"pose": batch["pose"], "trans": batch["trans"]}
        M_cond, M_pad = batch["cond_mask"], batch["pad_mask"]
        M_static = M_cond | M_pad
        M_targ = ~M_static
        batch_size = batch["severity"].shape[0]
        if x_0 is None:
            x_0 = generate_x0(
                x_1,
                self.prefix_len,
                self.prior_noise_scale,
                generator=generator,
                use_cumsum=self.use_cumsum_prior,
                normalize_pose=self.normalize_pose,
                normalize_trans=self.normalize_trans,
                root_representation=self.root_representation,
                prior_type=self.prior_type,
            )
        y_tau = (
            generate_label_prior(batch_size, self.num_classes, self.device, generator=generator)
            if y_0 is None
            else y_0.clone()
        )

        dt = 1.0 / num_steps
        prob_sum = torch.zeros(batch_size, self.num_classes, device=self.device)
        for step in range(num_steps):
            tau = step * dt
            tau_tensor = torch.full((batch_size, 1), tau, device=self.device)
            x_tau = add(mask(x_1, M_static), mask(add(mul(x_0, 1 - tau_tensor), mul(x_1, tau_tensor)), M_targ))
            _, Q_theta = self(x_tau, tau_tensor, y_tau, cond_mask=M_cond, pad_mask=M_pad)
            prob_sum += F.softmax(Q_theta.float().view(batch_size, self.num_classes), dim=-1)
            y_tau = ctmc_jump_step(y_tau, Q_theta, tau, dt, self.num_classes)
        return y_tau, prob_sum / num_steps

    def _run_ar_inference(self, batch, num_steps=100, force_joint_conditioning=False, y_0=None, generator=None):
        """Generates the target sequence autoregressively and solves CTMC on the first window."""
        true_dict = {"pose": batch["pose"], "trans": batch["trans"]}
        batch_size = batch["severity"].shape[0]

        max_seq_length = batch["seq_len"].max().item()

        gen_pose = true_dict["pose"][:, : self.prefix_len]
        gen_trans = true_dict["trans"][:, : self.prefix_len]
        num_joints, pose_dim = gen_pose.shape[2], gen_pose.shape[3]

        M_cond = torch.zeros((batch_size, self.AR_window_size), dtype=torch.bool, device=self.device)
        M_cond[:, : self.prefix_len] = True
        M_targ = ~M_cond

        if force_joint_conditioning:
            current_labels = batch["severity"].clone()
            sample_labels = False
            y_0_prior = current_labels.clone()
        else:
            if y_0 is None:
                y_0 = generate_label_prior(batch_size, self.num_classes, self.device, generator=generator)
            current_labels = y_0.clone()
            sample_labels = True
            y_0_prior = y_0.clone()
        label_probs = None

        while gen_pose.shape[1] < max_seq_length:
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

            x1, current_labels, window_label_probs = self.solve_ODE(
                x_tau, current_labels, M_targ, num_steps, sample_labels=sample_labels, cond_mask=M_cond, pad_mask=None
            )

            # Freeze labels (and their soft scores) after the first generated window
            if sample_labels:
                label_probs = window_label_probs
            sample_labels = False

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

        return gen_pose, gen_trans, current_labels, y_0_prior, label_probs

    def validation_step(self, batch, batch_idx):
        """Automated validation step for Joint Continuous Flow + CTMC comparing in physical space."""
        seq_len = batch["seq_len"]
        batch_size = batch["severity"].shape[0]

        if self.gen_mode == "one_shot":
            outputs = self._run_oneshot_inference(batch, self.num_steps)
        elif self.gen_mode == "ar_rollout":
            outputs = self._run_ar_inference(batch, self.num_steps)
        gen_pose, gen_trans, gen_labels, _, label_probs = outputs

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

        # Extract only the valid target frames per sequence
        gt_pose_list, gen_pose_list, gt_trans_list, gen_trans_list = [], [], [], []

        for i in range(batch_size):
            length = seq_len[i].item()
            gt_pose_list.append(gt_pose[i : i + 1, self.prefix_len : length])
            gen_pose_list.append(gen_pose[i : i + 1, self.prefix_len : length])
            gt_trans_list.append(gt_trans[i : i + 1, self.prefix_len : length])
            gen_trans_list.append(gen_trans[i : i + 1, self.prefix_len : length])

        # Move pose to CPU, keep trans on GPU
        gt_pose_flat = torch.cat(gt_pose_list, dim=1).cpu()
        gen_pose_flat = torch.cat(gen_pose_list, dim=1).cpu()
        gt_trans_flat = torch.cat(gt_trans_list, dim=1)
        gen_trans_flat = torch.cat(gen_trans_list, dim=1)

        # Compute evaluation metrics
        val_mpjae_rad = self.evaluator.compute_mpjae(gt_pose_flat, gen_pose_flat)
        val_mpjae_deg = val_mpjae_rad * (180.0 / math.pi)
        val_trans_mse = F.mse_loss(gen_trans_flat, gt_trans_flat)

        self.log("val/mpjae_deg", val_mpjae_deg, on_step=False, on_epoch=True, sync_dist=True)
        self.log("val/trans_mse", val_trans_mse, on_step=False, on_epoch=True, sync_dist=True)

        # Log categorical label accuracy
        accuracy = (gen_labels.to(batch["severity"].device) == batch["severity"]).float().mean()
        self.log("val/label_accuracy", accuracy, on_step=False, on_epoch=True, sync_dist=True, prog_bar=True)

        # Generated sequences are binned by the label the model generated
        self._track_distribution_batch(batch, gt_pose, gen_pose, gt_trans, gen_trans, gen_labels)

        # Buffer labels and soft scores for epoch-level ROC AUC / confusion diagnostics
        self._val_label_buffer["y_true"].append(batch["severity"].cpu())
        self._val_label_buffer["y_pred"].append(gen_labels.cpu())
        if label_probs is not None:
            self._val_label_buffer["y_prob"].append(label_probs.cpu())

        # Compute temporal window metrics for both AR and One-Shot
        gt_batch = {"pose": gt_pose, "trans": gt_trans, "seq_len": seq_len}
        for k, v in self._compute_window_ar_metrics(gt_batch, gen_pose, gen_trans).items():
            self.log(k, v, on_step=False, on_epoch=True, sync_dist=True)

        return val_mpjae_deg

    def on_validation_epoch_start(self):
        """Clears the trackers for the distribution distances and the label diagnostics."""
        super().on_validation_epoch_start()
        self._val_label_buffer = {"y_true": [], "y_pred": [], "y_prob": []}

    def on_validation_epoch_end(self):
        """Logs the distribution distances and the label diagnostics of the epoch.

        The label diagnostics are balanced accuracy, macro F1, quadratic weighted kappa, one-vs-rest ROC AUC and
        the per-class false positives and negatives.
        """
        super().on_validation_epoch_end()
        buf = getattr(self, "_val_label_buffer", None)
        if not buf or not buf["y_true"]:
            return

        y_true = torch.cat(buf["y_true"]).numpy()
        y_pred = torch.cat(buf["y_pred"]).numpy()
        y_prob = torch.cat(buf["y_prob"]).numpy() if len(buf["y_prob"]) == len(buf["y_true"]) else None
        self._val_label_buffer = {"y_true": [], "y_pred": [], "y_prob": []}

        diagnostics = compute_label_diagnostics(
            y_true, y_pred, y_prob, num_classes=self.num_classes, prefix="val_labels"
        )
        # Per-class scalars are summarized in the label summary figure instead of ~40 separate W&B charts
        for k, v in without_per_class_label_metrics(diagnostics).items():
            self.log(k, float(v), on_step=False, on_epoch=True)

        if not self.trainer.sanity_checking:

            def fmt(k):
                return f"{diagnostics[k]:.3f}" if k in diagnostics else "N/A"

            print(
                f"Epoch {self.current_epoch + 1:03d} | Val Labels | Bal Acc: {fmt('val_labels/balanced_accuracy')} | "
                f"Macro F1: {fmt('val_labels/macro_f1')} | Macro AUC: {fmt('val_labels/macro_roc_auc')} | "
                f"QWK: {fmt('val_labels/quadratic_kappa')}"
            )
