"""Spatio-temporal transformer that predicts the velocity field of a walk (the network of the thesis).

Each frame is split into 25 tokens (24 joints and the root translation). Blocks alternate attention over the
joints of one frame with attention over the frames of one joint. The flow time, the class and a descriptor
of the observed prefix frames condition every block through adaptive layer norm.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from thesis.src.model_backbones import SinusoidalEmbedding


class PrefixFeatureExtractor(nn.Module):
    """Describes the observed prefix frames with 18 numbers.

    The descriptor mixes root velocity and its change, spread of the leg and pelvis rotations, left-right
    asymmetry and spine lean. It is invariant to shifts of the walk and is standardised per feature with
    BatchNorm1d. It only looks at the first `prefix_len` frames.
    """

    LEG_IDXS = [1, 2, 4, 5, 7, 8]  # L/R Hip (1,2), Knee (4,5), Ankle (7,8)
    L_LEG_IDXS = [1, 4, 7]  # Left leg joints
    R_LEG_IDXS = [2, 5, 8]  # Right leg joints
    UPPER_IDXS = list(range(12, 24))  # Upper body / arms / neck
    SPINE_IDXS = [0, 3, 6]  # Pelvis and lower spine joints for sagittal lean
    PELVIS_IDX = 0

    def __init__(self, prefix_len: int = 15, eps: float = 1e-4):
        super().__init__()
        self.prefix_len = prefix_len
        self.eps = eps
        # 18 features. Three values each: v_mean, v_tail, v_surge. One value each: v_surge_mag,
        # log_norm_vel_std, log_leg_pose_std_norm, log_pelvis_rot_std, log_leg_to_upper_ratio,
        # lr_asymmetry, spine_sagittal_lean, log_leg_vel, leg_vel_surge
        self.out_dim = 18
        # BatchNorm1d standardizes each of the 18 heterogeneous features independently across the dataset
        self.norm = nn.BatchNorm1d(self.out_dim, eps=1e-4, momentum=0.05)

    def forward(self, pose: torch.Tensor, trans: torch.Tensor) -> torch.Tensor:
        """Computes the descriptor.

        Args:
            pose: Poses, shape (B, T, 24, D). Only the first `prefix_len` frames are used.
            trans: Root translations or velocities, shape (B, T, 3).

        Returns:
            Standardised descriptor, shape (B, 18).
        """
        p = pose[:, : self.prefix_len].detach()  # (B, P, 24, D_pose)
        v = trans[:, : self.prefix_len].detach()  # (B, P, 3)
        B, P = p.shape[0], p.shape[1]
        k = max(1, min(5, P // 3))

        # 1. 3D Root Velocity & Shift-Invariant Acceleration Surge
        v_mean = v.mean(dim=1)  # (B, 3)
        v_head = v[:, :k, :].mean(dim=1)  # (B, 3)
        v_tail = v[:, -k:, :].mean(dim=1)  # (B, 3)
        v_surge = v_tail - v_head  # (B, 3) - shift-invariant!
        v_surge_mag = torch.norm(v_surge, p=2, dim=-1, keepdim=True)  # (B, 1) - shift-invariant!

        # Log root velocity standard deviation
        v_std = v.std(dim=1).mean(dim=-1).clamp(min=self.eps).reshape(B, 1)
        log_norm_vel_std = torch.log(v_std) / 3.0  # (B, 1)

        # 2. Lower-Limb Locomotor Log-Variance (separates standstill from shuffling)
        p_legs = p[:, :, self.LEG_IDXS, :]  # (B, P, 6, D_pose)
        leg_pose_std = p_legs.std(dim=1).mean(dim=(1, 2)).clamp(min=self.eps).reshape(B, 1)
        log_leg_pose_std_norm = torch.log(leg_pose_std) / 3.0  # (B, 1)

        # 3. Pelvic Rotational Stability
        pelvis_rot_std = p[:, :, self.PELVIS_IDX, :].std(dim=1).mean(dim=-1).clamp(min=self.eps).reshape(B, 1)
        log_pelvis_rot_std = torch.log(pelvis_rot_std) / 3.0  # (B, 1)

        # 4. Lower vs. Upper Body Angular Velocity & Symmetric Log-Ratio
        leg_diff = (p_legs[:, 1:] - p_legs[:, :-1]).norm(dim=-1)  # (B, P-1, 6)
        leg_vel_mean = leg_diff.mean(dim=(1, 2)).reshape(B, 1)
        log_leg_vel = torch.log(leg_vel_mean.clamp(min=self.eps)) / 3.0

        leg_vel_surge = (leg_diff[:, -k:].mean(dim=(1, 2)) - leg_diff[:, :k].mean(dim=(1, 2))).reshape(B, 1)

        p_upper = p[:, :, self.UPPER_IDXS, :]
        upper_diff = (p_upper[:, 1:] - p_upper[:, :-1]).norm(dim=-1)
        upper_vel_mean = upper_diff.mean(dim=(1, 2)).reshape(B, 1)
        log_upper_vel = torch.log(upper_vel_mean.clamp(min=self.eps)) / 3.0

        # Bounded symmetric log-ratio: log(leg_vel / upper_vel) / 3.0
        log_leg_to_upper_ratio = log_leg_vel - log_upper_vel  # (B, 1)

        # 5. Bilateral Push-Off Asymmetry
        p_l_leg = p[:, :, self.L_LEG_IDXS, :]
        p_r_leg = p[:, :, self.R_LEG_IDXS, :]
        l_vel = (p_l_leg[:, 1:] - p_l_leg[:, :-1]).norm(dim=-1).mean(dim=(1, 2)).reshape(B, 1)
        r_vel = (p_r_leg[:, 1:] - p_r_leg[:, :-1]).norm(dim=-1).mean(dim=(1, 2)).reshape(B, 1)
        lr_asymmetry = torch.abs(l_vel - r_vel) / (l_vel + r_vel + self.eps)

        # 6. Spine / Trunk Sagittal Lean (Pitch Axis)
        spine_sagittal_lean = p[:, :, self.SPINE_IDXS, 0].mean(dim=(1, 2)).reshape(B, 1)

        raw_feats = torch.cat(
            [
                v_mean,
                v_tail,
                v_surge,
                v_surge_mag,
                log_norm_vel_std,
                log_leg_pose_std_norm,
                log_pelvis_rot_std,
                log_leg_to_upper_ratio,
                lr_asymmetry,
                spine_sagittal_lean,
                log_leg_vel,
                leg_vel_surge,
            ],
            dim=-1,
        )  # (B, 18)

        # Guard for B=1 during single-anchor evaluation if in train mode
        if B == 1 and self.training:
            return F.batch_norm(
                raw_feats,
                self.norm.running_mean,
                self.norm.running_var,
                self.norm.weight,
                self.norm.bias,
                training=False,
                eps=self.norm.eps,
            )
        return self.norm(raw_feats)


class SpatialTemporalBlock(nn.Module):
    """Transformer block with attention over joints, then over frames, then a feed-forward layer.

    Spatial attention runs over the 25 tokens of one frame (posture and coupling of limbs), temporal attention
    over the T frames of one token (dynamics and anchoring to the prefix). The conditioning vector sets scale and
    shift of each stage (adaptive layer norm, initialised at zero).
    """

    def __init__(self, dim, num_heads=8):
        super().__init__()
        # Spatial Attention across J=25 tokens
        self.norm_spatial = nn.LayerNorm(dim, elementwise_affine=False)
        self.attn_spatial = nn.MultiheadAttention(dim, num_heads=num_heads, batch_first=True)

        # Temporal Attention across T frames
        self.norm_temp = nn.LayerNorm(dim, elementwise_affine=False)
        self.attn_temp = nn.MultiheadAttention(dim, num_heads=num_heads, batch_first=True)

        # Feed-Forward Network
        self.norm_ffn = nn.LayerNorm(dim, elementwise_affine=False)
        self.ffn = nn.Sequential(nn.Linear(dim, 2 * dim), nn.SiLU(), nn.Linear(2 * dim, dim))

        # AdaLN-Zero modulation (scale & shift for the 3 stages)
        self.mod_proj = nn.Linear(dim, 6 * dim)
        nn.init.zeros_(self.mod_proj.weight)
        nn.init.zeros_(self.mod_proj.bias)

    def forward(self, x, w, key_pad_mask=None, pad_mask=None):
        """Applies the three stages.

        Args:
            x: Tokens, shape (B, T, J, D).
            w: Conditioning vector, shape (B, D).
            key_pad_mask: Optional padding mask for the temporal attention, shape (B * J, T).
            pad_mask: Optional frame padding mask (B, T), used when `key_pad_mask` is not given.
        """
        B, T, J, D = x.shape

        mods = self.mod_proj(w).view(B, 1, 1, 6, D)
        s_spat, b_spat, s_temp, b_temp, s_ffn, b_ffn = mods.unbind(dim=3)

        # 1. Spatial MHSA (Joint Mixing within each frame: 25 x 25)
        h_spat = self.norm_spatial(x) * (1.0 + s_spat) + b_spat
        h_spat = h_spat.reshape(B * T, J, D)
        spat_out, _ = self.attn_spatial(h_spat, h_spat, h_spat, need_weights=False)
        x = x + spat_out.reshape(B, T, J, D)

        # 2. Temporal MHSA (Time Mixing per joint across T frames: T x T)
        h_temp = self.norm_temp(x) * (1.0 + s_temp) + b_temp
        h_temp = h_temp.permute(0, 2, 1, 3).reshape(B * J, T, D)

        # Mask out padded frames in One-Shot mode if present
        if key_pad_mask is None and pad_mask is not None and pad_mask.any():
            key_pad_mask = pad_mask.unsqueeze(1).expand(B, J, T).reshape(B * J, T)

        temp_out, _ = self.attn_temp(h_temp, h_temp, h_temp, key_padding_mask=key_pad_mask, need_weights=False)
        x = x + temp_out.reshape(B, J, T, D).permute(0, 2, 1, 3)

        # 3. Feed-Forward Network
        h_ffn = self.norm_ffn(x) * (1.0 + s_ffn) + b_ffn
        x = x + self.ffn(h_ffn)

        return x


class SpatioTemporalBackbone(nn.Module):
    """Spatio-temporal flow-matching network with conditioning on time, class and prefix.

    Args:
        cfg: Experiment config. The `model`, `data`, `windowing` and `training` sections are used (hidden size,
            heads, layers, number of joints, pose representation, prefix conditioning).
    """

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.dim = cfg["model"].get("hidden_dim", 256)
        num_heads = cfg["model"].get("num_heads", 8)
        num_layers = cfg["model"].get("num_layers", 4)
        self.prefix_len = cfg["windowing"].get("prefix_length", 15)

        self.num_joints = cfg["data"].get("num_joints", 24)
        representation = cfg["data"].get("representation", "3D")
        self.pose_dim = 3 if representation == "3D" else 6
        self.total_tokens = self.num_joints + 1  # 24 Pose + 1 Translation

        # Per-Joint Independent Linear Projections
        self.pose_in_weight = nn.Parameter(torch.empty(self.num_joints, self.pose_dim, self.dim))
        self.pose_in_bias = nn.Parameter(torch.zeros(1, 1, self.num_joints, self.dim))
        nn.init.kaiming_uniform_(self.pose_in_weight, a=math.sqrt(5))

        self.trans_in = nn.Linear(3, self.dim)

        # Spatio-Temporal & Prefix Mask Embeddings (all initialized at std=0.02)
        self.joint_pos_emb = nn.Parameter(torch.randn(1, 1, self.total_tokens, self.dim) * 0.02)

        max_len = cfg["windowing"].get("max_sequence_len", 200)
        self.max_frames = max(max_len, cfg["windowing"].get("total_window_size", 60), 256)
        self.time_pos_emb = nn.Parameter(torch.randn(1, self.max_frames, 1, self.dim) * 0.02)

        self.mask_emb = nn.Embedding(2, self.dim)
        nn.init.normal_(self.mask_emb.weight, mean=0.0, std=0.02)

        # Primary Global Conditioning (Flow Time tau + Discrete Severity Class)
        time_dim = cfg["model"].get("time_embed_dim", 64)
        class_dim = cfg["model"].get("class_embed_dim", 64)
        num_classes = cfg["model"].get("num_classes", 4)

        self.time_embed = SinusoidalEmbedding(time_dim)
        self.class_embed = nn.Embedding(num_classes, class_dim)

        self.cond_mlp = nn.Sequential(
            nn.Linear(time_dim + class_dim, self.dim), nn.SiLU(), nn.Linear(self.dim, self.dim)
        )
        self._last_cond_stats = {}

        # Balanced Prefix Kinematic Conditioning Branch
        self.use_prefix_cond = cfg["model"].get("use_prefix_conditioning", True)
        self.prefix_drop_prob = cfg["training"].get("prefix_cond_dropout", 0.15)
        self.max_prefix_scale = cfg["model"].get("max_prefix_cond_scale", 0.35)

        if self.use_prefix_cond:
            prefix_emb_dim = cfg["model"].get("prefix_embed_dim", 32)
            self.prefix_extractor = PrefixFeatureExtractor(prefix_len=self.prefix_len)
            self.prefix_mlp = nn.Sequential(
                nn.Linear(self.prefix_extractor.out_dim, prefix_emb_dim),
                nn.SiLU(),
                nn.LayerNorm(prefix_emb_dim),
                nn.Linear(prefix_emb_dim + time_dim, self.dim),
                nn.SiLU(),
                nn.Linear(self.dim, self.dim),
                nn.LayerNorm(self.dim),
            )
            # Learnable scalar gate initialized at 0.0 -> starts cleanly as baseline model
            self.prefix_gate = nn.Parameter(torch.zeros(1))

        # Spatio-Temporal Blocks
        self.blocks = nn.ModuleList([SpatialTemporalBlock(self.dim, num_heads=num_heads) for _ in range(num_layers)])

        self.final_norm = nn.LayerNorm(self.dim)

        # Symmetric Zero-Initialized Linear Output Heads
        self.out_pose = nn.Linear(self.dim, self.pose_dim)
        nn.init.zeros_(self.out_pose.weight)
        nn.init.zeros_(self.out_pose.bias)

        self.out_trans = nn.Linear(self.dim, 3)
        nn.init.zeros_(self.out_trans.weight)
        nn.init.zeros_(self.out_trans.bias)

    def forward(self, x_tau_dict, tau, severity_score, cond_mask=None, pad_mask=None, **kwargs):
        """Predicts the velocity field of a noisy motion state.

        Args:
            x_tau_dict: Noisy state {"pose": (B, T, 24, D), "trans": (B, T, 3)} at flow time `tau`.
            tau: Flow time in [0, 1], shape (B,).
            severity_score: Class (or current label state of the joint model), shape (B,).
            cond_mask: Optional (B, T) mask, True on the observed prefix frames.
            pad_mask: Optional (B, T) mask, True on padded frames.
            **kwargs: Ignored. They let the model pass the same arguments to all backbones.

        Returns:
            Dict with `pose`, `trans` and, for the joint model, `latent` (B, D): the mean over valid frames, which
            the label head reads.
        """
        pose = x_tau_dict["pose"]  # (B, T, 24, pose_dim)
        trans = x_tau_dict["trans"]  # (B, T, 3)
        B, T = pose.shape[0], pose.shape[1]

        # Per-joint projection for pose + dedicated projection for translation
        h_pose = torch.einsum("btjd,jdh->btjh", pose, self.pose_in_weight) + self.pose_in_bias
        h_trans = self.trans_in(trans).unsqueeze(2)
        h = torch.cat([h_pose, h_trans], dim=2)  # (B, T, 25, D)

        # Add Spatio-Temporal Coordinates and Prefix Anchor Mask
        h = h + self.joint_pos_emb + self.time_pos_emb[:, :T, :, :]

        if cond_mask is None:
            cond_mask = torch.zeros((B, T), dtype=torch.bool, device=h.device)
        h = h + self.mask_emb(cond_mask.long()).unsqueeze(2)

        # 1. Primary Global Conditioning: tau scaled to [0, 1000] + discrete severity embedding
        c_t = self.time_embed(tau * 1000.0)
        c_s = self.class_embed(severity_score.view(-1).long())
        w_base = self.cond_mlp(torch.cat([c_t, c_s], dim=-1))

        # 2. Balanced Prefix Kinematic Conditioning (Gated & Bounded)
        if self.use_prefix_cond:
            p_feats = self.prefix_extractor(pose, trans)  # (B, 18)
            p_emb = self.prefix_mlp[:3](p_feats)  # (B, prefix_emb_dim)
            w_prefix = self.prefix_mlp[3:](torch.cat([p_emb, c_t], dim=-1))  # (B, D)

            if self.training and self.prefix_drop_prob > 0.0:
                keep_mask = (torch.rand(B, 1, device=w_base.device) >= self.prefix_drop_prob).to(w_base.dtype)
                w_prefix = w_prefix * keep_mask

            base_norm = torch.norm(w_base, p=2, dim=-1, keepdim=True).detach()
            pref_norm = torch.norm(w_prefix, p=2, dim=-1, keepdim=True) + 1e-6

            scale_factor = torch.clamp(base_norm / (pref_norm + 1e-6), max=1.0)
            w_prefix_scaled = w_prefix * scale_factor

            eff_gate = self.max_prefix_scale * torch.tanh(self.prefix_gate)
            w_inj = eff_gate * w_prefix_scaled
            w = w_base + w_inj

            with torch.no_grad():
                b_norm = torch.norm(w_base, p=2, dim=-1).mean() + 1e-8
                p_norm = torch.norm(w_prefix, p=2, dim=-1).mean()
                i_norm = torch.norm(w_inj, p=2, dim=-1).mean()
                cos_sim = F.cosine_similarity(w_base, w_prefix, dim=-1).mean()

                self._last_cond_stats = {
                    "diag/cond_prefix_gate": eff_gate.detach(),
                    "diag/cond_prefix_norm": p_norm.detach(),
                    "diag/cond_base_norm": b_norm.detach(),
                    "diag/cond_prefix_to_base_ratio": (i_norm / b_norm).detach(),
                    "diag/cond_cos_sim_prefix_base": cos_sim.detach(),
                }
        else:
            w = w_base

        # Precompute padding mask once for all blocks
        key_pad_mask = None
        if pad_mask is not None and pad_mask.any():
            key_pad_mask = pad_mask.unsqueeze(1).expand(B, self.total_tokens, T).reshape(B * self.total_tokens, T)

        for block in self.blocks:
            h = block(h, w, key_pad_mask=key_pad_mask)

        h = self.final_norm(h)

        out_pose = self.out_pose(h[:, :, : self.num_joints, :])
        out_trans = self.out_trans(h[:, :, self.num_joints, :])

        out = {"pose": out_pose, "trans": out_trans}

        # Expose sequence-level latent vector for Joint Model JumpHead prediction
        if self.cfg["model"].get("is_joint_model", False):
            if pad_mask is not None and pad_mask.any():
                # Shape: (B, 1) - count of valid unpadded frames
                valid_frames = (~pad_mask).float().sum(dim=1, keepdim=True).clamp(min=1.0)
                # Shape: (B, T, 1, 1) - broadcast over J and D
                valid_mask = (~pad_mask).float().unsqueeze(-1).unsqueeze(-1)
                # (B, D) / (B, 1) preserves exact 2D shape (B, D)
                latent = (h * valid_mask).sum(dim=(1, 2)) / (valid_frames * h.shape[2])
            else:
                latent = h.mean(dim=(1, 2))  # Shape: (B, D)

            out["latent"] = latent

        return out
