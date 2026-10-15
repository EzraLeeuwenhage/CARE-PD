import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from thesis.src.model_backbones import SinusoidalEmbedding


class SpatialTemporalBlock(nn.Module):
    """Factored Spatio-Temporal Transformer Block:
    1. Spatial MHSA across J=25 tokens (learns full-body posture & cross-limb coupling).
    2. Temporal MHSA across T frames (learns trajectory dynamics & direct prefix anchoring).
    3. Feed-Forward Network.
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
        self.ffn = nn.Sequential(
            nn.Linear(dim, 2 * dim),
            nn.SiLU(),
            nn.Linear(2 * dim, dim)
        )
        
        # AdaLN-Zero modulation (scale & shift for the 3 stages)
        self.mod_proj = nn.Linear(dim, 6 * dim)
        nn.init.zeros_(self.mod_proj.weight)
        nn.init.zeros_(self.mod_proj.bias)

    def forward(self, x, w, pad_mask=None):
        # x: (B, T, J, D), w: (B, D), pad_mask: (B, T) boolean (True = padded)
        B, T, J, D = x.shape
        
        mods = self.mod_proj(w).view(B, 1, 1, 6, D)
        s_spat, b_spat, s_temp, b_temp, s_ffn, b_ffn = mods.unbind(dim=3)

        # Spatial MHSA (Joint Mixing within each frame: 25 x 25)
        h_spat = self.norm_spatial(x) * (1.0 + s_spat) + b_spat
        h_spat = h_spat.reshape(B * T, J, D)
        spat_out, _ = self.attn_spatial(h_spat, h_spat, h_spat, need_weights=False)
        x = x + spat_out.reshape(B, T, J, D)

        # Temporal MHSA (Time Mixing per joint across T frames: T x T)
        h_temp = self.norm_temp(x) * (1.0 + s_temp) + b_temp
        h_temp = h_temp.permute(0, 2, 1, 3).reshape(B * J, T, D)
        
        # Mask out padded frames in One-Shot mode if present
        key_pad_mask = None
        if pad_mask is not None and pad_mask.any():
            key_pad_mask = pad_mask.unsqueeze(1).expand(B, J, T).reshape(B * J, T)

        temp_out, _ = self.attn_temp(
            h_temp, h_temp, h_temp, 
            key_padding_mask=key_pad_mask, 
            need_weights=False
        )
        x = x + temp_out.reshape(B, J, T, D).permute(0, 2, 1, 3)

        # Feed-Forward Network
        h_ffn = self.norm_ffn(x) * (1.0 + s_ffn) + b_ffn
        x = x + self.ffn(h_ffn)
        
        return x


class SpatioTemporalBackbone(nn.Module):
    """Minimalist Factored Spatio-Temporal Flow-Matching Backbone."""
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.dim = cfg['model'].get('hidden_dim', 256)
        num_heads = cfg['model'].get('num_heads', 8)
        num_layers = cfg['model'].get('num_layers', 4)

        self.num_joints = cfg['data'].get('num_joints', 24)
        representation = cfg['data'].get('representation', '3D')
        self.pose_dim = 3 if representation == '3D' else 6
        self.total_tokens = self.num_joints + 1  # 24 Pose + 1 Translation

        # Need 24 linear layers, but avoid use of nn.ModuleList with slow python for-loop
        # Per-Joint Independent Linear Projections
        self.pose_in_weight = nn.Parameter(torch.empty(self.num_joints, self.pose_dim, self.dim))
        self.pose_in_bias = nn.Parameter(torch.zeros(1, 1, self.num_joints, self.dim))
        nn.init.kaiming_uniform_(self.pose_in_weight, a=math.sqrt(5))

        self.trans_in = nn.Linear(3, self.dim)

        # Spatio-Temporal & Prefix Mask Embeddings (all initialized at std=0.02)
        self.joint_pos_emb = nn.Parameter(torch.randn(1, 1, self.total_tokens, self.dim) * 0.02)

        max_len = cfg['windowing'].get('max_sequence_len', 200)
        self.max_frames = max(max_len, cfg['windowing'].get('total_window_size', 60), 256)
        self.time_pos_emb = nn.Parameter(torch.randn(1, self.max_frames, 1, self.dim) * 0.02)

        self.mask_emb = nn.Embedding(2, self.dim)
        nn.init.normal_(self.mask_emb.weight, mean=0.0, std=0.02)

        # Global Conditioning (Flow Time tau + Discrete Severity Class)
        time_dim = cfg['model'].get('time_embed_dim', 64)
        class_dim = cfg['model'].get('class_embed_dim', 64)
        num_classes = cfg['model'].get('num_classes', 4)

        self.time_embed = SinusoidalEmbedding(time_dim)
        self.class_embed = nn.Embedding(num_classes, class_dim)

        self.cond_mlp = nn.Sequential(
            nn.Linear(time_dim + class_dim, self.dim),
            nn.SiLU(),
            nn.Linear(self.dim, self.dim)
        )

        # Spatio-Temporal Blocks
        self.blocks = nn.ModuleList([
            SpatialTemporalBlock(self.dim, num_heads=num_heads)
            for _ in range(num_layers)
        ])

        self.final_norm = nn.LayerNorm(self.dim)

        # Symmetric Zero-Initialized Linear Output Heads
        self.out_pose = nn.Linear(self.dim, self.pose_dim)
        nn.init.zeros_(self.out_pose.weight)
        nn.init.zeros_(self.out_pose.bias)

        self.out_trans = nn.Linear(self.dim, 3)
        nn.init.zeros_(self.out_trans.weight)
        nn.init.zeros_(self.out_trans.bias)

    def forward(self, x_tau_dict, tau, severity_score, cond_mask=None, pad_mask=None, **kwargs):
        pose = x_tau_dict['pose']    # (B, T, 24, pose_dim)
        trans = x_tau_dict['trans']  # (B, T, 3)
        B, T = pose.shape[0], pose.shape[1]

        # Per-joint projection for pose + dedicated projection for translation
        h_pose = torch.einsum('btjd,jdh->btjh', pose, self.pose_in_weight) + self.pose_in_bias
        h_trans = self.trans_in(trans).unsqueeze(2)
        h = torch.cat([h_pose, h_trans], dim=2)  # (B, T, 25, D)

        # Add Spatio-Temporal Coordinates and Prefix Anchor Mask
        h = h + self.joint_pos_emb + self.time_pos_emb[:, :T, :, :]

        if cond_mask is None:
            cond_mask = torch.zeros((B, T), dtype=torch.bool, device=h.device)
        h = h + self.mask_emb(cond_mask.long()).unsqueeze(2)

        # Global Conditioning: tau scaled to [0, 1000] + discrete severity embedding
        c_t = self.time_embed(tau * 1000.0)
        c_s = self.class_embed(severity_score.view(-1).long())
        w = self.cond_mlp(torch.cat([c_t, c_s], dim=-1))

        # Spatio-Temporal Processing
        for block in self.blocks:
            h = block(h, w, pad_mask=pad_mask)

        h = self.final_norm(h)

        out_pose = self.out_pose(h[:, :, :self.num_joints, :])
        out_trans = self.out_trans(h[:, :, self.num_joints, :])

        return {'pose': out_pose, 'trans': out_trans}