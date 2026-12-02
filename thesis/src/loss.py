"""Loss of the flow-matching velocity: a weighted squared error that gives walking-relevant joints more weight.

`JOINT_MPJAE_WEIGHTS` sets the weight of each SMPL joint (pelvis, knees, hips and ankles count most).
"""

import torch
import torch.nn as nn

# Standard SMPL 24-joint index mapping
SMPL_24_JOINTS = [
    "Pelvis",
    "L_Hip",
    "R_Hip",
    "Spine1",
    "L_Knee",
    "R_Knee",
    "Spine2",
    "L_Ankle",
    "R_Ankle",
    "Spine3",
    "L_Foot",
    "R_Foot",
    "Neck",
    "L_Collar",
    "R_Collar",
    "Head",
    "L_Shoulder",
    "R_Shoulder",
    "L_Elbow",
    "R_Elbow",
    "L_Wrist",
    "R_Wrist",
    "L_Hand",
    "R_Hand",
]

# Hardcoded kinematic importance weights based on gait impact and MPJAE variance
JOINT_MPJAE_WEIGHTS = {
    # root, (very important due to relative rotation tree)
    "Pelvis": 5.0,
    # Knees (highest error)
    "L_Knee": 4.5,
    "R_Knee": 4.5,
    # Hips and Ankles (large error)
    "L_Hip": 3.5,
    "R_Hip": 3.5,
    "L_Ankle": 3.0,
    "R_Ankle": 3.0,
    # Arm swing and feet (still important walking joints)
    "Spine1": 1.8,
    "L_Foot": 1.8,
    "R_Foot": 1.8,
    "L_Elbow": 1.5,
    "R_Elbow": 1.5,
    "L_Shoulder": 1.2,
    "R_Shoulder": 1.2,
    # Low-movement torso, neck, head, and hands
    "Spine2": 0.5,
    "Spine3": 0.5,
    "Neck": 0.4,
    "Head": 0.4,
    "L_Collar": 0.4,
    "R_Collar": 0.4,
    "L_Wrist": 0.4,
    "R_Wrist": 0.4,
    "L_Hand": 0.3,
    "R_Hand": 0.3,
}


class KinematicWeightedPoseLoss(nn.Module):
    """Quadratic Bregman Divergence weighted by kinematic joint importance.

    Preserves E[u|x_t] minimizer while scaling gradients to prevent vanishing loss.
    """

    def __init__(self, scale_factor: float = 5.0, pose_dim: int = 3, use_kinematic_weights: bool = True):
        super().__init__()
        self.scale_factor = scale_factor
        self.num_joints = 24
        self.pose_dim = pose_dim

        # Assemble weight vector across joints in exact SMPL order (uniform weights for the ablation)
        raw_weights = [JOINT_MPJAE_WEIGHTS[name] if use_kinematic_weights else 1.0 for name in SMPL_24_JOINTS]
        weight_tensor = torch.tensor(raw_weights, dtype=torch.float32)

        # Normalize so mean weight across all joints is exactly 1.0
        normalized_weights = weight_tensor / weight_tensor.mean()

        # Shape: [1, 1, 24, 1] to broadcast over [Batch, Time, Joints, Dim]
        self.register_buffer("weights", normalized_weights.view(1, 1, self.num_joints, 1))

    def forward(self, v_pred_masked: torch.Tensor, u_true: torch.Tensor, M_targ: torch.Tensor) -> torch.Tensor:
        """Weighted mean squared error of the pose velocity over the frames that are generated.

        Args:
            v_pred_masked: Predicted velocity, shape [B, T, J, D].
            u_true: Target velocity, shape [B, T, J, D].
            M_targ: Boolean mask [B, T] of the frames to generate (not the observed prefix, not padding).

        Returns:
            Scalar loss, multiplied by `scale_factor`.
        """
        diff = v_pred_masked - u_true
        weighted_sq_err = (diff**2) * self.weights

        mask_4d = M_targ.unsqueeze(-1).unsqueeze(-1)
        valid_elements = mask_4d.sum() * self.num_joints * self.pose_dim + 1e-8

        unscaled_loss = (weighted_sq_err * mask_4d).sum() / valid_elements
        return unscaled_loss * self.scale_factor
