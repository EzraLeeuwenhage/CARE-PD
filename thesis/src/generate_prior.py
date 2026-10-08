import torch


def generate_motion_prior(prefix_pose, prefix_trans, num_frames, prior_noise_scale=1.0, generator=None, use_cumsum=False):
    """
    Generates x_0 using an STFlow-inspired kinematic random walk.
    Translation uses drift + noise. Pose uses zero-drift + noise.

    - use_cumsum=False: Stationary Gaussian noise (Option A, independent variance per frame).
    - use_cumsum=True:  Cumulative noise walk via cumsum() across frames.
    """
    device = prefix_trans.device
    batch_size = prefix_trans.shape[0]
    
    # Global root translation prior
    trans_velocity = prefix_trans[:, 1:, :] - prefix_trans[:, :-1, :]
    mu_trans = trans_velocity.mean(dim=1, keepdim=True)
    sigma_trans = trans_velocity.std(dim=1, keepdim=True) * prior_noise_scale
    sigma_trans = torch.nan_to_num(sigma_trans, 1e-4)
    
    time_steps = torch.arange(1, num_frames + 1, device=device, dtype=prefix_trans.dtype).view(1, -1, 1)
    
    trans_noise = torch.randn(batch_size, num_frames, 3, device=device, dtype=prefix_trans.dtype, generator=generator)
    if use_cumsum:
        trans_noise = torch.cumsum(trans_noise, dim=1)

    trans_0 = prefix_trans[:, -1:, :] + (time_steps * mu_trans) + (sigma_trans * trans_noise)
    
    # Joint rotation pose prior
    pose_vel = prefix_pose[:, 1:, :, :] - prefix_pose[:, :-1, :, :]
    sigma_pose = pose_vel.std(dim=1, keepdim=True) * prior_noise_scale
    sigma_pose = torch.nan_to_num(sigma_pose, 1e-4)
    
    # Dynamically extract spatial dimensions from the prefix tensor
    _, _, num_joints, pose_dim = prefix_pose.shape
    
    pose_noise = torch.randn(batch_size, num_frames, num_joints, pose_dim, device=device, dtype=prefix_pose.dtype, generator=generator)
    if use_cumsum:
        pose_noise = torch.cumsum(pose_noise, dim=1)

    pose_0 = prefix_pose[:, -1:, :, :] + (sigma_pose * pose_noise)
    
    return {
        'pose': pose_0,
        'trans': trans_0
    }

def generate_normalized_motion_prior(prefix_norm_pose, prefix_norm_vel, num_frames, prior_noise_scale=1.0, generator=None):
    """Generates x_0 in normalized feature space using clamped prefix variance."""
    device = prefix_norm_vel.device
    dtype = prefix_norm_vel.dtype
    batch_size = prefix_norm_vel.shape[0]

    # Clamped local variance: min 0.1 prevents collapse, max 1.0 bounds spikes
    local_vel_std = torch.clamp(prefix_norm_vel.std(dim=1, keepdim=True), min=0.1, max=1.0)
    local_pose_std = torch.clamp(prefix_norm_pose.std(dim=1, keepdim=True), min=0.1, max=1.0)

    # Normalized root velocity prior: constant momentum + clamped noise
    mu_vel = prefix_norm_vel.mean(dim=1, keepdim=True)
    vel_base = mu_vel.repeat(1, num_frames, 1)
    vel_noise = torch.randn(batch_size, num_frames, 3, device=device, dtype=dtype, generator=generator)
    vel_0 = vel_base + (prior_noise_scale * local_vel_std * vel_noise)

    # Normalized pose prior: postural persistence + clamped noise
    _, _, num_joints, pose_dim = prefix_norm_pose.shape
    pose_base = prefix_norm_pose[:, -1:, :, :].repeat(1, num_frames, 1, 1)
    pose_noise = torch.randn(batch_size, num_frames, num_joints, pose_dim, device=device, dtype=dtype, generator=generator)
    pose_0 = pose_base + (prior_noise_scale * local_pose_std * pose_noise)

    return {
        "pose": pose_0,
        "trans": vel_0,
    }

def generate_label_prior(batch_size, num_classes, device, generator=None):
    """Generates uniform random noise for categorical label state space."""
    return torch.randint(0, num_classes, (batch_size,), device=device, generator=generator)
