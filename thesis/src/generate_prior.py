"""Prior samples x_0 for flow matching, built from the observed prefix frames of a walk.

The flow starts from noise around what the prefix suggests, not from standard normal noise. The pose prior
holds the last observed pose with noise. The root prior continues the prefix: `generate_motion_prior` and
`generate_normalized_motion_prior` extrapolate it (the standard prior), `generate_adaptive_motion_prior`
continues the terminal velocity with a damped acceleration trend and scales the noise with the prefix variance
(the adaptive prior). `generate_label_prior` draws a uniform random class for the joint model.
"""

import torch


def generate_pose_prior(prefix_pose, num_frames, prior_noise_scale=1.0, generator=None, normalize_pose=False):
    """Generates x_0 for joint rotations.

    Joint angles are bounded anatomical postures, not unbounded random walks.
    Whether normalized or unnormalized, pose noise is stationary (i.i.d. around prefix_pose[:, -1:])
    and NEVER cumsummed across time to prevent catastrophic multi-rotation spinning.
    """
    device = prefix_pose.device
    dtype = prefix_pose.dtype
    batch_size = prefix_pose.shape[0]
    _, _, num_joints, pose_dim = prefix_pose.shape

    if normalize_pose:
        # Normalized pose space: bounded local variance in unit-variance space
        local_pose_std = torch.clamp(prefix_pose.std(dim=1, keepdim=True), min=0.1, max=1.0)
    else:
        # Physical radians space: clamped local standard deviation in radians [0.01, 0.35]
        # ~[0.5°, 20°] prevents frozen posture while bounding erratic angular jumps
        pose_vel = prefix_pose[:, 1:, :, :] - prefix_pose[:, :-1, :, :]
        local_pose_std = torch.clamp(pose_vel.std(dim=1, keepdim=True), min=0.01, max=0.35)

    pose_noise = torch.randn(
        batch_size, num_frames, num_joints, pose_dim, device=device, dtype=dtype, generator=generator
    )
    pose_0 = prefix_pose[:, -1:, :, :] + (prior_noise_scale * local_pose_std * pose_noise)
    return pose_0


def generate_trans_prior(
    prefix_trans,
    num_frames,
    prior_noise_scale=1.0,
    generator=None,
    use_cumsum=False,
    normalize_trans=True,
    root_representation="velocity",
):
    """Generates x_0 for root translation / velocity."""
    device = prefix_trans.device
    dtype = prefix_trans.dtype
    batch_size = prefix_trans.shape[0]

    if root_representation == "velocity":
        if normalize_trans:
            # Normalized root velocity space: unit-variance clamped noise
            local_vel_std = torch.clamp(prefix_trans.std(dim=1, keepdim=True), min=0.1, max=1.0)
        else:
            # Physical velocity space (m/frame): clamped physical velocity variance
            local_vel_std = torch.clamp(prefix_trans.std(dim=1, keepdim=True), min=0.005, max=0.10)

        mu_vel = prefix_trans.mean(dim=1, keepdim=True)
        vel_base = mu_vel.repeat(1, num_frames, 1)
        vel_noise = torch.randn(batch_size, num_frames, 3, device=device, dtype=dtype, generator=generator)
        trans_0 = vel_base + (prior_noise_scale * local_vel_std * vel_noise)
    else:
        # Physical absolute coordinates space: drift extrapolation + optional cumulative walk
        trans_velocity = prefix_trans[:, 1:, :] - prefix_trans[:, :-1, :]
        mu_trans = trans_velocity.mean(dim=1, keepdim=True)
        sigma_trans = trans_velocity.std(dim=1, keepdim=True) * prior_noise_scale
        sigma_trans = torch.nan_to_num(sigma_trans, 1e-4)

        time_steps = torch.arange(1, num_frames + 1, device=device, dtype=dtype).view(1, -1, 1)
        trans_noise = torch.randn(batch_size, num_frames, 3, device=device, dtype=dtype, generator=generator)
        if use_cumsum:
            trans_noise = torch.cumsum(trans_noise, dim=1)

        trans_0 = prefix_trans[:, -1:, :] + (time_steps * mu_trans) + (sigma_trans * trans_noise)

    return trans_0


def generate_motion_prior(
    prefix_pose,
    prefix_trans,
    num_frames,
    prior_noise_scale=1.0,
    generator=None,
    use_cumsum=False,
    root_representation="velocity",
):
    """Generates x_0 in physical coordinate space.

    Translation uses momentum or drift + noise.
    Pose uses bounded stationary noise around last prefix frame (never cumsum).
    """
    pose_0 = generate_pose_prior(
        prefix_pose, num_frames, prior_noise_scale=prior_noise_scale, generator=generator, normalize_pose=False
    )
    trans_0 = generate_trans_prior(
        prefix_trans,
        num_frames,
        prior_noise_scale=prior_noise_scale,
        generator=generator,
        use_cumsum=use_cumsum,
        normalize_trans=False,
        root_representation=root_representation,
    )
    return {"pose": pose_0, "trans": trans_0}


def generate_normalized_motion_prior(
    prefix_norm_pose, prefix_norm_vel, num_frames, prior_noise_scale=1.0, generator=None
):
    """Generates x_0 in normalized feature space using clamped prefix variance."""
    pose_0 = generate_pose_prior(
        prefix_norm_pose, num_frames, prior_noise_scale=prior_noise_scale, generator=generator, normalize_pose=True
    )
    vel_0 = generate_trans_prior(
        prefix_norm_vel,
        num_frames,
        prior_noise_scale=prior_noise_scale,
        generator=generator,
        use_cumsum=False,
        normalize_trans=True,
    )
    return {"pose": pose_0, "trans": vel_0}


def generate_label_prior(batch_size, num_classes, device, generator=None):
    """Generates uniform random noise for categorical label state space."""
    return torch.randint(0, num_classes, (batch_size,), device=device, generator=generator)


def generate_adaptive_motion_prior(
    prefix_pose,
    prefix_trans,
    num_frames,
    prior_noise_scale=1.0,
    generator=None,
    normalize_pose=False,
    normalize_trans=True,
    root_representation="velocity",
    use_cumsum=False,
):
    """Generates x_0 from the terminal velocity of the prefix, with a damped acceleration trend.

    The noise scale follows the (clamped) variance of the prefix. Pose and root translation can be normalised
    separately.
    """
    device = prefix_trans.device
    dtype = prefix_trans.dtype
    batch_size, prefix_len, _ = prefix_trans.shape

    # 1. Pose prior: terminal posture persistence + clamped variance
    _, _, num_joints, pose_dim = prefix_pose.shape
    if normalize_pose:
        local_pose_std = torch.clamp(prefix_pose.std(dim=1, keepdim=True), min=0.015, max=1.0)
    else:
        pose_vel = prefix_pose[:, 1:, :, :] - prefix_pose[:, :-1, :, :]
        local_pose_std = torch.clamp(pose_vel.std(dim=1, keepdim=True), min=0.01, max=0.35)

    pose_noise = torch.randn(
        batch_size, num_frames, num_joints, pose_dim, device=device, dtype=dtype, generator=generator
    )
    pose_0 = prefix_pose[:, -1:, :, :] + (prior_noise_scale * local_pose_std * pose_noise)

    # 2. Translation prior: terminal velocity & exponentially damped acceleration trend
    if root_representation == "velocity":
        min_std = 0.015 if normalize_trans else 0.001
        max_std = 1.0 if normalize_trans else 0.10
        max_accel = 0.08 if normalize_trans else 0.005
        local_vel_std = torch.clamp(prefix_trans.std(dim=1, keepdim=True), min=min_std, max=max_std)

        k_tail = min(5, prefix_len)
        v_start = prefix_trans[:, :k_tail, :].mean(dim=1, keepdim=True)
        v_term = prefix_trans[:, -k_tail:, :].mean(dim=1, keepdim=True)
        accel_per_frame = torch.clamp((v_term - v_start) / max(prefix_len - k_tail, 1), min=-max_accel, max=max_accel)

        tau_d = 15.0
        t_steps = torch.arange(1, num_frames + 1, device=device, dtype=dtype).view(1, -1, 1)
        damped_ramp = tau_d * (1.0 - torch.exp(-t_steps / tau_d))
        vel_base = v_term + accel_per_frame * damped_ramp
        vel_base = torch.where(v_term > 0, torch.clamp(vel_base, min=0.0), torch.clamp(vel_base, max=0.0))

        vel_noise = torch.randn(batch_size, num_frames, 3, device=device, dtype=dtype, generator=generator)
        trans_0 = vel_base + (prior_noise_scale * local_vel_std * vel_noise)
    else:
        trans_0 = generate_trans_prior(
            prefix_trans,
            num_frames,
            prior_noise_scale=prior_noise_scale,
            generator=generator,
            use_cumsum=use_cumsum,
            normalize_trans=False,
            root_representation="absolute",
        )

    return {"pose": pose_0, "trans": trans_0}
