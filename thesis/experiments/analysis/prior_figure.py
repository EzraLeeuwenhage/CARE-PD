"""
Appendix (the prior): what the standard and the alternative prior look like for one real walk, as 1D signals.

(a) one rotation coordinate of the left knee (the one with the largest variance in the sequence), in degrees
(b) the forward root velocity, in m/s
Each panel: observed frames, the real continuation, the prior mean (last observed pose / mean observed velocity), a band
of +-1 noise scale, and one prior sample. Panel (b) also shows the alternative (adaptive) prior: the trend of the
observed frames continued and damped, with its narrower band.

The priors are built in normalized coordinates (thesis.src.generate_prior, as in training); normalization is affine per
coordinate, so they are shown in physical units by undoing it. Sequence: a gait-initiation test sequence (first 200
frames) whose observed frames already speed up, so that the two priors differ visibly.

Output: thesis/results/prior/prior.{pdf,png}
Usage:  python -m thesis.experiments.analysis.prior_figure
"""

import matplotlib.pyplot as plt
import numpy as np
import torch

from thesis.experiments.common import DEFAULT_CONFIG, load_protocol_config, results_dir
from thesis.src import walking_strata as ws
from thesis.src.dataloader import FullSequenceSMPLDataset
from thesis.src.generate_prior import generate_adaptive_motion_prior, generate_normalized_motion_prior

P, FPS, L_KNEE, FORWARD = 15, 30, 4, 2
INK, INK2, MUTED, SURFACE = "#1f1e1c", "#52514e", "#898781", "#fcfcfb"
REAL, STD, ALT, OBS = "#9a9893", "#1c5cab", "#c8553d", "#1f1e1c"


def pick_sequence(ds):
    """Gait-initiation test sequence of >= 150 frames whose observed frames speed up most (in m/s)."""
    cands = []
    for i, (key, start) in enumerate(ds.window_indices):
        trans = ds.trans_data[key][:ws.EVAL_LEN]
        if len(trans) < 150 or ws.classify(trans)[0] != "Gait_Initiation":
            continue
        v = np.linalg.norm(np.diff(trans[:, [0, 2]], axis=0), axis=1) * FPS
        rise = v[P - 5:P].mean() - v[:5].mean()
        cands.append((rise, i, key, len(trans), v[:P].mean(), v[P:].max()))
    cands.sort(reverse=True)
    for c in cands[:5]:
        print(f"  rise in observed frames {c[0]:+.2f} m/s | {c[2]} | {c[3]} frames | "
              f"observed {c[4]:.2f} m/s, later peak {c[5]:.2f} m/s")
    return cands[0][1]


def main():
    cfg = load_protocol_config(DEFAULT_CONFIG)
    ds = FullSequenceSMPLDataset(cfg, mode="test")
    norm = ds.normalizer
    item = ds[pick_sequence(ds)]
    F = int(item["seq_len"])
    pose, vel = item["pose"][None, :F], item["trans"][None, :F]          # normalized, (1, F, 24, 3) / (1, F, 3)

    gen = torch.Generator().manual_seed(3)
    std = generate_normalized_motion_prior(pose[:, :P], vel[:, :P], F - P, generator=gen)
    gen = torch.Generator().manual_seed(3)
    alt = generate_adaptive_motion_prior(pose[:, :P], vel[:, :P], F - P, generator=gen,
                                         normalize_pose=True, normalize_trans=True)

    # noise-free centres and noise scales, exactly as in generate_prior
    pose_mu = pose[:, P - 1:P].expand(1, F - P, 24, 3)
    pose_sd = pose[:, :P].std(dim=1, keepdim=True).clamp(0.1, 1.0)
    vel_mu_std = vel[:, :P].mean(dim=1, keepdim=True).expand(1, F - P, 3)
    vel_sd_std = vel[:, :P].std(dim=1, keepdim=True).clamp(0.1, 1.0)
    v_start, v_end = vel[:, :5].mean(1, keepdim=True), vel[:, P - 5:P].mean(1, keepdim=True)
    a = ((v_end - v_start) / (P - 5)).clamp(-0.08, 0.08)
    k = torch.arange(1, F - P + 1, dtype=vel.dtype).view(1, -1, 1)
    vel_mu_alt = v_end + a * 15.0 * (1 - torch.exp(-k / 15.0))
    vel_mu_alt = torch.where(v_end > 0, vel_mu_alt.clamp(min=0.0), vel_mu_alt.clamp(max=0.0))
    vel_sd_alt = vel[:, :P].std(dim=1, keepdim=True).clamp(0.015, 1.0)

    # (a) knee coordinate with the largest variance, in degrees
    phys_pose = norm.denormalize_pose(pose[0].numpy())
    c = int(np.argmax(phys_pose[:, L_KNEE].var(axis=0)))
    p_std, p_mean = norm.pose_std[0, L_KNEE, c], norm.pose_mean[0, L_KNEE, c]
    to_deg = lambda x: np.degrees(np.asarray(x) * p_std + p_mean)
    knee_real = np.degrees(phys_pose[:, L_KNEE, c])
    knee_mu = to_deg(pose_mu[0, :, L_KNEE, c])
    knee_band = np.degrees(float(pose_sd[0, 0, L_KNEE, c]) * p_std)
    knee_sample = to_deg(std["pose"][0, :, L_KNEE, c])

    # (b) forward root velocity, in m/s
    t_std, t_mean = norm.trans_std[0, FORWARD], norm.trans_mean[0, FORWARD]
    to_ms = lambda x: (np.asarray(x) * t_std + t_mean) * FPS
    v_real = to_ms(vel[0, :, FORWARD])
    v_mu_s, v_mu_a = to_ms(vel_mu_std[0, :, FORWARD]), to_ms(vel_mu_alt[0, :, FORWARD])
    band_s = float(vel_sd_std[0, 0, FORWARD]) * t_std * FPS
    band_a = float(vel_sd_alt[0, 0, FORWARD]) * t_std * FPS
    v_samp_s, v_samp_a = to_ms(std["trans"][0, :, FORWARD]), to_ms(alt["trans"][0, :, FORWARD])
    print(f"knee coordinate {'xyz'[c]}, band +-{knee_band:.1f} deg | velocity band std +-{band_s:.2f}, "
          f"alt +-{band_a:.2f} m/s | trend a = {float(a[0, 0, FORWARD]) * t_std * FPS * FPS:.2f} m/s^2")

    # one prior per panel, no samples: the band already shows the noise, so each panel holds four elements
    f_obs, f_cont = np.arange(1, P + 1), np.arange(P + 1, F + 1)
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.4))
    panels = [
        (axes[0], knee_real, knee_mu, knee_band, knee_sample, STD, "rotation (deg)", "(a) left knee, one rotation coordinate"),
        (axes[1], v_real, v_mu_s, band_s, v_samp_s, STD, "forward velocity (m/s)", "(b) root, forward velocity"),
    ]
    for ax, real, mu, band, sample, col, ylabel, title in panels:
        ax.axvspan(0.5, P + 0.5, color="#ecebe6", lw=0, zorder=0)
        ax.fill_between(f_cont, mu - band, mu + band, color=col, alpha=0.15, lw=0, zorder=1,
                        label="prior: $\\pm$1 noise scale")
        ax.plot(f_cont, sample, color=col, lw=0.5, alpha=0.4, label="prior: one sample", zorder=1.5)
        ax.plot(f_cont, real[P:], color="#7d7b76", lw=1.3, label="real continuation", zorder=2)
        ax.plot(f_obs, real[:P], color=OBS, lw=1.6, label="observed frames", zorder=3)
        ax.plot(f_cont, mu, color=col, lw=1.6, label="prior: centre", zorder=4)
        ax.set_xlim(0, F)
        ax.set_xlabel("frame", fontsize=7.5)
        if ylabel:
            ax.set_ylabel(ylabel, fontsize=7.5)
        ax.set_title(title, fontsize=8, color=INK, loc="left")
        ax.tick_params(labelsize=6.5, colors=INK2)
        ax.spines[["top", "right"]].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(MUTED)
        ax.set_facecolor(SURFACE)
    handles, labels = axes[0].get_legend_handles_labels()
    order = [labels.index(n) for n in ("observed frames", "real continuation", "prior: centre",
                                       "prior: $\\pm$1 noise scale", "prior: one sample")]
    leg = fig.legend([handles[i] for i in order], [labels[i] for i in order], loc="lower center", ncol=5, fontsize=6.5,
                     frameon=False, bbox_to_anchor=(0.5, -0.02), columnspacing=1.2, handlelength=1.6)
    fig.tight_layout(rect=(0, 0.09, 1, 1), w_pad=1.2)

    out = results_dir("prior")
    for ext in ("pdf", "png"):
        fig.savefig(out / f"prior.{ext}", dpi=250, facecolor=SURFACE, bbox_inches="tight", pad_inches=0.1)
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
