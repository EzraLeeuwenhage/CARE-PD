"""
Methodology 6.6.1: what MPJAE and the root position error measure, on real frames of one test walk.

Real GT frames and the generated frames of the same sequence (class-conditional one-shot model, saved test
generations) are drawn as stick figures, GT on top and generated below, at their true position along the walk.
Per frame the figure gives the joint angle error (mean over all 24 joints) and the root distance; the numbers under
the figure are the sequence values (frames after the observed frames).

Input:  thesis/data/processed/Main-cond_oneshot/{3D_SMPL,h36m}/{ground_truth,generated}_3d*.npz
Output: thesis/results/eval_buildup/error_example.png (+ the numbers printed)
Usage:  python -m thesis.experiments.analysis.eval_error_example
"""

import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.transform import Rotation as Rot

from thesis.experiments.common import repo_path, results_dir
from thesis.src.utils.rendering.render_h36m_gif import h36m_joint_paths

RUN = "thesis/data/processed/Main-cond_oneshot"
SEQ = "seq_306"          # same long, straight test walk as in the window figure
FRAMES = [30, 80, 130, 180]
P = 15                   # observed frames
INK, INK2, MUTED, GRID, SURFACE = "#1f1e1c", "#52514e", "#898781", "#e1e0d9", "#fcfcfb"
GT_COLOR, GEN_COLOR = "#7a7974", "#2a78d6"


def per_frame_errors(gt_rot, gen_rot, gt_root, gen_root):
    """Geodesic angle per frame and joint (deg) and root distance per frame (m)."""
    n = len(gt_rot)
    r = Rot.from_rotvec(gt_rot.reshape(-1, 3)).as_matrix().reshape(n, 24, 3, 3)
    q = Rot.from_rotvec(gen_rot.reshape(-1, 3)).as_matrix().reshape(n, 24, 3, 3)
    rel = np.einsum("tjab,tjcb->tjac", q, r)                       # R_gen R_gt^T
    cos = np.clip((np.trace(rel, axis1=2, axis2=3) - 1) / 2, -1, 1)
    return np.degrees(np.arccos(cos)), np.linalg.norm(gen_root - gt_root, axis=1)


def main():
    base = repo_path(RUN)
    gt_s, gen_s = np.load(base / "3D_SMPL/ground_truth_3d.npz"), np.load(base / "3D_SMPL/generated_3d.npz")
    gt_h, gen_h = np.load(base / "h36m/ground_truth_3d_world.npz"), np.load(base / "h36m/generated_3d_world.npz")
    ang, dist = per_frame_errors(gt_s[SEQ], gen_s[SEQ], gt_s[SEQ + "_trans"], gen_s[SEQ + "_trans"])
    frame_mpjae = ang.mean(1)

    # common view: x along the GT walking direction from the GT start, y up, same floor for both
    pelvis = gt_h[SEQ][:, 0, [0, 2]]
    d = pelvis[-1] - pelvis[0]
    d /= np.linalg.norm(d)
    floor = gt_h[SEQ][..., 1].min()

    def view(joints):
        return (joints[..., [0, 2]] - pelvis[0]) @ d, joints[..., 1] - floor

    gx, gy = view(gt_h[SEQ])
    nx, ny = view(gen_h[SEQ])
    drop = 2.0

    fig, ax = plt.subplots(figsize=(6.3, 3.3))
    for f in FRAMES:
        for path in h36m_joint_paths:
            ax.plot(gx[f, path], gy[f, path], color=GT_COLOR, lw=1.2, solid_capstyle="round")
            ax.plot(nx[f, path], ny[f, path] - drop, color=GEN_COLOR, lw=1.2, solid_capstyle="round")
        x_gt, x_gen = gx[f, 0], nx[f, 0]
        ax.plot([x_gt, x_gt], [-drop - 0.1, 1.9], color=GRID, lw=0.8, ls=":", zorder=0)
        ax.annotate("", xy=(x_gen, -drop - 0.12), xytext=(x_gt, -drop - 0.12),
                    arrowprops=dict(arrowstyle="<->", color=INK2, lw=0.8, shrinkA=0, shrinkB=0))
        ax.text((x_gt + x_gen) / 2, -drop - 0.22, f"{dist[f]:.2f} m", ha="center", va="top", fontsize=7.5, color=INK)
        ax.text(x_gt, 2.05, f"{f / 30:.1f} s", ha="center", va="bottom", fontsize=7.5, color=INK2)
        ax.text(nx[f, 0], -drop - 0.62, f"{frame_mpjae[f]:.1f}$^\\circ$", ha="center", va="top", fontsize=7.5,
                color=GEN_COLOR)
    ax.text(-0.3, 0.9, "real", ha="right", va="center", fontsize=8, color=GT_COLOR)
    ax.text(-0.3, 0.9 - drop, "generated", ha="right", va="center", fontsize=8, color=GEN_COLOR)
    ax.set_aspect("equal")
    ax.set_xlim(-1.4, gx[FRAMES[-1], 0] + 0.9)
    ax.set_ylim(-drop - 0.95, 2.4)
    ax.axis("off")
    fig.tight_layout(pad=0.2)
    out = results_dir("eval_buildup") / "error_example.png"
    fig.savefig(out, dpi=250, facecolor=SURFACE)
    plt.close(fig)

    gen = slice(P, None)
    print(f"{SEQ}: per-frame joint angle error / root distance")
    for f in FRAMES:
        print(f"  frame {f:3d} ({f / 30:.1f} s): {frame_mpjae[f]:5.1f} deg  {dist[f]:.2f} m")
    print(f"MPJAE (24 joints, frames {P + 1}-{len(ang)}): {frame_mpjae[gen].mean():.1f} deg")
    print(f"RPE   (frames {P + 1}-{len(ang)}): {np.sqrt((dist[gen] ** 2).mean()):.2f} m")
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
