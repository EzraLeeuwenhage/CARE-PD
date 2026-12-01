"""
Methodology 6.6.1: how the joint angle error (MPJAE) of one joint is computed, on one recorded and one generated frame.

One figure. Top: the recorded and the generated frame of a test walk (class-conditional one-shot model, saved test
generations) on one floor (render_h36m_trail, as the RPE figure), the left knee marked. Bottom: the computation of the
knee's term of Equation (MPJAE) with the real numbers: the local rotation matrices R = exp(w) of the knee (relative to
its parent joint and to the rest pose), the product R_gen R_real^T, its trace, and the angle arccos((tr - 1)/2).

The generated body is moved apart from the recorded one for readability only.

Input:  thesis/data/processed/Main-cond_oneshot/3D_SMPL/{ground_truth,generated}_3d.npz
Output: thesis/results/eval_buildup/mpjae_example_<seq>_<frame>.png
Usage:  python -m thesis.experiments.analysis.eval_mpjae_example [--seq seq_291] [--frame 130] [--joint 4]
"""

import argparse
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.transform import Rotation

from thesis.experiments.analysis.render_3d_figures import aligned_frames
from thesis.experiments.common import repo_path, results_dir
from thesis.src.utils.rendering.render_h36m_gif import render_h36m_trail

RUN = "thesis/data/processed/Main-cond_oneshot/3D_SMPL"
GT_COLOR, GEN_COLOR, ERR_COLOR, INK, INK2 = "#7a7974", "#2a78d6", "#eb6834", "#1f1e1c", "#52514e"
SMPL_JOINTS = {1: "left hip", 2: "right hip", 4: "left knee", 5: "right knee"}
H36M_LEG = {4: (4, 5, 6), 5: (1, 2, 3)}                   # SMPL knee -> H36M (hip, knee, ankle) of the same leg
H36M_LEG[1], H36M_LEG[2] = H36M_LEG[4], H36M_LEG[5]


def draw_matrix(ax, x0, y0, m, color, cw=0.072, ch=0.135, fontsize=7.5, bold_diag=False):
    """3x3 matrix with brackets; (x0, y0) = top-left corner in axes coordinates."""
    for r in range(3):
        for c in range(3):
            weight = "bold" if bold_diag and r == c else "normal"
            ax.text(x0 + (c + 0.5) * cw, y0 - (r + 0.5) * ch, f"{m[r, c]:.2f}".replace("-", "−"),
                    ha="center", va="center", fontsize=fontsize, color=color, fontweight=weight)
    top, bottom = y0 - 0.03, y0 - 3 * ch + 0.03
    for x, dx in ((x0 - 0.008, 0.012), (x0 + 3 * cw + 0.008, -0.012)):
        ax.plot([x + dx, x, x, x + dx], [top, top, bottom, bottom], color=INK2, lw=0.9)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seq", default="seq_291")
    parser.add_argument("--frame", type=int, default=130)
    parser.add_argument("--joint", type=int, default=4, choices=sorted(SMPL_JOINTS))
    parser.add_argument("--min_gap", type=float, default=1.1)
    parser.add_argument("--azim", type=float, default=52.0)
    parser.add_argument("--elev", type=float, default=24.0)
    args = parser.parse_args()

    gt = np.load(repo_path(RUN) / "ground_truth_3d.npz")
    gen = np.load(repo_path(RUN) / "generated_3d.npz")
    k, f, j = args.seq, args.frame, args.joint
    n = len(gt[k])
    _, joints = aligned_frames(np.concatenate([gt[k], gen[k]]),
                               np.concatenate([gt[k + "_trans"], gen[k + "_trans"]]), [0, f, n + f],
                               direction=(0.0, 1.0))
    pair = joints[1:3].copy()
    off = pair[1, 0] - pair[0, 0]
    h = np.linalg.norm(off[[0, 2]])
    if h < args.min_gap:                                           # illustration: bodies apart
        pair[1] += off * np.array([1, 0, 1]) * (args.min_gap / max(h, 1e-6) - 1)

    # the computation of the joint's term: R_real, R_gen -> R_gen R_real^T -> trace -> angle
    r_real = Rotation.from_rotvec(gt[k][f, j]).as_matrix()
    r_gen = Rotation.from_rotvec(gen[k][f, j]).as_matrix()
    prod = r_gen @ r_real.T
    tr = float(np.trace(prod))
    theta = float(np.degrees(np.arccos(np.clip((tr - 1) / 2, -1, 1))))
    hip, knee, ankle = H36M_LEG[j]

    def flexion(body):                                             # bend at the knee from the stick figure, as a check
        a, b = body[hip] - body[knee], body[ankle] - body[knee]
        return float(np.degrees(np.arccos(np.clip(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)), -1, 1))))

    z_floor = (float(pair[:, :, 2].min()) - 0.7, float(pair[:, :, 2].max()) + 0.7)
    x_floor = (float(pair[:, :, 0].min()) - 1.0, float(pair[:, :, 0].max()) + 0.8)

    def annotate(ax, row, project):
        # the joint is the point (circled); its rotation turns the lower leg away from the straight continuation of
        # the upper leg: dashed line = continuation of the upper leg, arc = the turn of the lower leg about the knee
        for body, color, label, sym in ((pair[0], GT_COLOR, "real", "$R$"), (pair[1], GEN_COLOR, "generated", "$\\hat R$")):
            k_pt = body[knee]
            u_t = (body[knee] - body[hip]) / np.linalg.norm(body[knee] - body[hip])
            u_s = (body[ankle] - body[knee]) / np.linalg.norm(body[ankle] - body[knee])
            ext = project([k_pt, k_pt + 0.42 * u_t])
            ax.plot(ext[:, 0], ext[:, 1], color=color, lw=0.9, ls=(0, (3, 2)), zorder=3)
            omega = np.arccos(np.clip(u_t @ u_s, -1, 1))
            ang = np.linspace(0, 1, 30)
            arc = np.stack([k_pt + 0.3 * (np.sin((1 - t) * omega) * u_t + np.sin(t * omega) * u_s) / np.sin(omega)
                            for t in ang])
            a = project(arc)
            ax.plot(a[:, 0], a[:, 1], color=ERR_COLOR, lw=1.5, zorder=5)
            ax.annotate("", xy=a[-1], xytext=a[-4], arrowprops=dict(arrowstyle="-|>", color=ERR_COLOR, lw=1.5))
            m = a[len(a) // 2] - project([k_pt])[0]
            ax.text(*(project([k_pt])[0] + 1.9 * m), sym, color=color, fontsize=9, ha="center", va="center")
            ax.plot(*project([k_pt])[0], "o", ms=8, mfc="none", mec=ERR_COLOR, mew=1.4, zorder=6)
            head = project([body[10]])[0]
            ax.text(head[0], head[1] + 0.07, label, color=color, fontsize=8, ha="center", va="bottom")
        ax.text(*(project([pair[1, knee]])[0] + [0.22, -0.02]), SMPL_JOINTS[j], color=ERR_COLOR, fontsize=7.5,
                ha="left", va="center")

    tmp = Path(tempfile.mkdtemp()) / "scene.png"
    render_h36m_trail([pair], [""], [GT_COLOR], tmp, every=1, width=6.3, elev=args.elev, azim=args.azim,
                      x_max=x_floor[1], x_min=x_floor[0], frame_colors=[[GT_COLOR, GEN_COLOR]], annotate=annotate,
                      floor_side=z_floor)
    scene = plt.imread(tmp)

    fig = plt.figure(figsize=(6.3, 5.0))
    gs = fig.add_gridspec(2, 1, height_ratios=[scene.shape[0] / scene.shape[1] * 6.3, 2.0], hspace=0.02)
    ax_scene = fig.add_subplot(gs[0])
    ax_scene.imshow(scene)
    ax_scene.axis("off")
    ax = fig.add_subplot(gs[1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    top = 0.80
    x1, x2, x3 = 0.03, 0.365, 0.70                                 # left edges of the three matrices (width 0.216)
    draw_matrix(ax, x1, top, r_gen, GEN_COLOR)
    draw_matrix(ax, x2, top, r_real.T, GT_COLOR)
    draw_matrix(ax, x3, top, prod, ERR_COLOR, bold_diag=True)
    ax.text(0.31, top - 0.2, "$\\times$", ha="center", va="center", fontsize=11, color=INK2)
    ax.text(0.645, top - 0.2, "$=$", ha="center", va="center", fontsize=11, color=INK2)
    ax.text(x1 + 0.108, top + 0.1, "generated, $\\hat R$", ha="center", va="bottom", fontsize=8, color=GEN_COLOR)
    ax.text(x2 + 0.108, top + 0.1, "real, $R^\\top$", ha="center", va="bottom", fontsize=8, color=GT_COLOR)
    ax.text(x3 + 0.108, top + 0.1, "$\\hat R\\,R^\\top$", ha="center", va="bottom", fontsize=8, color=ERR_COLOR)
    d = np.diag(prod)
    terms = " + ".join(f"{v:.2f}" for v in d).replace("+ -", "− ").replace("-", "−")
    ax.text(0.5, 0.20, f"tr($\\hat R R^\\top$) = {terms} = {tr:.2f}", ha="center", va="center", fontsize=8.5,
            color=INK)
    ax.text(0.5, 0.04, f"$\\mathcal{{L}}_{{geo}}$ = arccos(({tr:.2f} − 1)/2) = {theta:.1f}$^\\circ$",
            ha="center", va="center", fontsize=9.5, color=ERR_COLOR)

    out = results_dir("eval_buildup") / f"mpjae_example_{k}_{f}.png"
    fig.savefig(out, dpi=250, facecolor="white", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(f"{k} frame {f}, {SMPL_JOINTS[j]}: |w_real| = {np.degrees(Rotation.from_matrix(r_real).magnitude()):.1f}, "
          f"|w_gen| = {np.degrees(Rotation.from_matrix(r_gen).magnitude()):.1f}, error {theta:.1f} deg")
    print(f"stick-figure knee flexion (check): real {flexion(pair[0]):.0f} deg, generated {flexion(pair[1]):.0f} deg")
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
