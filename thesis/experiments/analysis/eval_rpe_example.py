"""
Methodology 6.6.1: what the root position error measures, on one recorded and one generated frame.

One recorded frame and the generated frame at the same time of a test walk (class-conditional one-shot model, saved test
generations) on one floor (render_h36m_gif.render_h36m_trail: 1 m marks, orthographic view). Both frames go through
render_3d_figures.aligned_frames with the fixed direction +z, so the axes are those of the data: z = walking direction
(forward), y = up, x = sideways. The arrow between the two pelvis points is the root vector (generated minus recorded);
the dashed steps are its parts along z, y and x; the dotted lines drop the pelvis points to the floor.

Illustration only: the generated body is moved further away along its own offset (--min_gap) so that both bodies and
the annotations stay readable; the numbers in the figure are those of the drawn positions.

Input:  thesis/data/processed/Main-cond_oneshot/3D_SMPL/{ground_truth,generated}_3d.npz
Output: thesis/results/eval_buildup/rpe_frame_<seq>_<frame>.png
Usage:  python -m thesis.experiments.analysis.eval_rpe_example [--seq seq_291] [--frame 130] [--min_gap 1.1]
"""

import argparse

import numpy as np

from thesis.experiments.analysis.render_3d_figures import aligned_frames
from thesis.experiments.common import repo_path, results_dir
from thesis.src.utils.rendering.render_h36m_gif import render_h36m_trail

RUN = "thesis/data/processed/Main-cond_oneshot/3D_SMPL"
GT_COLOR, GEN_COLOR, ERR_COLOR, INK2 = "#7a7974", "#2a78d6", "#eb6834", "#52514e"
# plot columns (as render_h36m_trail expects): 0 = forward = data z, 1 = up = data y, 2 = -(data x)
TO_DATA = {"z": (0, 1.0), "y": (1, 1.0), "x": (2, -1.0)}       # data axis -> (plot column, sign)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seq", default="seq_291")
    parser.add_argument("--frame", type=int, default=130)
    parser.add_argument("--min_gap", type=float, default=1.1, help="Horizontal distance (m) the bodies are put apart")
    parser.add_argument("--azim", type=float, default=52.0, help="Camera turn towards the viewer (render default 20)")
    parser.add_argument("--elev", type=float, default=24.0)
    args = parser.parse_args()

    gt = np.load(repo_path(RUN) / "ground_truth_3d.npz")
    gen = np.load(repo_path(RUN) / "generated_3d.npz")
    k, f = args.seq, args.frame
    n = len(gt[k])
    pose = np.concatenate([gt[k], gen[k]])
    trans = np.concatenate([gt[k + "_trans"], gen[k + "_trans"]])
    _, joints = aligned_frames(pose, trans, [0, f, n + f], direction=(0.0, 1.0))
    pair = joints[1:3].copy()                                   # (2, 17, 3): recorded frame, generated frame

    # illustration: move the generated body further along its own horizontal offset
    off = pair[1, 0] - pair[0, 0]
    h = np.linalg.norm(off[[0, 2]])
    if h < args.min_gap:
        shift = off * np.array([1, 0, 1]) * (args.min_gap / max(h, 1e-6) - 1)
        pair[1] += shift
    p_gt, p_gen = pair[0, 0], pair[1, 0]
    delta = p_gen - p_gt
    comp = {name: sign * delta[col] for name, (col, sign) in TO_DATA.items()}   # parts in data axes
    dist = float(np.linalg.norm(delta))
    z_floor = (float(pair[:, :, 2].min()) - 0.7, float(pair[:, :, 2].max()) + 0.7)
    x_floor = (float(pair[:, :, 0].min()) - 1.6, float(pair[:, :, 0].max()) + 1.0)

    def annotate(ax, row, project):
        a = p_gt                                                # steps: forward (z), up (y), sideways (x)
        b, c = a + [delta[0], 0, 0], a + [delta[0], delta[1], 0]
        for p in (p_gt, p_gen):                                 # drop the pelvis points to the floor
            drop = project([[p[0], 0, p[2]], p])
            ax.plot(drop[:, 0], drop[:, 1], color="#b9b8b2", lw=0.8, ls=":")
            ax.plot(drop[0, 0], drop[0, 1], "o", color="#b9b8b2", ms=2.5)
        corners = project([a, b, c, p_gen])
        centre = corners.mean(0)
        for (s, e), name in (((a, b), "z"), ((b, c), "y"), ((c, p_gen), "x")):
            seg = project([s, e])
            ax.plot(seg[:, 0], seg[:, 1], color=ERR_COLOR, lw=0.9, ls="--")
            if abs(comp[name]) > 0.05:                          # label only the parts that are visible
                m = seg.mean(0)
                out = (m - centre) / (np.linalg.norm(m - centre) + 1e-9)
                ax.text(*(m + 0.12 * out), f"$\\Delta {name}$", color=ERR_COLOR, fontsize=8, ha="center",
                        va="center")
        pa, pb = project([p_gt, p_gen])
        ax.annotate("", xy=pb, xytext=pa, arrowprops=dict(arrowstyle="-|>", color=ERR_COLOR, lw=1.8, shrinkA=2,
                                                          shrinkB=2))
        ax.plot(*pa, "o", color=GT_COLOR, ms=3.5, zorder=5)
        ax.plot(*pb, "o", color=GEN_COLOR, ms=3.5, zorder=5)
        mid = (pa + pb) / 2
        ax.text(mid[0], mid[1] - 0.1, f"{dist:.2f} m", color=ERR_COLOR, fontsize=8.5, ha="center", va="top")
        for body, color, label in ((pair[0], GT_COLOR, "real"), (pair[1], GEN_COLOR, "generated")):
            head = project([body[10]])[0]
            ax.text(head[0], head[1] + 0.07, label, color=color, fontsize=8, ha="center", va="bottom")
        # axis triad on the floor (0.5 m), in the axes of the data
        o = np.array([x_floor[0] + 0.3, 0.0, z_floor[0] + 0.65])  # +x runs to -z_plot: stay on the floor
        for name, (col, sign) in (("z (forward)", TO_DATA["z"]), ("y (up)", TO_DATA["y"]),
                                  ("x (sideways)", TO_DATA["x"])):
            e = o.copy()
            e[col] += 0.5 * sign
            po, pe = project([o, e])
            ax.annotate("", xy=pe, xytext=po, arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.0, shrinkA=0,
                                                              shrinkB=0))
            left = pe[0] < po[0] - 0.05                         # label on the side the arrow points to
            if left:                                            # under the arrowhead, so it stays inside the figure
                ax.text(pe[0], pe[1] - 0.05, name, color=INK2, fontsize=6.5, ha="center", va="top")
            else:
                ax.text(pe[0] + 0.04, pe[1], name, color=INK2, fontsize=6.5, ha="left", va="center")

    title = (f"$\\Delta$ = ($\\Delta x$, $\\Delta y$, $\\Delta z$) = ({comp['x']:+.2f}, {comp['y']:+.2f}, "
             f"{comp['z']:+.2f}) m,   $\\|\\Delta\\|$ = {dist:.2f} m")
    out = results_dir("eval_buildup") / f"rpe_frame_{k}_{f}.png"
    render_h36m_trail([pair], [title], [GT_COLOR], out, every=1, elev=args.elev, azim=args.azim, x_max=x_floor[1],
                      x_min=x_floor[0], frame_colors=[[GT_COLOR, GEN_COLOR]], annotate=annotate, floor_side=z_floor)
    print(f"{k} frame {f}: drawn delta (x, y, z) = ({comp['x']:+.3f}, {comp['y']:+.3f}, {comp['z']:+.3f}) m, "
          f"distance {dist:.3f} m (bodies moved apart to {args.min_gap} m for readability)")
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
