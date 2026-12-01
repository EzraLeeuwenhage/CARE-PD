"""
RQ1 motivation: static 3D versions of the presentation figures (typical walk per class; class-2 walks that look like
class 0, with and without labels), for the thesis. Two renderings of the same subsampled frames:

  H36M skeletons   matplotlib 3D (render_h36m_gif.render_h36m_trail), fast, always made
  SMPL meshes      Blender (render_smpl_with_blender.py --trail), one still per sequence, composed into one figure
                   with a shared distance axis; only with --blender (local Blender or Colab)

Every sequence is aligned so that it walks along +x from x = 0 (rotation about the vertical axis), floor at 0.
All rows share one distance scale (orthographic camera with a fixed scale), so speed and step length are comparable.

Output: thesis/results/rq1_evaluation_motivation/2_label_hides_gait/render_3d/
        {<scenario>_h36m.png, <scenario>_smpl.png, vertices/*.npy, smpl_rows/*.png}
Usage: python -m thesis.experiments.analysis.render_3d_figures                       (vertices + H36M figures)
       python -m thesis.experiments.analysis.render_3d_figures --blender "<path to blender>"   (+ SMPL renders)
       add --gpu on Colab for Cycles on the GPU
"""

import argparse
import subprocess
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch

from thesis.experiments.analysis.dataset_overview import CLASS_COLORS
from thesis.experiments.analysis.foundation_check import RQ1_DIR
from thesis.experiments.analysis.presentation_gifs import FPS, MUTED, selected_sequences
from thesis.experiments.common import DEFAULT_CONFIG, load_protocol_config, repo_path, results_dir
from thesis.src.utils.rendering.render_h36m_gif import render_h36m_trail
from thesis.src.utils.selection_metrics import H36M_REGRESSOR_PATH, SMPL_MODEL_PATH

SCENARIOS = {"typical_by_class": ("typical_by_class.gif", True),
             "class2_like_class0": ("class2_like_class0.gif", True),
             "class2_like_class0_hidden": ("class2_like_class0.gif", False)}
CENTER_X, ORTHO_SCALE, ASPECT = 3.3, 7.6, 3.7   # view from -0.5 to 7.1 m, about 2 m high


def aligned_frames(pose, trans, frames, direction=None):
    """SMPL vertices (F, 6890, 3) and H36M joints (F, 17, 3) of the given frames, rotated about the vertical axis so
    that the pelvis walks along +x from x = 0, floor at y = 0. direction: optional fixed walking direction (dx, dz) in
    world axes instead of first -> last pelvis; (0, 1) keeps the data axes: columns (z, y, -x) of the world."""
    from smplx.body_models import SMPL
    p = torch.as_tensor(np.asarray(pose)[frames], dtype=torch.float32).reshape(len(frames), 72)
    with torch.no_grad():
        verts = SMPL(model_path=repo_path(SMPL_MODEL_PATH), num_betas=10).eval()(
            betas=torch.zeros(len(p), 10), body_pose=p[:, 3:], global_orient=p[:, :3]).vertices.numpy()
    verts = verts + np.asarray(trans)[frames][:, None, :]
    joints = np.einsum("jv,fvc->fjc", np.load(repo_path(H36M_REGRESSOR_PATH)), verts)
    start = joints[0, 0].copy()
    d = joints[-1, 0, [0, 2]] - start[[0, 2]] if direction is None else np.asarray(direction, dtype=float)
    dx, dz = d / (np.linalg.norm(d) + 1e-8)
    rot = np.array([[dx, 0, dz], [0, 1, 0], [-dz, 0, dx]])         # rotation about y: walking direction -> +x
    floor = verts[..., 1].min()
    out = []
    for a in (verts, joints):
        a = (a - start) @ rot.T
        a[..., 1] += start[1] - floor
        out.append(a.astype(np.float32))
    return out


def title_of(r, show_label):
    return f"class {int(r.sev)}" if show_label else "class ?"


def render_blender(npy, png, color, args):
    cmd = [sys.executable, "-m", "thesis.src.utils.rendering.render_smpl_with_blender", "--vertices_npy", str(npy),
           "--trail", "--sequence_key", npy.stem, "--output_path", str(png), "--color", color, "--blender",
           args.blender, "--resolution", str(args.resolution), "--aspect", str(ASPECT), "--ortho_scale",
           str(ORTHO_SCALE), "--center_x", str(CENTER_X), "--samples", str(args.samples), "--render_engine",
           args.engine] + (["--gpu"] if args.gpu else [])
    subprocess.run(cmd, check=True)


def compose(pngs, titles, distances, out_path, width=6.3):
    """Stack the row renders with a shared distance axis in metres (orthographic: same scale in every row)."""
    x0, x1 = CENTER_X - ORTHO_SCALE / 2, CENTER_X + ORTHO_SCALE / 2
    h = ORTHO_SCALE / ASPECT
    fig, axes = plt.subplots(len(pngs), 1, figsize=(width, width / ASPECT * len(pngs) + 0.45), sharex=True)
    for ax, png, title, dist in zip(axes, pngs, titles, distances):
        img = plt.imread(png)
        if img.shape[-1] == 4:                                       # transparent render on a white page
            img = img[..., :3] * img[..., 3:] + (1 - img[..., 3:])
        ax.imshow(img, extent=[x0, x1, 0, h], aspect="equal")
        ax.set_yticks([])
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.text(x0 + 0.05, h - 0.08, title, fontsize=9, va="top")
        ax.text(x1 - 0.05, h - 0.08, f"{dist:.1f} m in 4 s", fontsize=8, color=MUTED, ha="right", va="top")
    axes[-1].set_xlabel("distance walked (m)")
    fig.subplots_adjust(left=0.02, right=0.98, top=0.99, bottom=0.45 / fig.get_figheight(), hspace=0.06)
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--seconds", type=float, default=4.0)
    parser.add_argument("--every", type=int, default=10, help="Frames between copies")
    parser.add_argument("--blender", default=None, help="Blender executable; without it only the H36M figures")
    parser.add_argument("--gpu", action="store_true", help="Cycles on the GPU (Colab)")
    parser.add_argument("--engine", default="CYCLES", choices=["CYCLES", "BLENDER_EEVEE"])
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--resolution", type=int, default=1800, help="Width of one row render (px)")
    parser.add_argument("--index", default="sev", help="severity-index variant of label_hides_motion --features")
    args = parser.parse_args()
    cfg = load_protocol_config(args.config)
    index_dir = "2_label_hides_gait" + ("" if args.index == "sev" else f"_{args.index}")
    out = results_dir(f"{RQ1_DIR}/{index_dir}/render_3d")
    (out / "vertices").mkdir(exist_ok=True)
    (out / "smpl_rows").mkdir(exist_ok=True)

    scenarios, seqs = selected_sequences(cfg, index_dir)
    for name, (source, show_label) in SCENARIOS.items():
        rows = scenarios[source]
        h36m, pngs, titles, dists = [], [], [], []
        for i, r in enumerate(rows):
            s = seqs[r.key]
            frames = list(range(0, min(int(args.seconds * FPS) + 1, len(s["pose"])), args.every))
            verts, joints = aligned_frames(s["pose"], s["trans"], frames)
            npy = out / "vertices" / f"{name}_{i}_{r.key}.npy"
            np.save(npy, verts)
            h36m.append(joints)
            titles.append(title_of(r, show_label))
            dists.append(float(joints[-1, 0, 0]))
            color = CLASS_COLORS[int(r.sev)] if show_label else MUTED
            if args.blender:
                png = out / "smpl_rows" / f"{name}_{i}.png"
                render_blender(npy, png, color, args)
                pngs.append(png)
        colors = [CLASS_COLORS[int(r.sev)] if show_label else MUTED for r in rows]
        render_h36m_trail(h36m, titles, colors, out / f"{name}_h36m.png", every=1, x_max=CENTER_X + ORTHO_SCALE / 2)
        if args.blender:
            compose(pngs, titles, dists, out / f"{name}_smpl.png")
        print(f"{name}: {len(rows)} rows, {len(frames)} copies each")
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
