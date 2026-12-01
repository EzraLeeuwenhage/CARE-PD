"""
RQ1 motivation, presentation material: two GIFs of four walking sequences playing side by side (side view, the camera
follows the patient, ground marks every 0.5 m show the speed).

  typical_by_class.gif   one typical sequence per class 0-3 (classes 0-2: steady walking, severity index closest to the
                         class median; class 3: the mobile window of its only mobile recording with the median speed)
  class2_like_class0.gif four class-2 sequences from four different patients that walk like class 0 (most extreme
                         first, steady walking preferred)

Reads the outputs of label_hides_motion (run foundation_check and label_hides_motion first).
Output: thesis/results/rq1_evaluation_motivation/2_label_hides_gait/{typical_by_class.gif, class2_like_class0.gif,
        class2_like_class0_hidden.gif (same, class and patient hidden, neutral colour)}
Usage: python -m thesis.experiments.analysis.presentation_gifs [--config PATH] [--frames 150]
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.animation import FuncAnimation, PillowWriter

from thesis.experiments.analysis.dataset_overview import CLASS_COLORS
from thesis.experiments.analysis.foundation_check import RQ1_DIR, load
from thesis.experiments.analysis.label_hides_motion import smpl_joints
from thesis.experiments.common import DEFAULT_CONFIG, load_gt_sequences, load_protocol_config, results_dir
from thesis.src.care_pd.visualize_skel_walk_func import SMPL_joint_paths

STRATUM_PREFERENCE = {"steady walking": 0, "variable gait": 1, "gait initiation": 2}
INK, MUTED, SURFACE = "#1f1e1c", "#898781", "#fcfcfb"
FPS = 30


def pick_typical(seq, df, min_travel):
    """Classes 0-2: steady walking closest to the class median of the severity index. Class 3 (not in the severity
    index, one mobile recording): its mobile window with the median walking speed."""
    centers = seq.groupby("sev").sev_index.median()
    rows = []
    for c in range(3):
        d = seq[(seq.sev == c) & (seq.stratum == "steady walking")]
        rows.append(d.iloc[(d.sev_index - centers[c]).abs().argmin()])
    d = df[(df.sev == 3) & (df.disp_m >= min_travel)]
    rows.append(d.iloc[(d.mean_global_walking_speed - d.mean_global_walking_speed.median()).abs().argmin()])
    return rows


def pick_crossings(seq, n=4):
    d = seq[(seq.sev == 2) & (seq.looks_like == 0)].copy()
    d["pref"] = d.stratum.map(STRATUM_PREFERENCE).fillna(3)
    d = d.sort_values(["pref", "sev_index"]).drop_duplicates("patient")
    return [r for _, r in d.head(n).sort_values("sev_index").iterrows()]


def side_view(joints):
    """Distance along the walking direction and height, both in metres, per frame and joint."""
    pelvis = joints[:, 0]
    fwd = pelvis[-1] - pelvis[0]
    fwd = np.array([fwd[0], 0.0, fwd[2]]) / (np.linalg.norm(fwd[[0, 2]]) + 1e-8)
    x = (joints - pelvis[0]) @ fwd
    y = joints[..., 1] - joints[..., 1].min()
    return x, y


def render(rows, seqs, out_path, n_frames, show_label=True, titles=None):
    views = [side_view(smpl_joints(seqs[r.key]["pose"][:n_frames], seqs[r.key]["trans"][:n_frames])) for r in rows]
    n_frames = min(n_frames, *(len(x) for x, _ in views))
    fig, axes = plt.subplots(1, len(rows), figsize=(3.2 * len(rows), 3.6))
    lines, texts = [], []
    titles = titles or [f"class {int(r.sev)}  (patient {int(r.patient):03d})" if show_label else "class ?"
                        for r in rows]
    for ax, r, (x, y), title in zip(axes, rows, views, titles):
        ax.set_xlim(-1.0, 1.0)
        ax.set_ylim(-0.1, 1.9)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(title, fontsize=11 if len(titles[0]) < 30 else 9, color=INK)
        ax.plot([-1, 1], [0, 0], color=MUTED, lw=1)
        ticks = ax.plot([], [], "|", color=MUTED, ms=8)[0]
        color = CLASS_COLORS[int(r.sev)] if show_label else MUTED  # the colour would give the class away
        segs = [ax.plot([], [], color=color, lw=2.5, solid_capstyle="round")[0]
                for _ in SMPL_joint_paths]
        txt = ax.text(0, -0.1, "", ha="center", va="top", fontsize=8, color=MUTED)
        lines.append((segs, ticks))
        texts.append(txt)

    def update(t):
        artists = []
        for (segs, ticks), txt, (x, y) in zip(lines, texts, views):
            cx = x[t, 0]  # camera follows the pelvis
            for seg, path in zip(segs, SMPL_joint_paths):
                seg.set_data(x[t, path] - cx, y[t, path])
            marks = np.arange(np.floor(cx - 1), cx + 1.01, 0.5)
            ticks.set_data(marks - cx, np.zeros_like(marks))
            txt.set_text(f"{cx:.1f} m walked")
            artists += segs + [ticks, txt]
        return artists

    fig.tight_layout()
    anim = FuncAnimation(fig, update, frames=n_frames, interval=1000 / FPS, blit=True)
    anim.save(out_path, writer=PillowWriter(fps=FPS), dpi=80, savefig_kwargs={"facecolor": SURFACE})
    plt.close(fig)


def render_static(rows, seqs, out_path, show_label=True, seconds=4.0, every=8, x_min=-0.4, x_max=6.6, titles=None,
                  path_panel=False):
    """Static counterpart of render: the walkers below one another, one stick figure every `every` frames over
    `seconds`, placed where the patient was. All panels share one distance axis, so a faster walker spreads further
    to the right and a longer step shows as wider strides. Width: A4 text width. path_panel: add a top view of the
    root path of the whole evaluated window (first 200 frames) to the right of each row, start marked."""
    n = int(seconds * FPS)
    views = [side_view(smpl_joints(seqs[r.key]["pose"][:n], seqs[r.key]["trans"][:n])) for r in rows]
    titles = titles or [f"class {int(r.sev)}" if show_label else "class ?" for r in rows]
    y_max = 1.85
    width = 6.3                                          # inches, A4 text width
    side_share = 0.76 if path_panel else 0.96
    row = width * side_share * y_max / (x_max - x_min)   # equal aspect: the row height follows from the width
    fig = plt.figure(figsize=(width, row * len(rows) + 0.45))
    grid = fig.add_gridspec(len(rows), 2 if path_panel else 1, width_ratios=[side_share, 0.98 - side_share]
                            if path_panel else None)
    axes = [fig.add_subplot(grid[i, 0]) for i in range(len(rows))]
    for ax in axes[1:]:
        ax.sharex(axes[0])
    for i, (ax, r, (x, y), title) in enumerate(zip(axes, rows, views, titles)):
        color = CLASS_COLORS[int(r.sev)] if show_label else MUTED
        steps = range(0, len(x), every)
        for k, t in enumerate(steps):
            for path in SMPL_joint_paths:
                ax.plot(x[t, path], y[t, path], color=color, lw=1.1, solid_capstyle="round",
                        alpha=0.3 + 0.7 * k / max(len(steps) - 1, 1))
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(0, y_max)
        ax.set_aspect("equal")
        ax.set_yticks([])
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.text(x_min, y_max, title, fontsize=9 if len(title) < 30 else 7.5, color=INK, va="top")
        if i < len(rows) - 1:
            ax.tick_params(labelbottom=False)
        if path_panel:
            pa = fig.add_subplot(grid[i, 1])
            root = np.asarray(seqs[r.key]["trans"])[:, [0, 2]] - np.asarray(seqs[r.key]["trans"])[0, [0, 2]]
            pa.plot(root[:, 0], root[:, 1], color=color, lw=1.2)
            pa.plot(*root[0], "o", color=color, ms=3)
            pa.set_aspect("equal", adjustable="datalim")
            pa.set_xticks([])
            pa.set_yticks([])
            for sp in pa.spines.values():
                sp.set_color(MUTED)
            if i == 0:
                pa.set_title("path from above", fontsize=7.5, color=MUTED)
        ax.text(x_max, y_max, f"{x[-1, 0]:.1f} m in {seconds:.0f} s", fontsize=8, color=MUTED, ha="right", va="top")
    axes[-1].set_xlabel("distance walked (m)")
    fig.subplots_adjust(left=0.02, right=0.98, top=0.97 if path_panel else 0.99, bottom=0.45 / fig.get_figheight(),
                        hspace=0.08, wspace=0.05)
    fig.savefig(out_path, dpi=300, facecolor=SURFACE)
    plt.close(fig)


def selected_sequences(cfg, index_dir="2_label_hides_gait"):
    """The two presentation scenarios {"typical_by_class.gif": rows, "class2_like_class0.gif": rows} and the GT
    sequences {key: sequence} they need. index_dir: output folder of label_hides_motion (severity-index variant)."""
    seq = pd.read_csv(results_dir(f"{RQ1_DIR}/{index_dir}") / "sequences.csv")
    df, all_seqs = load(cfg)
    scenarios = {"typical_by_class.gif": pick_typical(seq, df, cfg['windowing']['min_z_travel']),
                 "class2_like_class0.gif": pick_crossings(seq)}
    keys = {r.key for rows in scenarios.values() for r in rows}
    return scenarios, {s["key"]: s for s in all_seqs if s["key"] in keys}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--frames", type=int, default=150, help="Frames per GIF (5 s at 30 fps)")
    args = parser.parse_args()
    cfg = load_protocol_config(args.config)
    out = results_dir(f"{RQ1_DIR}/2_label_hides_gait")
    scenarios, seqs = selected_sequences(cfg)
    for name, rows in scenarios.items():
        print(name)
        for r in rows:
            print(f"  class {r.sev}  patient {int(r.patient):03d}  {r.stratum:16s} step {r.mean_step_length:.2f} m  "
                  f"speed {r.mean_global_walking_speed:.2f} m/s  {r.key}")
        render(rows, seqs, out / name, args.frames)
        render_static(rows, seqs, out / name.replace(".gif", ".png"))
        if name == "class2_like_class0.gif":
            render(rows, seqs, out / "class2_like_class0_hidden.gif", args.frames, show_label=False)
            render_static(rows, seqs, out / "class2_like_class0_hidden.png", show_label=False)
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
