"""Plot style and figures shared by the analysis scripts: walking-strata bars and walking stick figures."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

from thesis.experiments.analysis.dataset_overview import CLASS_COLORS, DISPLAY, STRATA, STRATA_COLORS
from thesis.experiments.analysis.gait_data import FPS, smpl_joints
from thesis.src.care_pd.visualize_skel_walk_func import SMPL_joint_paths

INK, INK2, MUTED, GRID, SURFACE = "#1f1e1c", "#52514e", "#898781", "#e1e0d9", "#fcfcfb"


STRATA_RQ1 = [DISPLAY[s] for s in STRATA if s != "Gait_Termination"]


COLORS_RQ1 = dict(zip(STRATA_RQ1, [c for s, c in zip(STRATA, STRATA_COLORS) if s != "Gait_Termination"]))


def style(ax, axis="both"):
    ax.grid(axis=axis, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def plot_strata(tab, out_path):
    """Share of each stratum per class, with counts."""
    shares = tab.div(tab.sum(axis=1), axis=0)
    fig, ax = plt.subplots(figsize=(9, 3.6))
    left = np.zeros(len(tab))
    for name in tab.columns:
        color = COLORS_RQ1[name]
        ax.barh(range(len(tab)), shares[name], left=left, color=color, edgecolor=SURFACE, lw=2, label=name)
        for i, (v, n) in enumerate(zip(shares[name], tab[name])):
            if v > 0.06:
                ax.text(
                    left[i] + v / 2,
                    i,
                    str(n),
                    ha="center",
                    va="center",
                    fontsize=8,
                    color=INK if color in ("#eda100", "#e87ba4") else "white",
                )
        left += shares[name].values
    ax.set_yticks(range(len(tab)), [f"class {c} ({tab.loc[c].sum()})" for c in tab.index])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("share of sequences (stratum of the first 200 frames)")
    ax.legend(ncol=len(tab.columns), fontsize=8, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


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
    titles = titles or [
        f"class {int(r.sev)}  (patient {int(r.patient):03d})" if show_label else "class ?" for r in rows
    ]
    for ax, r, (x, y), title in zip(axes, rows, views, titles):
        ax.set_xlim(-1.0, 1.0)
        ax.set_ylim(-0.1, 1.9)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(title, fontsize=11 if len(titles[0]) < 30 else 9, color=INK)
        ax.plot([-1, 1], [0, 0], color=MUTED, lw=1)
        ticks = ax.plot([], [], "|", color=MUTED, ms=8)[0]
        color = CLASS_COLORS[int(r.sev)] if show_label else MUTED  # the colour would give the class away
        segs = [ax.plot([], [], color=color, lw=2.5, solid_capstyle="round")[0] for _ in SMPL_joint_paths]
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


def render_static(
    rows, seqs, out_path, show_label=True, seconds=4.0, every=8, x_min=-0.4, x_max=6.6, titles=None, path_panel=False
):
    """Static counterpart of render: the walkers below one another, one stick figure every `every` frames over
    `seconds`, placed where the patient was. All panels share one distance axis, so a faster walker spreads further
    to the right and a longer step shows as wider strides. Width: A4 text width. path_panel: add a top view of the
    root path of the whole evaluated window (first 200 frames) to the right of each row, start marked."""
    n = int(seconds * FPS)
    views = [side_view(smpl_joints(seqs[r.key]["pose"][:n], seqs[r.key]["trans"][:n])) for r in rows]
    titles = titles or [f"class {int(r.sev)}" if show_label else "class ?" for r in rows]
    y_max = 1.85
    width = 6.3  # inches, A4 text width
    side_share = 0.76 if path_panel else 0.96
    row = width * side_share * y_max / (x_max - x_min)  # equal aspect: the row height follows from the width
    fig = plt.figure(figsize=(width, row * len(rows) + 0.45))
    grid = fig.add_gridspec(
        len(rows), 2 if path_panel else 1, width_ratios=[side_share, 0.98 - side_share] if path_panel else None
    )
    axes = [fig.add_subplot(grid[i, 0]) for i in range(len(rows))]
    for ax in axes[1:]:
        ax.sharex(axes[0])
    for i, (ax, r, (x, y), title) in enumerate(zip(axes, rows, views, titles)):
        color = CLASS_COLORS[int(r.sev)] if show_label else MUTED
        steps = range(0, len(x), every)
        for k, t in enumerate(steps):
            for path in SMPL_joint_paths:
                ax.plot(
                    x[t, path],
                    y[t, path],
                    color=color,
                    lw=1.1,
                    solid_capstyle="round",
                    alpha=0.3 + 0.7 * k / max(len(steps) - 1, 1),
                )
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
    fig.subplots_adjust(
        left=0.02,
        right=0.98,
        top=0.97 if path_panel else 0.99,
        bottom=0.45 / fig.get_figheight(),
        hspace=0.08,
        wspace=0.05,
    )
    fig.savefig(out_path, dpi=300, facecolor=SURFACE)
    plt.close(fig)
