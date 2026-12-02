"""Renders H36M skeleton sequences: a three-way GIF (ground truth, prior, generated) and static 3D trails."""

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

h36m_joint_paths = [[10, 9, 8, 7, 0, 1, 2, 3], [0, 4, 5, 6], [8, 11, 12, 13], [8, 14, 15, 16]]


def render_three_way_gif(
    gt_seq,
    prior_seq,
    gen_seq,
    severity,
    output_path,
    fps=15,
    elev=35,
    azim=110,
    roll=0,
    gen_severity=None,
    is_stratum=None,
    gt_severity=None,
    paper=False,
):
    """Renders ground truth, prior and generated sequence side by side as a GIF.

    `paper=True` gives the thesis style: no figure title (the caption names the anchor), short panel titles and
    time in seconds.
    """
    num_frames = min(gt_seq.shape[0], prior_seq.shape[0], gen_seq.shape[0])

    # Pool spatial bounds once across all frames and joints
    all_x = np.concatenate([gt_seq[:, :, 0], prior_seq[:, :, 0], gen_seq[:, :, 0]])  # Lateral
    all_y = np.concatenate([gt_seq[:, :, 2], prior_seq[:, :, 2], gen_seq[:, :, 2]])  # Forward Travel
    all_z = np.concatenate([gt_seq[:, :, 1], prior_seq[:, :, 1], gen_seq[:, :, 1]])  # Vertical Height

    x_pad, y_pad, z_pad = 0.4, 0.5, 0.2
    x_min, x_max = float(np.min(all_x) - x_pad), float(np.max(all_x) + x_pad)
    y_min, y_max = float(np.min(all_y) - y_pad), float(np.max(all_y) + y_pad)
    z_min = float(min(0.0, np.min(all_z) - z_pad))
    z_max = float(max(2.0, np.max(all_z) + z_pad))

    aspect_ratio = [max(x_max - x_min, 1.5), max(y_max - y_min, 2.0), max(z_max - z_min, 2.0)]

    # Infer is_stratum if not explicitly passed
    if is_stratum is None:
        is_stratum = not isinstance(severity, (int, np.integer)) and not (
            isinstance(severity, str) and severity.isdigit()
        )

    if is_stratum:
        clean_stratum = str(severity).replace("_", " ")
        title_text = f"Ground-truth and Synthetic Motion | Walking Stratum: {clean_stratum}"
    else:
        title_text = f"Ground-truth and Synthetic Motion | Severity Class: {severity}"

    fig = plt.figure(figsize=(12, 4), dpi=100)  # reduce dpi further if necessary for speed
    if not paper:
        fig.suptitle(title_text, fontsize=12, fontweight="bold", y=0.98)

    axes = [
        fig.add_subplot(131, projection="3d"),
        fig.add_subplot(132, projection="3d"),
        fig.add_subplot(133, projection="3d"),
    ]

    titles = [
        "1. Original Ground Truth" if gt_severity is None else f"1. Original Ground Truth (GT Class: {gt_severity})",
        "2. Generated FM Prior (x_0)",
        "3. Synthetic Model Output"
        if gen_severity is None
        else f"3. Synthetic Model Output (Gen Class: {gen_severity})",
    ]
    if paper:
        titles = [
            "real",
            "prior (start of the flow)",
            "generated" if gen_severity is None else f"generated (class {gen_severity})",
        ]

    # Initialize 3D axis projections and title text objects only once
    title_text_objs = []
    for ax, title in zip(axes, titles):
        ax.view_init(elev=elev, azim=azim, roll=roll)
        ax.set_xlim3d([x_min, x_max])
        ax.set_ylim3d([y_min, y_max])
        ax.set_zlim3d([z_min, z_max])
        ax.set_box_aspect(aspect_ratio)
        t_obj = ax.set_title(f"{title}\nFrame: 0/{num_frames}", fontsize=10, pad=6)
        title_text_objs.append((t_obj, title))
        ax.set_xticklabels([])
        ax.set_yticklabels([])
        ax.set_zticklabels([])

    # Instantiate persistent Line3D artists once
    colors = ["cornflowerblue", "grey", "salmon"]
    lines = []
    for ax, col in zip(axes, colors):
        sub_lines = [
            ax.plot([], [], [], color=col, linewidth=2, marker="o", markersize=2.5)[0] for _ in h36m_joint_paths
        ]
        lines.append(sub_lines)

    seqs = [gt_seq, prior_seq, gen_seq]

    # Update callback
    def update(frame):
        for sub_lines, seq in zip(lines, seqs):
            for line, path in zip(sub_lines, h36m_joint_paths):
                xs = seq[frame, path, 0]
                ys = seq[frame, path, 2]
                zs = seq[frame, path, 1]
                line.set_data(xs, ys)
                line.set_3d_properties(zs)

        for t_obj, base_title in title_text_objs:
            t_obj.set_text(
                f"{base_title}\n{frame / 30:.1f} s"
                if paper
                # data at 30 fps, GIF plays at `fps`
                else f"{base_title}\nFrame: {frame + 1}/{num_frames}"
            )

    interval = int((1 / fps) * 1000)
    ani = FuncAnimation(fig, update, frames=num_frames, interval=interval, blit=False)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    ani.save(output_path, writer="pillow", fps=fps)
    plt.close(fig)

    return output_path


def project_ortho(points, elev=12, azim=20):
    """Projects 3D points (..., 3) = (forward, height, sideways) to the screen (..., 2).

    The view is turned by `azim` degrees about the vertical axis and seen from `elev` degrees above, so that the
    walk runs from left to right.
    """
    a, e = np.radians(azim), np.radians(elev)
    fwd, up, side = points[..., 0], points[..., 1], points[..., 2]
    sx = fwd * np.cos(a) + side * np.sin(a)
    depth = -fwd * np.sin(a) + side * np.cos(a)
    sy = up * np.cos(e) + depth * np.sin(e)
    return np.stack([sx, sy], axis=-1)


def render_h36m_trail(
    seqs,
    titles,
    colors,
    output_path,
    every=8,
    width=6.3,
    elev=12,
    azim=20,
    x_max=None,
    frame_colors=None,
    annotate=None,
    floor_side=0.6,
    x_min=-0.4,
):
    """Draws walks as static 3D trails: one row per sequence, one skeleton every `every` frames.

    The skeletons go from light to dark over time, on a floor with 1 m marks. All rows share view and scale, so
    distances are comparable. There is no figure title (the caption names the walk).

    Args:
        seqs: List of (T, 17, 3) H36M sequences, aligned so that column 0 is the walking direction (starting
            at 0), column 1 the height and column 2 the sideways direction.
        titles: Label of each row.
        colors: Colour of each row.
        output_path: File to save.
        every: Draw one skeleton every this many frames.
        width: Figure width in inches.
        elev: Camera elevation in degrees.
        azim: Camera rotation about the vertical axis in degrees.
        x_max: End of the floor along the walking direction (default: the furthest point plus 0.4 m).
        frame_colors: Optional per row a list with one opaque colour per drawn skeleton, instead of the fading trail.
        annotate: Optional callback annotate(ax, row, project), called after a row is drawn. `project` maps 3D
            points (..., 3) to the 2D screen of that row (for arrows and labels).
        floor_side: Half width of the floor sideways, or a (low, high) range in metres.
        x_min: Start of the floor along the walking direction.
    """
    x_max = x_max or max(float(np.max(s[:, :, 0])) for s in seqs) + 0.4
    # sideways extent of the floor: half width around 0, or a (low, high) range in metres
    z_lo, z_hi = (-floor_side, floor_side) if np.isscalar(floor_side) else floor_side
    floor = np.array([[x_min, 0, z_lo], [x_max, 0, z_lo], [x_max, 0, z_hi], [x_min, 0, z_hi]])
    f2 = project_ortho(floor, elev, azim)
    height = max(float(np.max(s[:, :, 1])) for s in seqs)
    top = project_ortho(np.array([[0, height, z_lo]]), elev, azim)[0, 1] + 0.12
    if frame_colors is not None:  # tight crop above the skeletons (room for the title and labels)
        top = max(f2[:, 1].max(), max(float(project_ortho(s, elev, azim)[..., 1].max()) for s in seqs) + 0.2) + 0.25
    x0, x1, y0 = f2[:, 0].min(), f2[:, 0].max(), f2[:, 1].min()
    row_h = width * (top - y0) / (x1 - x0)
    fig, axes = plt.subplots(len(seqs), 1, figsize=(width, row_h * len(seqs)), dpi=300)
    for row, (ax, seq, title, color) in enumerate(zip(np.atleast_1d(axes), seqs, titles, colors)):
        ax.fill(f2[:, 0], f2[:, 1], color="#efefec", lw=0)
        for m in np.arange(np.ceil(x_min), x_max, 1.0):  # 1 m marks on the floor
            mk = project_ortho(np.array([[m, 0, z_lo], [m, 0, z_hi]]), elev, azim)
            ax.plot(mk[:, 0], mk[:, 1], color="#c8c7c2", lw=0.6)
            ax.text(mk[0, 0], mk[0, 1] - 0.03, f"{m:.0f} m", fontsize=5.5, color="#898781", ha="center", va="top")
        frames = list(range(0, seq.shape[0], every))
        for k in reversed(range(len(frames))):  # back to front: later (darker) copies on top
            p2 = project_ortho(seq[frames[k]], elev, azim)
            alpha, c = 0.3 + 0.7 * k / max(len(frames) - 1, 1), color
            if frame_colors is not None:
                alpha, c = 1.0, frame_colors[row][k]
            for path in h36m_joint_paths:
                ax.plot(p2[path, 0], p2[path, 1], color=c, lw=1.1, alpha=alpha, solid_capstyle="round")
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0 - 0.12, top)
        ax.set_aspect("equal")
        if annotate is not None:
            annotate(ax, row, lambda pts: project_ortho(np.asarray(pts, dtype=float), elev, azim))
        ax.axis("off")
        ax.text(x0, top, title, fontsize=8, va="top")
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0, hspace=0.02)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, facecolor="white")
    plt.close(fig)
    return output_path
