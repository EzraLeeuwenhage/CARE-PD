"""
Methodology 6.6: schematic of the network (backbone_spatiotemporal.py).

(a) the network as a pipeline: normalized state -> per-joint projections + embeddings -> 4 factored attention blocks
    -> final layer norm -> zero-initialized linear heads -> flow velocity; the conditioning vector w (flow time, class,
    gated observed-frame descriptors) modulates every block.
(b) one block: three pre-norm sublayers (attention over the tokens of a frame, attention over the frames of a token,
    feed-forward), each with a residual connection and a layer norm modulated by w; token grids show which tokens
    attend to each other.

Output: thesis/results/network_figure/network.{pdf,png}
Usage:  python -m thesis.experiments.analysis.network_figure
"""

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle

from thesis.experiments.common import results_dir

INK, INK2, MUTED, GRID, SURFACE = "#1f1e1c", "#52514e", "#898781", "#e1e0d9", "#fcfcfb"
BLUE, BLUE_L, ORANGE, ORANGE_L, OBS = "#2a78d6", "#d6e6f8", "#eb6834", "#fbe3d8", "#c9c8c2"
FS = 6.3


def box(ax, x, y, w, h, text, ec=INK2, fc="white", lw=0.8, fs=FS, color=INK, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.08", ec=ec, fc=fc, lw=lw))
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=fs,
        color=color,
        fontweight="bold" if bold else "normal",
        linespacing=1.25,
    )


def arrow(ax, x0, y0, x1, y1, color=INK2, lw=0.8, style="-|>", ls="-"):
    ax.annotate(
        "",
        xy=(x1, y1),
        xytext=(x0, y0),
        arrowprops=dict(arrowstyle=style, color=color, lw=lw, ls=ls, shrinkA=0, shrinkB=0, mutation_scale=7),
    )


def plus(ax, x, y, r=0.17):
    ax.add_patch(Circle((x, y), r, ec=INK2, fc="white", lw=0.8))
    ax.text(x, y - 0.01, "+", ha="center", va="center", fontsize=FS + 1, color=INK)


def token_grid(ax, x0, y_top, mode, cols=22, rows=25, c=0.075, n_obs=3, n_pad=4):
    """Frames as columns (time left to right), 24 joint tokens + root token as rows (root at the bottom).
    mode 'joints': one frame (column) highlighted; mode 'frames': one token (row) highlighted, padding masked."""
    for k in range(cols):
        obs, pad = k < n_obs, k >= cols - n_pad
        for r in range(rows):
            fc = OBS if obs else ("white" if pad else BLUE_L)
            hatch = "/////" if pad else None
            ec = GRID
            if mode == "joints" and k == 9:
                fc, ec = ORANGE, ORANGE
            if mode == "frames" and r == 6 and not pad:
                fc, ec = ORANGE, ORANGE
            ax.add_patch(Rectangle((x0 + k * c, y_top - (r + 1) * c), c, c, fc=fc, ec=ec, lw=0.3, hatch=hatch))
    w, h = cols * c, rows * c
    # root token row marker
    ax.add_patch(Rectangle((x0, y_top - h), w, c, fc="none", ec=INK2, lw=0.6))
    ax.text(x0 + w / 2, y_top - h - 0.08, r"frames $\rightarrow$", ha="center", va="top", fontsize=FS - 1, color=INK2)
    ax.text(x0 - 0.1, y_top - h / 2, "tokens", ha="right", va="center", rotation=90, fontsize=FS - 1, color=INK2)
    return x0, y_top - h, w, h


def main():
    fig, ax = plt.subplots(figsize=(7.4, 5.0), facecolor=SURFACE)
    ax.set_xlim(0, 14.4)
    ax.set_ylim(0.9, 10.3)
    ax.set_aspect("equal")
    ax.axis("off")

    # ---------------------------------------------------------------- (a) the network
    ax.text(0.2, 10.05, "(a) Network", fontsize=FS + 1.5, color=INK, fontweight="bold", va="center")
    px, pw = 2.75, 3.95  # pipeline column
    cx = px + pw / 2

    # input: observed frames, continuation, padding
    n_obs, n_gen, n_pad, c = 3, 11, 3, 0.2
    x0 = cx - (n_obs + n_gen + n_pad) * c / 2
    for i in range(n_obs + n_gen + n_pad):
        fc = OBS if i < n_obs else (BLUE_L if i < n_obs + n_gen else "white")
        ax.add_patch(
            Rectangle(
                (x0 + i * c, 9.35),
                c,
                0.32,
                fc=fc,
                ec=GRID if i < n_obs + n_gen else MUTED,
                lw=0.4,
                hatch="/////" if i >= n_obs + n_gen else None,
            )
        )
    ax.text(x0 + n_obs * c / 2, 9.75, "observed", ha="center", va="bottom", fontsize=FS - 1, color=INK2)
    ax.text(x0 + (n_obs + n_gen / 2) * c, 9.75, "continuation", ha="center", va="bottom", fontsize=FS - 1, color=INK2)
    ax.text(
        x0 + (n_obs + n_gen + n_pad / 2) * c, 9.75, "padding", ha="center", va="bottom", fontsize=FS - 1, color=INK2
    )
    ax.text(
        cx,
        9.2,
        r"frame $f$:  $\mathbf{x}^f_\tau = (\vec{\omega}^{\,f}_0, \dots, \vec{\omega}^{\,f}_{23},"
        r" \dot{\mathbf{r}}^f)^\top$",
        ha="center",
        va="top",
        fontsize=FS + 0.5,
        color=INK,
    )

    arrow(ax, cx, 8.8, cx, 8.55)
    box(
        ax,
        px,
        7.85,
        pw,
        0.7,
        "lin. proj. per joint and for the root\n"
        r"$\rightarrow$ 25 tokens $\times$ 256 per frame",
    )
    arrow(ax, cx, 7.85, cx, 7.6)
    box(ax, px, 6.9, pw, 0.7, "+ emb.: token, frame,\nobserved / generated")
    arrow(ax, cx, 6.9, cx, 6.6)
    bx0, by0, bw, bh = px, 5.0, pw, 1.6
    box(ax, bx0, by0, bw, bh, "factored attention\nblock", ec=ORANGE, fc=ORANGE_L, lw=1.4, fs=FS + 0.5, bold=True)
    ax.text(bx0 + bw + 0.12, by0 + bh / 2, r"$\times 4$", fontsize=FS + 2, color=ORANGE, va="center", fontweight="bold")
    arrow(ax, cx, 5.0, cx, 4.7)
    box(ax, px, 4.15, pw, 0.55, "layer norm")
    # output heads: one linear head shared by the 24 joint tokens, one for the root token (both zero-initialized)
    jw, rw, gap = 2.4, 1.4, 0.15
    jx, rx = px, px + jw + gap
    arrow(ax, jx + jw / 2, 4.15, jx + jw / 2, 3.85)
    arrow(ax, rx + rw / 2, 4.15, rx + rw / 2, 3.85)
    box(ax, jx, 2.9, jw, 0.95, "joint tokens:\none shared lin. head\n(zero init.)")
    box(ax, rx, 2.9, rw, 0.95, "root token:\nlin. head\n(zero init.)")
    arrow(ax, jx + jw / 2, 2.9, jx + jw / 2, 2.6)
    arrow(ax, rx + rw / 2, 2.9, rx + rw / 2, 2.6)
    ax.text(
        jx + jw / 2,
        2.55,
        r"$\mathbf{v}^{\theta,f}_0, \dots, \mathbf{v}^{\theta,f}_{23}$",
        ha="center",
        va="top",
        fontsize=FS + 0.5,
        color=INK,
    )
    ax.text(
        rx + rw / 2, 2.55, r"$\mathbf{v}^{\theta,f}_\mathrm{root}$", ha="center", va="top", fontsize=FS + 0.5, color=INK
    )
    ax.text(cx, 2.05, "flow velocity of every coordinate", ha="center", va="top", fontsize=FS - 0.5, color=INK2)

    # conditioning vector w
    cw = 2.2
    box(ax, 0.2, 7.0, cw, 0.85, r"time $\tau$, class $y$" "\n(emb. + MLP)", ec=BLUE, fc="white")
    box(ax, 0.2, 3.25, cw, 1.05, "observed-frame\ndescriptors\n" r"(gated, $\leq 0.25$)", ec=BLUE, fc="white")
    pxp, pyp = 1.3, by0 + bh / 2
    plus(ax, pxp, pyp)
    arrow(ax, pxp, 7.0, pxp, pyp + 0.17, color=BLUE)
    arrow(ax, pxp, 4.3, pxp, pyp - 0.17, color=BLUE)
    arrow(ax, pxp + 0.17, pyp, bx0, pyp, color=BLUE, lw=1.1)
    ax.text((pxp + bx0) / 2 + 0.05, pyp + 0.08, r"$w$", ha="center", va="bottom", fontsize=FS + 2, color=BLUE)

    # ---------------------------------------------------------------- (b) one block
    ax.text(7.75, 10.05, "(b) Factored attention block", fontsize=FS + 1.5, color=INK, fontweight="bold", va="center")
    ox0, oy0, ow, oh = 7.75, 1.25, 3.75, 8.35
    ax.add_patch(Rectangle((ox0, oy0), ow, oh, fc="none", ec=ORANGE, lw=1.0, ls=(0, (4, 3))))
    # zoom lines from (a) to (b)
    for (xa, ya), (xb, yb) in (((bx0 + bw, by0 + bh), (ox0, oy0 + oh)), ((bx0 + bw, by0), (ox0, oy0))):
        ax.plot([xa + 0.65, xb], [ya, yb], color=ORANGE, lw=0.6, ls=(0, (2, 3)))

    sx, sw = 8.4, 2.7  # sublayer column inside the block
    scx = sx + sw / 2
    ax.text(scx, 9.45, "tokens in", ha="center", va="center", fontsize=FS, color=INK2)
    sublayers = [
        ("self-attention over the\n25 tokens of each frame\n(8 heads)", 7.0, "joints"),
        ("self-attention over the\nframes of each token\n(8 heads, padding masked)", 4.35, "frames"),
        ("feed-forward\n" r"256 $\rightarrow$ 512 $\rightarrow$ 256, SiLU", 1.7, None),
    ]
    y_in = 9.3
    for text, y_bot, grid in sublayers:
        ln_y, op_y, add_y = y_bot + 1.55, y_bot + 0.55, y_bot + 0.2
        arrow(ax, scx, y_in, scx, ln_y + 0.45)
        box(ax, sx, ln_y, sw, 0.45, r"layer norm $\cdot\,(1+\gamma) + \beta$", fs=FS - 0.5)
        arrow(ax, scx, ln_y, scx, op_y + 0.75)
        box(ax, sx, op_y, sw, 0.75, text, ec=INK2, fc=BLUE_L if grid else "white", fs=FS - 0.5)
        arrow(ax, scx, op_y, scx, add_y + 0.17)
        plus(ax, scx, add_y)
        # residual connection
        ry = y_in - 0.12
        ax.plot([scx, sx + sw + 0.2, sx + sw + 0.2], [ry, ry, add_y], color=MUTED, lw=0.7)
        arrow(ax, sx + sw + 0.2, add_y, scx + 0.17, add_y, color=MUTED, lw=0.7)
        # modulation by w
        ax.text(sx - 0.42, ln_y + 0.22, r"$w$", ha="center", va="center", fontsize=FS + 1, color=BLUE)
        arrow(ax, sx - 0.3, ln_y + 0.22, sx, ln_y + 0.22, color=BLUE)
        # token grid next to the attention sublayers
        if grid:
            gx, gy, gw, gh = token_grid(ax, 12.15, op_y + 1.55, grid)
            ax.plot([sx + sw + 0.2, gx - 0.4], [op_y + 0.38, gy + gh / 2], color=MUTED, lw=0.5, ls=(0, (1, 2)))
            label = (
                "one frame: its 25 tokens\nattend to each other"
                if grid == "joints"
                else "one token: its frames attend\nto each other; padding masked"
            )
            ax.text(gx + gw / 2, gy - 0.28, label, ha="center", va="top", fontsize=FS - 1, color=INK2)
        y_in = add_y - 0.17
    ax.text(scx, 1.45, "tokens out", ha="center", va="center", fontsize=FS, color=INK2)
    arrow(ax, scx, y_in, scx, 1.58)

    # legend for the grids
    lx = 12.15
    for i, (fc, hatch, lab) in enumerate(
        ((OBS, None, "observed frame"), (BLUE_L, None, "generated frame"), ("white", "/////", "padding"))
    ):
        ly = 3.2 - i * 0.28
        ax.add_patch(
            Rectangle((lx, ly - 0.06), 0.13, 0.13, fc=fc, ec=GRID if not hatch else MUTED, lw=0.4, hatch=hatch)
        )
        ax.text(lx + 0.22, ly, lab, va="center", fontsize=FS - 0.5, color=INK2)

    out = results_dir("network_figure")
    fig.savefig(out / "network.pdf", facecolor=SURFACE, bbox_inches="tight", pad_inches=0.03)
    fig.savefig(out / "network.png", dpi=250, facecolor=SURFACE, bbox_inches="tight", pad_inches=0.03)
    print(f"Saved: {out}/network.pdf")


if __name__ == "__main__":
    main()
