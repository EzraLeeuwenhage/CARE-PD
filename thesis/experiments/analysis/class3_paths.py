"""
Methodology: why walking strata are categories. Root paths of all class-3 sequences (full dataset, first 200 frames),
seen from above, with a zoom on the start: class 3 splits into two clearly different groups, standing still (planar
displacement below min_z_travel, the stationary stratum) and moving.

Output: thesis/results/rq1_evaluation_motivation/3_walk_types/class3_paths.png
Usage:  python -m thesis.experiments.analysis.class3_paths [--config PATH]
"""

import argparse

import matplotlib.pyplot as plt

from thesis.experiments.analysis.foundation_check import RQ1_DIR, load
from thesis.experiments.analysis.walk_types import INK, INK2, MUTED, SURFACE, aligned_path, style
from thesis.experiments.common import DEFAULT_CONFIG, load_protocol_config, results_dir

COLORS = {"standing still": "#1f9e57", "moving": "#2a78d6"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    args = parser.parse_args()
    cfg = load_protocol_config(args.config)
    thr = cfg["windowing"]["min_z_travel"]
    df, seqs = load(cfg)
    c3 = df[df.sev == 3].copy()
    c3["group"] = ["standing still" if d < thr else "moving" for d in c3.disp_m]
    trans = {s["key"]: s["trans"] for s in seqs if s["key"] in set(c3.key)}
    print(f"class 3: {len(c3)} sequences, {c3.patient.nunique()} patients, {c3.recording.nunique()} recordings")
    print(c3.groupby("group").disp_m.describe().round(2))

    fig, ax = plt.subplots(figsize=(6.3, 2.5), facecolor=SURFACE)
    ins = ax.inset_axes([0.52, 0.04, 0.24, 0.40])                          # zoom on the start: standing still
    for r in c3.sort_values("group", ascending=False).itertuples():        # standing still first, moving on top
        p = aligned_path(trans[r.key])
        c = COLORS[r.group]
        for a in ((ax, ins) if r.group == "standing still" else (ax,)):
            a.plot(p[:, 1], p[:, 0], color=c, lw=1.2, alpha=0.85)          # horizontal: forward to the right
            a.plot(p[-1, 1], p[-1, 0], "o", color=c, ms=3)
    for a in (ax, ins):
        a.plot(0, 0, "o", color=INK, ms=3.5, zorder=5)
    ax.set_xlim(-0.3, 5.1)
    ax.set_ylim(-1.0, 1.0)
    ax.set_aspect("equal")
    ax.set_xlabel("forward (m)")
    ax.set_ylabel("sideways (m)")
    style(ax)
    ins.set_xlim(-0.15, 0.55)
    ins.set_ylim(-0.35, 0.35)
    ins.set_aspect("equal")
    ins.set_xticks([])
    ins.set_yticks([])
    ins.set_facecolor(SURFACE)
    for sp in ins.spines.values():
        sp.set_color(MUTED)
    ins.set_title("standing still, zoomed", fontsize=6.5, color=INK2, pad=2)
    ax.indicate_inset_zoom(ins, edgecolor=MUTED, alpha=0.8)
    for g in ("moving", "standing still"):
        ax.plot([], [], color=COLORS[g], lw=2, label=f"{g} ({(c3.group == g).sum()})")
    ax.legend(fontsize=7.5, frameon=False, loc="upper left", handlelength=1.2)

    fig.tight_layout()
    out = results_dir(f"{RQ1_DIR}/3_walk_types") / "class3_paths.png"
    fig.savefig(out, dpi=200, facecolor=SURFACE)
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
