"""
Sanity check of the walking strata (thesis.src.walking_strata) on the real data, before the rerun.

  strata_gallery.png        per stratum: root speed over the evaluated window (first 200 frames) and the root path
                            seen from above, for 12 random recordings (fixed seed) and the stratum median speed
  former_termination.png    the 51 recordings that were gait termination: speed over the evaluated window, grouped by
                            their new stratum (where they actually stop, if at all)
  window_labels.png         per-window training labels along three long recordings: one-shot windows (200 frames,
                            stride 100) and AR windows (60 frames), above the root speed of the recording

Output: thesis/results/strata_sanity/
Usage:  python -m thesis.experiments.analysis.strata_sanity
"""

import json

import matplotlib.pyplot as plt
import numpy as np

from thesis.src.walking_strata import REPORT_NAMES as DISPLAY
from thesis.experiments.analysis.dataset_overview import STRATA, STRATA_COLORS
from thesis.experiments.common import DEFAULT_CONFIG, load_protocol_config, repo_path, results_dir
from thesis.src import walking_strata as ws

COLORS = dict(zip(STRATA, STRATA_COLORS))
INK, INK2, MUTED, GRID, SURFACE = "#1f1e1c", "#52514e", "#898781", "#e1e0d9", "#fcfcfb"
FPS = ws.FPS


def speed(trans):
    return ws.smoothed_speed(np.asarray(trans))[1]


def aligned_path(trans):
    """Planar root path from the start, rotated so the observed frames point along +x."""
    p = np.asarray(trans)[:, [0, 2]] - np.asarray(trans)[0, [0, 2]]
    d = p[min(ws.PREFIX_LEN, len(p) - 1)]
    if np.linalg.norm(d) < 0.05:
        d = p[-1]
    a = -np.arctan2(d[1], d[0]) if np.linalg.norm(d) > 1e-6 else 0.0
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return p @ rot.T


def style(ax):
    ax.grid(color=GRID, lw=0.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=7.5)


def gallery(trans, labels, sev, out_path, n=12, seed=0):
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(len(STRATA), 2, figsize=(6.3, 8.6), gridspec_kw={"width_ratios": [1.6, 1]})
    for row, s in enumerate(STRATA):
        keys = sorted(k for k, v in labels.items() if v == s and k in trans)
        pick = rng.choice(keys, size=min(n, len(keys)), replace=False)
        ax, pa = axes[row]
        ax.axvspan(0, ws.PREFIX_LEN / FPS, color=GRID, alpha=0.7, lw=0)
        curves = []
        for k in pick:
            v = speed(trans[k][:ws.EVAL_LEN])
            curves.append(v)
            ax.plot(np.arange(len(v)) / FPS, v, color=COLORS[s], lw=0.8, alpha=0.6)
            path = aligned_path(trans[k][:ws.EVAL_LEN])
            pa.plot(path[:, 0], path[:, 1], color=COLORS[s], lw=0.8, alpha=0.6)
            pa.plot(0, 0, "o", color=INK, ms=2)
        all_v = [speed(trans[k][:ws.EVAL_LEN]) for k in keys]
        L = max(len(v) for v in all_v)
        med = np.nanmedian([np.pad(v, (0, L - len(v)), constant_values=np.nan) for v in all_v], axis=0)
        ax.plot(np.arange(L) / FPS, med, color=INK, lw=1.6)
        cls = np.bincount([sev[k] for k in keys], minlength=4)
        ax.text(0.99, 0.95, f"{DISPLAY[s]}: n = {len(keys)}  (classes 0-3: {', '.join(map(str, cls))})",
                transform=ax.transAxes, ha="right", va="top", fontsize=7.5, color=INK)
        ax.set_ylim(0, 2.0)
        ax.set_xlim(0, ws.EVAL_LEN / FPS)
        ax.set_ylabel("speed (m/s)", fontsize=8)
        pa.set_aspect("equal", adjustable="datalim")
        style(ax)
        style(pa)
    axes[-1, 0].set_xlabel("time (s)", fontsize=8.5)
    axes[-1, 1].set_xlabel("path from above (m)", fontsize=8.5)
    fig.tight_layout(h_pad=0.6)
    fig.savefig(out_path, dpi=250, facecolor=SURFACE)
    plt.close(fig)


def former_termination(trans, old, new, out_path):
    keys = [k for k, v in old.items() if v == "Gait_Termination" and k in trans]
    groups = [s for s in STRATA if any(new[k] == s for k in keys)]
    fig, axes = plt.subplots(1, len(groups), figsize=(6.3, 2.3), sharey=True)
    for ax, s in zip(np.atleast_1d(axes), groups):
        ks = [k for k in keys if new[k] == s]
        ax.axvspan(0, ws.PREFIX_LEN / FPS, color=GRID, alpha=0.7, lw=0)
        for k in ks:
            v = speed(trans[k][:ws.EVAL_LEN])
            ax.plot(np.arange(len(v)) / FPS, v, color=COLORS[s], lw=0.8, alpha=0.7)
        ax.text(0.03, 0.97, f"now {DISPLAY[s]}\nn = {len(ks)}", transform=ax.transAxes, va="top", fontsize=7.5)
        ax.set_xlabel("time (s)", fontsize=8)
        ax.set_ylim(0, 2.0)
        style(ax)
    np.atleast_1d(axes)[0].set_ylabel("speed (m/s)", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=250, facecolor=SURFACE)
    plt.close(fig)


def window_labels(trans, labels, sev, cfg, out_path, n=3):
    """Long recordings with the most different one-shot window labels."""
    max_len, stride = cfg['windowing']['max_sequence_len'], cfg['windowing'].get('full_seq_step_size', 100)
    win, step = cfg['windowing']['total_window_size'], cfg['windowing']['step_size']
    min_travel = cfg['windowing']['min_z_travel']

    def oneshot(t):
        starts = list(range(0, len(t) - max_len + 1, stride))
        if starts[-1] != len(t) - max_len:
            starts.append(len(t) - max_len)
        return [(s, max_len, ws.classify_training_window(t[s:s + max_len], min_travel)) for s in starts]

    def ar(t):
        return [(s, win, ws.classify_training_window(t[s:s + win], min_travel))
                for s in range(0, len(t) - win + 1, step)]

    # one long walking recording of class 0-1 (most different AR labels) and the two class-2 recordings with the most
    # different one-shot labels
    walk = [k for k in trans if sev[k] < 2 and len(trans[k]) >= 300]
    walk = max(walk, key=lambda k: (len({lab for *_, lab in ar(trans[k])}), len(trans[k])))
    long = [k for k in trans if len(trans[k]) >= 450 and sev[k] == 2]
    score = {k: len({lab for *_, lab in oneshot(trans[k])}) + 0.01 * len(trans[k]) for k in long}
    keys = [walk] + sorted(long, key=lambda k: -score[k])[:n - 1]
    fig, axes = plt.subplots(n, 1, figsize=(6.3, 2.2 * n))
    for ax, k in zip(np.atleast_1d(axes), keys):
        t = trans[k]
        v = speed(t)
        ax.plot(np.arange(len(v)) / FPS, v, color=INK, lw=1.0)
        for row, (name, wins) in enumerate((("one-shot", oneshot(t)), ("AR", ar(t)))):
            y0 = 2.05 + 0.22 * row + (0.1 if name == "AR" else 0)
            for i, (s, L, lab) in enumerate(wins):
                yy = y0 + (0.09 if (name == "one-shot" and i % 2) else 0)
                ax.plot([s / FPS, (s + L) / FPS], [yy, yy], color=COLORS[lab], lw=3.5 if name == "AR" else 2.5,
                        solid_capstyle="butt")
            ax.text(-0.3, y0, name, ha="right", va="center", fontsize=7)
        ax.text(0.99, 0.62, f"class {sev[k]}, recording label: {DISPLAY[labels[k]]}", transform=ax.transAxes,
                ha="right", fontsize=7.5, color=INK2)
        ax.set_ylim(0, 2.6)
        ax.set_xlim(0, len(v) / FPS)
        ax.set_yticks([0, 0.5, 1.0, 1.5])
        ax.set_ylabel("speed (m/s)", fontsize=8)
        style(ax)
    np.atleast_1d(axes)[-1].set_xlabel("time (s)", fontsize=8.5)
    handles = [plt.Line2D([], [], color=COLORS[s], lw=3) for s in STRATA]
    fig.legend(handles, [DISPLAY[s] for s in STRATA], loc="lower center", ncol=5, fontsize=7.5, frameon=False)
    fig.tight_layout(rect=(0.03, 0.04, 1, 1))
    fig.savefig(out_path, dpi=250, facecolor=SURFACE)
    plt.close(fig)


def main():
    cfg = load_protocol_config(DEFAULT_CONFIG)
    out = results_dir("strata_sanity")
    trans = ws.load_root_positions(repo_path(cfg['data']['smpl_path']))
    trans = {k: t for k, t in trans.items() if len(t) >= cfg['windowing']['total_window_size']}
    labels = json.loads(ws.LABEL_FILE.read_text())
    old = json.loads(repo_path("thesis/data/metadata/walking_strata_labels_200f_old_with_termination.json").read_text())
    with open(repo_path(cfg['data']['severity_labels_path'])) as f:
        sev = json.load(f)["key_to_severity"]
    gallery(trans, labels, sev, out / "strata_gallery.png")
    former_termination(trans, old, labels, out / "former_termination.png")
    window_labels(trans, labels, sev, cfg, out / "window_labels.png")
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
