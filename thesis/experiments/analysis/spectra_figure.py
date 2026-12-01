"""
Appendix (gait features): mean angular-speed spectra per UPDRS gait class, the basis of the spectral SMPL features.

(a) amplitude spectrum of the worse ankle (the side with the lower 0.5-8 Hz area, as in ankle bradykinesia)
(b) power spectrum of the worse wrist as a share of its total power (the side with the higher 3-8 Hz share, as in
    wrist tremor), shown as a density in %/Hz so that the area under the curve over 3-8 Hz equals the feature.
Same computation as SMPLEvaluator.compute_clinical_metrics (thesis/src/evaluate_smpl.py). Same sequences as the
feature-distribution figure: all valid sequences, first 200 frames, mobile only (root travel >= min_z_travel).

Output: thesis/results/spectra/spectra.{pdf,png}
Usage:  python -m thesis.experiments.analysis.spectra_figure
"""

import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.transform import Rotation as R

from thesis.experiments.analysis.dataset_overview import CLASS_COLORS
from thesis.experiments.analysis.foundation_check import load
from thesis.experiments.common import DEFAULT_CONFIG, load_protocol_config, results_dir

FPS, NFFT = 30, 2048
L_ANKLE, R_ANKLE, L_WRIST, R_WRIST = 7, 8, 20, 21
INK, INK2, MUTED, GRID, SURFACE = "#1f1e1c", "#52514e", "#898781", "#e1e0d9", "#fcfcfb"
BAND_LOW, BAND_HIGH = "#eef3ea", "#f6ece8"

f = np.fft.rfftfreq(NFFT, d=1.0 / FPS)
df_hz = f[1] - f[0]
BRADY = (f >= 0.5) & (f <= 8.0)
JITTER = (f > 3.0) & (f <= 8.0)
trapz = getattr(np, "trapezoid", getattr(np, "trapz", None))


def angular_speed(pose):
    """(T, 72) axis-angle -> (T-1, 24) angle between consecutive frames per joint, in rad/s."""
    rot = R.from_rotvec(pose.reshape(-1, 3).astype(np.float64))
    T = len(pose)
    mats = rot.as_matrix().reshape(T, 24, 3, 3)
    rel = np.swapaxes(mats[:-1], -1, -2) @ mats[1:]
    return np.linalg.norm(R.from_matrix(rel.reshape(-1, 3, 3)).as_rotvec(), axis=-1).reshape(T - 1, 24) * FPS


def spectra(a):
    """Amplitude spectrum (deg/s) and power share density (%/Hz) of one mean-removed angular-speed signal."""
    x = a - a.mean()
    mag = np.abs(np.fft.rfft(x, n=NFFT))
    amp = 2.0 / len(x) * mag * np.degrees(1.0)
    power = mag ** 2 / NFFT
    share = power / (power.sum() + 1e-8) * 100.0 / df_hz
    return amp, share


def main():
    cfg = load_protocol_config(DEFAULT_CONFIG)
    table, seqs = load(cfg)
    mobile = table.disp_m.to_numpy() >= cfg["windowing"]["min_z_travel"]

    amp_by_class, share_by_class = {c: [] for c in range(4)}, {c: [] for c in range(4)}
    for s, keep in zip(seqs, mobile):
        if not keep:
            continue
        a = angular_speed(s["pose"])
        amps = [spectra(a[:, j])[0] for j in (L_ANKLE, R_ANKLE)]
        shares = [spectra(a[:, j])[1] for j in (L_WRIST, R_WRIST)]
        auc = [trapz(x[BRADY], f[BRADY]) for x in amps]
        jit = [x[JITTER].sum() * df_hz for x in shares]
        amp_by_class[s["sev"]].append(amps[int(np.argmin(auc))])
        share_by_class[s["sev"]].append(shares[int(np.argmax(jit))])

    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.3))
    panels = [(axes[0], amp_by_class, "amplitude (deg/s)", "(a) worse ankle: amplitude"),
              (axes[1], share_by_class, "share of power (%/Hz)", "(b) worse wrist: share of power")]
    show = f <= 8.0
    for ax, by_class, ylabel, title in panels:
        ax.axvspan(0.5, 3.0, color=BAND_LOW, lw=0, zorder=0)
        ax.axvspan(3.0, 8.0, color=BAND_HIGH, lw=0, zorder=0)
        for c in range(4):
            if by_class[c]:
                ax.plot(f[show], np.mean(by_class[c], axis=0)[show], color=CLASS_COLORS[c], lw=1.4,
                        label=f"class {c} (n={len(by_class[c])})", zorder=2)
        ax.set_xlim(0, 8)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.28)                     # headroom for the band labels
        ax.set_xlabel("frequency (Hz)", fontsize=8)
        ax.set_ylabel(ylabel, fontsize=8)
        ax.set_title(title, fontsize=8.5, color=INK, loc="left")
        ax.tick_params(labelsize=7, colors=INK2)
        ax.spines[["top", "right"]].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(MUTED)
        ytop = ax.get_ylim()[1]
        ax.text(1.75, ytop * 0.97, "walking\n0.5–3 Hz", fontsize=6.5, color=INK2, ha="center", va="top")
        ax.text(5.5, ytop * 0.97, "freezing / tremor\n3–8 Hz", fontsize=6.5, color=INK2, ha="center", va="top")
        ax.set_facecolor(SURFACE)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=7, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.08, 1, 1))

    # the two features per class (mean over sequences), for the caption
    for name, by_class, mask, integ in (("ankle amplitude area (deg/s*Hz)", amp_by_class, BRADY, "trapz"),
                                        ("wrist 3-8 Hz share (%)", share_by_class, JITTER, "sum")):
        vals = []
        for c in range(4):
            if by_class[c]:
                x = np.array(by_class[c])[:, mask]
                v = trapz(x, f[mask], axis=1) if integ == "trapz" else x.sum(axis=1) * df_hz
                vals.append(f"class {c}: {v.mean():.1f}")
        print(f"{name}: " + ", ".join(vals))

    out = results_dir("spectra")
    for ext in ("pdf", "png"):
        fig.savefig(out / f"spectra.{ext}", dpi=250, facecolor=SURFACE, bbox_inches="tight")
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
