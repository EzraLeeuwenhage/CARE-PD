"""
Methodology 6.6.2: the 9 gait features in the ground-truth data, per UPDRS gait class, in one compact figure.

(a) the six H3.6M features, (b) the three SMPL features. One dot per mobile sequence (first 200 frames, root travel
>= 0.65 m), box = middle half, whiskers = 5th to 95th percentile, class 3 shown for completeness (one recording). Reuses
the per-sequence feature table of foundation_check.load and the box-and-dot panel of label_hides_motion.draw_feature.

Output: thesis/results/eval_buildup/feature_distributions.png
Usage:  python -m thesis.experiments.analysis.feature_distributions
"""

import matplotlib.pyplot as plt

from thesis.experiments.analysis import label_hides_motion as lhm
from thesis.experiments.analysis.foundation_check import load
from thesis.experiments.common import DEFAULT_CONFIG, load_protocol_config, results_dir
from thesis.src.utils.selection_metrics import H36M_FEATURES, SMPL_FEATURES

LABELS = {"mean_step_length": "step length (m)", "mean_global_walking_speed": "global walking speed (m/s)",
          "mean_active_walking_speed": "active walking speed (m/s)", "mean_emos": "eMoS (m)",
          "mean_cadence": "cadence (steps/min)", "max_ankle_clearance": "max. ankle clearance (m)",
          "ankle_bradykinesia": "ankle bradykinesia (AUC)", "spine_rigidity": "spine rigidity (AUC)",
          "wrist_smoothness_auc": "wrist jitter (%)"}
SURFACE = "#fcfcfb"


def main():
    cfg = load_protocol_config(DEFAULT_CONFIG)
    df, _ = load(cfg)
    mob = df[df.disp_m >= cfg["windowing"]["min_z_travel"]]
    lhm.FEATURE_LABELS.update(LABELS)

    fig, axes = plt.subplots(3, 3, figsize=(6.3, 4.2), sharey=True)
    order = list(H36M_FEATURES) + list(SMPL_FEATURES)
    for ax, feat in zip(axes.flat, order):
        lhm.draw_feature(ax, mob, feat)
        ax.tick_params(labelsize=7)
        ax.xaxis.label.set_size(7.5)
    for letter, ax in (("(a)", axes[0, 0]), ("(b)", axes[2, 0])):
        ax.text(-0.02, 1.05, letter, transform=ax.transAxes, fontsize=9, fontweight="bold", ha="right")
    axes[0, 0].invert_yaxis()                                      # shared y-axis: invert once
    fig.tight_layout(h_pad=0.8, w_pad=0.6)
    out = results_dir("eval_buildup") / "feature_distributions.png"
    fig.savefig(out, dpi=250, facecolor=SURFACE)
    plt.close(fig)
    print(f"n mobile sequences per class: {mob.groupby('sev').size().to_dict()}")
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
