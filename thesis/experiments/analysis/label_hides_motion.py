"""
RQ1 motivation, step 2: does the UPDRS gait class hide the gait it contains? (run foundation_check first)

Real data only (all valid sequences, first 200 frames, ignoring the split). Per mobile sequence:
  severity index  mean over the severity-sensitive features (foundation_check.SEV_FEATURES) of the z-score, signed
                  so that higher = gait that is typical of a higher class (sign of the Spearman rho with the class)
  looks like      the class whose median severity index is closest
Candidates: sequences whose gait looks like a class at least two classes away (e.g. class 0 walking like class 2).
Recordings and patients are counted, so that a single unusual recording or patient is not read as a trend.

Class 3 is shown in the figures, but its 7 mobile windows are one recording: it gets no class centre and is left
out of the statistics (pair shares, looks-like, candidates).
Output: thesis/results/rq1_evaluation_motivation/2_label_hides_gait/{sequences.csv, candidates.csv, looks_like.csv,
        feature_trend_overlap.csv, severity_index.png, feature_<name>.png, features_combined.png}
Usage: python -m thesis.experiments.analysis.label_hides_motion [--config PATH]
       view one candidate: python -m thesis.scripts.viz_smpl_skeleton --key <key>
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from thesis.experiments.analysis.dataset_overview import CLASS_COLORS
from thesis.experiments.analysis.foundation_check import RQ1_DIR, SEV_FEATURES, load
from thesis.experiments.common import DEFAULT_CONFIG, load_protocol_config, results_dir

INK2, MUTED, GRID, SURFACE = "#52514e", "#898781", "#e1e0d9", "#fcfcfb"


FEATURE_SETS = {
    "sev": SEV_FEATURES,  # severity-sensitive set (incl. two SMPL rotation features)
    "prior": ["mean_step_length", "mean_active_walking_speed"],  # prior-work features with strong rho only
    "prior3": ["mean_step_length", "mean_active_walking_speed", "max_ankle_clearance"],  # + foot lifting
}


def severity_index(mob, feats=SEV_FEATURES):
    z = []
    for f in feats:
        x = mob[f]
        rho = spearmanr(mob.sev, x, nan_policy="omit")[0]
        z.append(np.sign(rho) * (x - x.median()) / x.std())
    return pd.concat(z, axis=1).mean(axis=1, skipna=True)


FEATURE_LABELS = {"mean_step_length": "step length (m)", "mean_global_walking_speed": "global walking speed (m/s)",
                  "ankle_bradykinesia": "ankle bradykinesia (amplitude AUC)",
                  "spine_rigidity": "spine rigidity (trunk rotation, deg)",
                  "mean_active_walking_speed": "walking speed (m/s)",
                  "max_ankle_clearance": "foot lifting (max. ankle clearance, m)"}
CROSSING_LABEL = "closer to the median of a class two steps away than to its own"


def style(ax):
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def draw_feature(ax, mob, feat):
    """One severity-sensitive feature per class: every sequence as a dot, box = middle half, whiskers = 5-95%."""
    rng = np.random.default_rng(0)
    classes = sorted(mob.sev.unique())
    for c in classes:
        x = mob.loc[mob.sev == c, feat].dropna()
        ax.scatter(x, c + rng.uniform(-0.28, 0.28, len(x)), s=5, color=CLASS_COLORS[c], alpha=0.45, lw=0)
        ax.boxplot(x, positions=[c], vert=False, widths=0.6, showfliers=False, whis=(5, 95),
                   boxprops=dict(color=INK2, lw=1.2), whiskerprops=dict(color=INK2, lw=1),
                   capprops=dict(color=INK2, lw=1), medianprops=dict(color=INK2, lw=2.2))
    ax.set_yticks(classes, [f"class {c}" for c in classes])
    ax.set_xlabel(FEATURE_LABELS[feat])
    style(ax)


def plot_feature(mob, feat, out_path):
    fig, ax = plt.subplots(figsize=(6.3, 2.4))
    draw_feature(ax, mob, feat)
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def plot_features_combined(mob, out_path, feats=SEV_FEATURES):
    """The index features in one figure (2 columns), panels (a), (b), ..."""
    rows = int(np.ceil(len(feats) / 2))
    fig, axes = plt.subplots(rows, 2, figsize=(6.3, 2.2 * rows), sharey=True, squeeze=False)
    for ax in axes.flat[len(feats):]:
        ax.set_visible(False)
    for ax, feat, letter in zip(axes.flat, feats, "abcdef"):
        draw_feature(ax, mob, feat)
        ax.tick_params(labelsize=8)
        ax.xaxis.label.set_size(8.5)
        ax.text(-0.02, 1.03, f"({letter})", transform=ax.transAxes, fontsize=9, fontweight="bold", ha="right")
    axes[0, 0].invert_yaxis()  # shared y-axis: invert once
    fig.tight_layout(h_pad=1.2, w_pad=1.0)
    fig.savefig(out_path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def plot_severity_index(mob, cand, out_path):
    """Severity index per class; circled: sequences whose index is closer to the median of a class two steps away."""
    fig, ax = plt.subplots(figsize=(6.3, 2.6))
    rng = np.random.default_rng(0)
    classes = sorted(mob.sev.unique())
    jitter = pd.Series(rng.uniform(-0.28, 0.28, len(mob)), index=mob.index)
    for c in classes:
        d = mob[mob.sev == c]
        ax.scatter(d.sev_index, c + jitter[d.index], s=6, color=CLASS_COLORS[c], alpha=0.5, lw=0)
        ax.plot([d.sev_index.median()] * 2, [c - 0.38, c + 0.38], color=INK2, lw=2.2,
                label="class median" if c == classes[0] else None)
    ax.scatter(cand.sev_index, cand.sev + jitter[cand.index], s=30, facecolor="none", edgecolor="#eb6834", lw=1.2,
               label=CROSSING_LABEL)
    ax.set_yticks(classes, [f"class {c}" for c in classes])
    ax.invert_yaxis()
    ax.set_xlabel("severity index (0 = typical gait of the dataset; higher = more severe-looking)")
    ax.legend(fontsize=7.5, frameon=False, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2)  # top right, outside
    style(ax)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def superiority(mob, feat, a, b):
    """Share of (class a, class b) pairs in which the class-b sequence looks less severe than the class-a one."""
    rho = spearmanr(mob.sev, mob[feat], nan_policy="omit")[0]
    xa, xb = (np.sign(rho) * mob.loc[mob.sev == c, feat].dropna().values for c in (a, b))
    return float((xb[:, None] < xa[None, :]).mean())


def smpl_joints(pose, trans):
    """(T, 24, 3) world joints of one SMPL sequence (neutral shape)."""
    import torch
    from smplx.body_models import SMPL
    from thesis.src.utils.selection_metrics import SMPL_MODEL_PATH
    p = torch.as_tensor(pose, dtype=torch.float32).reshape(len(pose), 72)
    with torch.no_grad():
        out = SMPL(model_path=SMPL_MODEL_PATH, num_betas=10).eval()(
            betas=torch.zeros(len(p), 10), body_pose=p[:, 3:], global_orient=p[:, :3])
    return out.joints[:, :24].numpy() + np.asarray(trans)[:, None, :]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--features", default="sev", choices=list(FEATURE_SETS),
                        help="feature set of the severity index; non-default sets write to 2_label_hides_gait_<set>")
    args = parser.parse_args()
    cfg = load_protocol_config(args.config)
    SEV = FEATURE_SETS[args.features]
    out = results_dir(f"{RQ1_DIR}/2_label_hides_gait" + ("" if args.features == "sev" else f"_{args.features}"))

    df, _ = load(cfg)
    mob = df[df.disp_m >= cfg['windowing']['min_z_travel']].copy()
    mob["sev_index"] = severity_index(mob, SEV)
    # Class 3 is shown, but its 7 mobile windows are one recording: no class centre, not in the statistics
    centers = mob[mob.sev < 3].groupby("sev").sev_index.median()
    mob["looks_like"] = [int((centers - v).abs().idxmin()) if c < 3 else np.nan for v, c in zip(mob.sev_index, mob.sev)]
    mob["class_gap"] = mob.looks_like - mob.sev

    looks = pd.crosstab(mob.sev[mob.sev < 3], mob.looks_like[mob.sev < 3].astype(int), margins=True)
    cand = mob[mob.class_gap.abs() >= 2].sort_values("class_gap")
    per_patient = cand.groupby(["sev", "looks_like"]).agg(n=("key", "size"), recordings=("recording", "nunique"),
                                                          patients=("patient", "nunique"),
                                                          ids=("patient", lambda p: ",".join(sorted(set(p)))))
    cols = ["key", "recording", "patient", "sev", "looks_like", "sev_index", "stratum"] + SEV + ["disp_m"]
    mob[cols + ["class_gap"]].to_csv(out / "sequences.csv", index=False)
    cand[cols].to_csv(out / "candidates.csv", index=False)
    looks.to_csv(out / "looks_like.csv")
    plot_severity_index(mob, cand, out / "severity_index.png")
    for f in SEV:
        plot_feature(mob, f, out / f"feature_{f.replace('mean_', '')}.png")
    plot_features_combined(mob, out / "features_combined.png", SEV)

    trend = pd.DataFrame({f: {**{f"median class {c}": mob.loc[mob.sev == c, f].median() for c in range(3)},
                              **{f"class {b} milder than class {a}": superiority(mob, f, a, b)
                                 for a, b in ((0, 1), (1, 2), (0, 2))}} for f in SEV}).T
    trend.to_csv(out / "feature_trend_overlap.csv")
    print("Per feature: medians, and the share of random pairs where the more severe class looks milder:\n",
          trend.round(2))
    print("Severity index, same pair shares:",
          {f"{b} vs {a}": round(float((mob.loc[mob.sev == b, 'sev_index'].values[:, None]
                                       < mob.loc[mob.sev == a, 'sev_index'].values[None, :]).mean()), 2)
           for a, b in ((0, 1), (1, 2), (0, 2))})
    print("Closest to own class (classes 0-2):", round(float((mob.looks_like == mob.sev)[mob.sev < 3].mean()), 3))
    print("Class centers (median severity index):", centers.round(2).to_dict())
    print("\nGT class (rows) vs looks-like class (cols), mobile sequences:\n", looks)
    print("\nCandidates (looks like a class >= 2 away):\n", per_patient)
    print("\nStrata of the candidates:\n", pd.crosstab(cand.sev, cand.stratum))
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        for (s, l), g in cand.groupby(["sev", "looks_like"]):
            print(f"\nClass {s} looking like class {l}, most extreme first:")
            g = g.reindex(g.sev_index.sub(centers[s]).abs().sort_values(ascending=False).index)
            print(g[cols].head(8).round(3).to_string(index=False))
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
