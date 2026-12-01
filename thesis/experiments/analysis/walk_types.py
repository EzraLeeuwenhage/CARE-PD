"""
RQ1 motivation, step 3: walks with the same severity index can still differ in what the patient does (walk type =
walking stratum, Section 6.1 rule on the first 200 frames, gait termination dropped). Run label_hides_motion first.

  same_index_*                class-2 walks of different patients and walk types, all with a severity index close to
                              the class-2 median: stick figures (png, gif), speed over time, paths from above
  strata_by_class             walk types per class
  severity_index_by_walk_type severity index per walk type within each class; walks that do not leave the spot have no
                              index (no steps), listed as "not walking"
  index_vs_walk_type.csv      epsilon^2 of the severity index across walk types within each class (how much the walk
                              type shifts the index), next to epsilon^2 across classes for scale

Output: thesis/results/rq1_evaluation_motivation/3_walk_types/
Usage: python -m thesis.experiments.analysis.walk_types [--config PATH]
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from thesis.experiments.analysis.foundation_check import COLORS_RQ1, RQ1_DIR, STRATA_RQ1, epsilon_sq, load, \
    plot_strata, stratum_200
from thesis.experiments.analysis.paradigm_detail import PREFIX, smoothed_speed
from thesis.experiments.analysis.presentation_gifs import render, render_static
from thesis.experiments.common import DEFAULT_CONFIG, load_protocol_config, results_dir

MOBILE_TYPES = ["steady walking", "gait initiation", "variable gait", "shuffling"]
INK, INK2, MUTED, GRID, SURFACE = "#1f1e1c", "#52514e", "#898781", "#e1e0d9", "#fcfcfb"
FPS = 30


def style(ax, axis="both"):
    ax.grid(axis=axis, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def pick_same_index(seq, seqs_all, sev=2, band=0.15):
    """Per walk type, one walk of class `sev` with a severity index within `band` of the class median, one per patient.
    Among those, the clearest example of its type: steady walking with the most constant speed, gait initiation with
    the largest speed-up, variable gait with the largest change of direction."""
    d = seq[(seq.sev == sev) & ((seq.sev_index - seq[seq.sev == sev].sev_index.median()).abs() < band)]
    trans = {s["key"]: s["trans"] for s in seqs_all if s["key"] in set(d.key)}
    stats = pd.DataFrame([stratum_200(trans[k], return_stats=True)[1] for k in d.key], index=d.index)
    score = {"steady walking": -stats.cv_v, "gait initiation": stats.delta_v_init, "variable gait": stats.heading_dev_deg}
    rows, used = [], set()
    for st in MOBILE_TYPES:
        g = d[(d.stratum == st) & ~d.patient.isin(used)]
        if len(g) and st in score:
            r = g.loc[score[st][g.index].idxmax()]
            rows.append(r)
            used.add(r.patient)
    return rows


def aligned_path(trans):
    """Planar root path from the start, rotated so that the first 0.3 m of walking point up."""
    p = np.asarray(trans)[:, [0, 2]] - np.asarray(trans)[0, [0, 2]]
    k = next((i for i in range(len(p)) if np.linalg.norm(p[i]) > 0.3), len(p) - 1)
    a = np.arctan2(p[k, 0], p[k, 1])
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return p @ rot.T


def plot_speed(rows, seqs, out_path):
    """Smoothed root speed over the evaluated window, one line per walk; grey: observed frames."""
    fig, ax = plt.subplots(figsize=(6.3, 2.6))
    for r in rows:
        v = smoothed_speed(np.asarray(seqs[r.key]["trans"]))
        ax.plot(np.arange(len(v)) / FPS, v, color=COLORS_RQ1[r.stratum], lw=1.8,
                label=f"{r.stratum} (severity index {r.sev_index:.2f})")
    ax.axvspan(0, PREFIX / FPS, color=GRID, alpha=0.6, lw=0)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("walking speed (m/s)")
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    style(ax)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def plot_paths(rows, seqs, out_path):
    """Root paths seen from above, all starting at the same point and heading up; dots every second."""
    fig, ax = plt.subplots(figsize=(3.2, 3.6))
    for r in rows:
        p = aligned_path(seqs[r.key]["trans"])
        ax.plot(p[:, 0], p[:, 1], color=COLORS_RQ1[r.stratum], lw=1.8, label=r.stratum)
        ax.plot(p[::FPS, 0], p[::FPS, 1], "o", color=COLORS_RQ1[r.stratum], ms=3)
    ax.plot(0, 0, "o", color=INK, ms=4)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("sideways (m)")
    ax.set_ylabel("forward (m)")
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    style(ax)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def plot_index_by_type(seq, n_not_walking, out_path):
    """Severity index per walk type (rows) within each class (groups); bar = median (>= 5 walks)."""
    fig, ax = plt.subplots(figsize=(6.3, 5.0))
    rng = np.random.default_rng(0)
    y, ticks, labels = 0.0, [], []
    for c in range(4):
        ax.text(-2.55, y - 0.15, f"class {c}", fontsize=9, color=INK, fontweight="bold", va="center")
        y += 0.75
        for st in MOBILE_TYPES:
            d = seq[(seq.sev == c) & (seq.stratum == st)]
            if not len(d):
                continue
            ax.scatter(d.sev_index, y + rng.uniform(-0.3, 0.3, len(d)), s=5, color=COLORS_RQ1[st], alpha=0.55, lw=0)
            if len(d) >= 5:
                ax.plot([d.sev_index.median()] * 2, [y - 0.4, y + 0.4], color=INK2, lw=2)
            ticks.append(y)
            labels.append(f"{st} ({len(d)})")
            y += 1
        if n_not_walking.get(c, 0):
            ax.text(-2.45, y, "no steps, so no severity index", fontsize=7, color=MUTED, va="center")
            ticks.append(y)
            labels.append(f"not walking ({n_not_walking[c]})")
            y += 1
        y += 0.4
    ax.set_yticks(ticks, labels, fontsize=7.5)
    ax.set_ylim(y - 0.2, -0.7)
    ax.set_xlim(-2.6, 3.2)
    ax.set_xlabel("severity index (higher = more severe-looking)")
    style(ax, "x")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def class_prediction(seq, scopes):
    """What the walk type adds to predicting the class beyond the severity index. Per scope (walking windows of the
    given classes), a logistic regression predicts the class from the index, from the walk type, or from both; every
    patient is predicted by a model trained on the other patients (leave-one-patient-out). Classes are weighted
    equally. Returns balanced accuracy (mean share of each class guessed right) and log-loss per scope and model."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score, log_loss, recall_score
    from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
    types = pd.get_dummies(seq.stratum).astype(float)
    inputs = {"severity index": seq[["sev_index"]], "walk type": types,
              "severity index + walk type": pd.concat([seq[["sev_index"]], types], axis=1)}
    rows = []
    for scope, classes in scopes.items():
        m = seq.sev.isin(classes).values
        y, groups = seq.sev.values[m], seq.patient.values[m]
        for name, x in inputs.items():
            prob = cross_val_predict(LogisticRegression(max_iter=2000, class_weight="balanced"), x.values[m], y,
                                     groups=groups, cv=LeaveOneGroupOut(), method="predict_proba")
            pred = np.array(classes)[prob.argmax(axis=1)]
            rows.append({"scope": scope, "input": name, "balanced_accuracy": balanced_accuracy_score(y, pred),
                         "log_loss": log_loss(y, prob, labels=classes), "chance": 1 / len(classes),
                         **{f"recall class {c}": r for c, r in zip(classes, recall_score(y, pred, average=None))}})
    return pd.DataFrame(rows)


def plot_class_prediction(res, out_path):
    """Balanced accuracy per input, grouped by scope; dashed: chance."""
    inputs = list(dict.fromkeys(res.input))
    scopes = list(dict.fromkeys(res.scope))
    colors = ["#3987e5", "#eb6834", "#0d366b"]
    fig, ax = plt.subplots(figsize=(6.3, 2.8))
    w = 0.26
    for i, (inp, color) in enumerate(zip(inputs, colors)):
        vals = [res[(res.scope == s) & (res.input == inp)].balanced_accuracy.iloc[0] for s in scopes]
        bars = ax.bar(np.arange(len(scopes)) + (i - 1) * w, vals, width=w * 0.92, color=color, label=inp)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=7.5)
    for k, s in enumerate(scopes):
        ch = res[res.scope == s].chance.iloc[0]
        ax.plot([k - 1.6 * w, k + 1.6 * w], [ch, ch], color=MUTED, ls="--", lw=1, label="chance" if k == 0 else None)
    ax.set_xticks(range(len(scopes)), scopes)
    ax.set_ylabel("share of each class\nguessed right (balanced)")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=7.5, frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    style(ax, "y")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--band", type=float, default=0.15, help="max |index - class-2 median| of the examples")
    parser.add_argument("--index", default="sev", help="severity-index variant of label_hides_motion --features")
    args = parser.parse_args()
    cfg = load_protocol_config(args.config)
    suffix = "" if args.index == "sev" else f"_{args.index}"
    out = results_dir(f"{RQ1_DIR}/3_walk_types{suffix}")
    df, seqs_all = load(cfg)
    seq = pd.read_csv(results_dir(f"{RQ1_DIR}/2_label_hides_gait{suffix}") / "sequences.csv")

    # Same severity index, different walks
    rows = pick_same_index(seq, seqs_all, band=args.band)
    titles = [f"class {int(r.sev)}, severity index {r.sev_index:.2f}: {r.stratum}" for r in rows]
    seqs = {s["key"]: s for s in seqs_all if s["key"] in {r.key for r in rows}}
    render_static(rows, seqs, out / "same_index_stick_figures.png", titles=titles)
    render(rows, seqs, out / "same_index_stick_figures.gif", 200, titles=titles)
    plot_speed(rows, seqs, out / "same_index_speed.png")
    plot_paths(rows, seqs, out / "same_index_paths.png")
    print("Same index, different walks:")
    for r in rows:
        print(f"  {r.stratum:16s} patient {int(r.patient):03d}  index {r.sev_index:.2f}  step {r.mean_step_length:.2f} m"
              f"  {r.key}")

    # Walk types per class
    tab = pd.crosstab(df.sev, df.stratum).reindex(columns=STRATA_RQ1, fill_value=0)
    tab.to_csv(out / "strata_by_class.csv")
    plot_strata(tab, out / "strata_by_class.png")
    print("\nWalk types per class (shares):\n", tab.div(tab.sum(axis=1), axis=0).round(2))

    # Does the walk type shift the severity index?
    n_not_walking = df[df.disp_m < cfg['windowing']['min_z_travel']].groupby("sev").size().to_dict()
    plot_index_by_type(seq, n_not_walking, out / "severity_index_by_walk_type.png")
    eps = {f"class {c}": epsilon_sq(g.sev_index.values, g.stratum.values) for c, g in seq.groupby("sev")}
    eps["across classes 0-2 (for scale)"] = epsilon_sq(seq.sev_index[seq.sev < 3].values, seq.sev[seq.sev < 3].values)
    med = seq.groupby(["sev", "stratum"]).sev_index.median().unstack().reindex(columns=MOBILE_TYPES)
    pd.Series(eps, name="epsilon_sq").to_csv(out / "index_vs_walk_type.csv")
    med.to_csv(out / "index_median_by_walk_type.csv")
    print("\nepsilon^2 of the severity index across walk types:", {k: round(v, 3) for k, v in eps.items()})
    print("Median severity index per class and walk type:\n", med.round(2))
    print("Not walking (no index) per class:", n_not_walking)

    # What does the walk type add to predicting the class beyond the index? (walking windows; class 3 has one
    # walking recording, so it is left out)
    res = class_prediction(seq, {"walking, classes 0-2": [0, 1, 2], "walking, classes 0-1": [0, 1]})
    res.to_csv(out / "class_prediction.csv", index=False)
    plot_class_prediction(res, out / "class_prediction.png")
    print("\nPredicting the class (leave-one-patient-out):\n", res.round(3).to_string(index=False))
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
