"""Do the evaluation features track the UPDRS gait severity on real data?

Per feature (all valid sequences, ignoring the split):
  - Kruskal-Wallis H across severity classes, effect size epsilon^2 = H (n + 1) / (n^2 - 1)
    (Tomczak & Tomczak 2014), Holm-corrected p.
  - Spearman rho vs UPDRS class, Holm-corrected p.
  - Patient-level Spearman rho on the median per (patient, class): sequences of one patient are correlated,
    so this is the conservative check.
The gait features (6 H36M + 3 SMPL) are tested on mobile sequences; the 4 features that are defined for
stationary sequences are also tested on stationary sequences (planar displacement < min_z_travel), mirroring
the evaluation tracks.

Output: thesis/results/metric_validity/metric_validity.csv and boxplot figures.

Usage: python -m thesis.experiments.baselines.metric_validity [--config PATH]
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import kruskal, spearmanr

from thesis.experiments.common import (
    DEFAULT_CONFIG,
    extract_features,
    load_gt_sequences,
    load_protocol_config,
    results_dir,
)
from thesis.src.utils.selection_metrics import FEATURES, STATIONARY_FEATURES


def holm(pvals):
    """Holm-Bonferroni adjusted p-values (NaNs are left untouched)."""
    p = np.asarray(pvals, dtype=float)
    adj = np.full_like(p, np.nan)
    valid = np.flatnonzero(np.isfinite(p))
    order = valid[np.argsort(p[valid])]
    m = len(order)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(running, 1.0)
    return adj


def test_feature(x, y, pids):
    """Tests one feature against the UPDRS class.

    Computes Kruskal-Wallis with effect size, the Spearman correlation, and the Spearman correlation on the
    median per (patient, class).

    Args:
        x: Feature values.
        y: UPDRS class per value.
        pids: Patient ID per value.

    Returns:
        Dict with the counts, test statistics and p-values.
    """
    ok = np.isfinite(x)
    x, y, pids = x[ok], y[ok], pids[ok]
    counts = {int(c): int((y == c).sum()) for c in np.unique(y)}
    groups = [x[y == c] for c in np.unique(y) if (y == c).sum() >= 2]
    n = sum(len(g) for g in groups)

    row = {"n": len(x), "n_per_class": counts}
    if len(groups) >= 2:
        H, p_kw = kruskal(*groups)
        row.update(kw_H=H, kw_p=p_kw, epsilon_sq=H * (n + 1) / (n**2 - 1))
    rho, p_rho = spearmanr(y, x)
    row.update(spearman_rho=rho, spearman_p=p_rho)

    pat = pd.DataFrame({"x": x, "y": y, "pid": pids}).groupby(["pid", "y"])["x"].median().reset_index()
    if pat["y"].nunique() >= 2:
        rho_pat, p_pat = spearmanr(pat["y"], pat["x"])
        row.update(patient_rho=rho_pat, patient_p=p_pat, n_patient_points=len(pat))
    return row


def plot_boxes(df_long, features, title, path):
    """Draws one boxplot per feature, split by UPDRS class, and saves the figure."""
    cols = 4
    rows = int(np.ceil(len(features) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 3.6 * rows), squeeze=False)
    for ax, name in zip(axes.flat, features):
        sub = df_long[df_long["feature"] == name]
        sns.boxplot(data=sub, x="severity", y="value", color="cornflowerblue", showfliers=False, ax=ax)
        ax.set_title(name, fontsize=10, fontweight="bold")
        ax.set_xlabel("UPDRS gait class")
        ax.set_ylabel("")
    for ax in list(axes.flat)[len(features) :]:
        ax.axis("off")
    fig.suptitle(title, fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()
    print(f"Saved: {path}")


def main():
    """Tests every feature on the mobile sequences (and the stationary ones where defined) and writes the results."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    args = parser.parse_args()

    cfg = load_protocol_config(args.config)
    min_travel = cfg["windowing"].get("min_z_travel", 0.5)
    out_dir = results_dir("metric_validity")

    seqs = load_gt_sequences(cfg, "all")
    feats, disps, _ = extract_features(seqs, min_travel)
    sevs = np.array([s["sev"] for s in seqs])
    pids = np.array([s["patient"] for s in seqs])

    subsets = {
        "mobile": (disps >= min_travel, list(FEATURES)),
        "stationary": (disps < min_travel, list(STATIONARY_FEATURES)),
    }

    rows, long_rows = [], []
    for subset, (mask, names) in subsets.items():
        for name in names:
            j = FEATURES.index(name)
            rows.append({"subset": subset, "feature": name, **test_feature(feats[mask, j], sevs[mask], pids[mask])})
            long_rows += [
                {"subset": subset, "feature": name, "severity": int(s), "value": v}
                for s, v in zip(sevs[mask], feats[mask, j])
                if np.isfinite(v)
            ]

    df = pd.DataFrame(rows)
    df["kw_p_holm"] = holm(df["kw_p"])
    df["spearman_p_holm"] = holm(df["spearman_p"])
    df.to_csv(out_dir / "metric_validity.csv", index=False)
    print(
        df[
            ["subset", "feature", "n", "spearman_rho", "spearman_p_holm", "epsilon_sq", "kw_p_holm", "patient_rho"]
        ].to_string(index=False, float_format=lambda v: f"{v:.3g}")
    )

    df_long = pd.DataFrame(long_rows)
    plot_boxes(
        df_long[df_long["subset"] == "mobile"],
        list(FEATURES),
        "Evaluation features vs UPDRS gait class (mobile sequences)",
        out_dir / "validity_mobile.png",
    )
    plot_boxes(
        df_long[df_long["subset"] == "stationary"],
        list(STATIONARY_FEATURES),
        "Stationary features vs UPDRS gait class (stationary sequences)",
        out_dir / "validity_stationary.png",
    )


if __name__ == "__main__":
    main()
