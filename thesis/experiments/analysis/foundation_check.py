"""
RQ1 motivation, step 1: foundation checks (real data only, all valid sequences, first 200 frames).

  A  severity-sensitive feature set (SEV_FEATURES)
     - validity between patients: sequence- and patient-level Spearman with the class
     - validity within patients: Spearman with the class inside patients that have recordings in >= 2 classes
       (the label is per recording; this removes everything that differs between patients)
     - redundancy: Spearman between features, overall and within class
     - walking-mode dependence: epsilon^2 of each feature across strata within each class
  B  walking strata (Section 6.1 rule on the first 200 frames, gait termination dropped: see stratum_200)
     - recordings longer than 200 frames: stratum of the full recording vs of the first 200 frames
     - what makes variable gait variable (first rule that holds)
     (strata over classes: walk_types.py, step 3)

Also builds the feature cache that the later steps read (SMPL forward pass on all sequences, CPU, about a minute).
Output: thesis/results/rq1_evaluation_motivation/1_foundation/{features_all.npz, validity.csv, redundancy.csv,
        mode_dependence.csv, strata_full_vs_window.{csv,png}, variable_gait_reasons.csv,
        variance_shares.csv, units_per_class.csv, unit_of_analysis.png}
Usage: python -m thesis.experiments.analysis.foundation_check [--config PATH]
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import kruskal, rankdata, spearmanr

from thesis.experiments.analysis.dataset_overview import DISPLAY, STRATA, STRATA_COLORS
from thesis.experiments.analysis.paradigm_detail import window_stratum
from thesis.experiments.common import DEFAULT_CONFIG, extract_features, load_gt_sequences, load_protocol_config, \
    repo_path, results_dir
from thesis.src.utils.selection_metrics import FEATURES

RQ1_DIR = "rq1_evaluation_motivation"
SEV_FEATURES = ["mean_step_length", "mean_global_walking_speed", "ankle_bradykinesia", "spine_rigidity"]
OTHER = [f for f in FEATURES if f not in SEV_FEATURES and f != "mean_active_walking_speed"]
STRATA_RQ1 = [DISPLAY[s] for s in STRATA if s != "Gait_Termination"]
COLORS_RQ1 = dict(zip(STRATA_RQ1, [c for s, c in zip(STRATA, STRATA_COLORS) if s != "Gait_Termination"]))
INK, GRID, SURFACE = "#1f1e1c", "#e1e0d9", "#fcfcfb"


VARIABLE_REASONS = ["in place", "freeze", "irregular speed", "detour", "turn"]  # rule order of variable gait


def stratum_200(trans, return_stats=False):
    """Report name of the stratum of one window. Gait termination is dropped as a stratum: those windows fall through
    to the later rules (shuffling, variable gait or steady walking)."""
    label, stats = window_stratum(trans, skip_termination=True, return_stats=True)
    return (DISPLAY[label], stats) if return_stats else DISPLAY[label]


def variable_reason(st):
    """First condition of the variable-gait rules that holds (Section 6.1, rules 2 and 6)."""
    if st["net_disp"] < 0.50:
        return "in place"
    for name, hit in (("freeze", st["mid_freeze_run"] >= 15), ("irregular speed", st["cv_v"] >= 0.25),
                      ("detour", st["tortuosity"] >= 1.12), ("turn", st["heading_dev_deg"] >= 25.0)):
        if hit:
            return name
    return "none"


def load(cfg):
    """One row per valid sequence: features, displacement, patient, recording, class and 200-frame stratum."""
    seqs = load_gt_sequences(cfg, "all")
    keys = np.array([s["key"] for s in seqs])
    cache = results_dir(f"{RQ1_DIR}/1_foundation") / "features_all.npz"
    if cache.exists() and np.array_equal(np.load(cache)["keys"], keys):
        f = np.load(cache)
        feats, disps = f["feats"], f["disps"]
    else:
        feats, disps, _ = extract_features(seqs, cfg['windowing']['min_z_travel'])
        np.savez(cache, keys=keys, feats=feats, disps=disps)
    df = pd.DataFrame(feats, columns=list(FEATURES))
    df.insert(0, "key", keys)
    df["recording"] = [k.split("_wid")[0] for k in keys]
    df["patient"] = [s["patient"] for s in seqs]
    df["sev"] = [s["sev"] for s in seqs]
    strata = [stratum_200(s["trans"], return_stats=True) for s in seqs]
    df["stratum"] = [lab for lab, _ in strata]
    df["variable_reason"] = [variable_reason(st) if lab == "variable gait" else "" for lab, st in strata]
    df["disp_m"] = disps
    return df, seqs


def within_patient_rho(d, feat):
    """Spearman of feature and class on ranks centred per patient (patients with >= 2 classes), and the share of
    those patients whose own Spearman has the same sign."""
    multi = d.groupby("patient").sev.transform("nunique") >= 2
    d = d[multi & d[feat].notna()]
    r = lambda col: d.groupby("patient")[col].transform(lambda x: rankdata(x) - rankdata(x).mean())
    per_patient = d.groupby("patient")[["sev", feat]].apply(lambda g: spearmanr(g.sev, g[feat])[0])
    return np.corrcoef(r("sev"), r(feat))[0, 1], (np.sign(per_patient) == np.sign(np.nanmedian(per_patient))).mean()


def epsilon_sq(x, groups):
    g = [x[groups == s] for s in np.unique(groups) if (groups == s).sum() >= 5]
    if len(g) < 2:
        return np.nan
    n = sum(len(v) for v in g)
    return kruskal(*g)[0] * (n + 1) / (n ** 2 - 1)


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
                ax.text(left[i] + v / 2, i, str(n), ha="center", va="center", fontsize=8,
                        color=INK if color in ("#eda100", "#e87ba4") else "white")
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


def full_vs_window(cfg, seqs, out):
    """Recordings longer than 200 frames: stratum of the full recording vs of the first 200 frames."""
    from thesis.src.dataloader import load_cached_raw_data
    raw = load_cached_raw_data(repo_path(cfg['data']['smpl_path']))
    max_len = cfg['windowing']['max_sequence_len']
    d = pd.DataFrame([{"full": stratum_200(raw[s["key"] + "_trans"]), "window": stratum_200(s["trans"]),
                       "frames": len(raw[s["key"] + "_trans"])}
                      for s in seqs if len(raw[s["key"] + "_trans"]) > max_len])
    tab = pd.crosstab(d.full, d.window).reindex(index=STRATA_RQ1, columns=STRATA_RQ1, fill_value=0)
    tab.to_csv(out / "strata_full_vs_window.csv")

    fig, ax = plt.subplots(figsize=(6, 4.8))
    ax.imshow(np.where(tab.values > 0, np.log1p(tab.values), np.nan), cmap="Blues", vmin=0)
    for i in range(len(tab)):
        for j in range(len(tab)):
            v = tab.values[i, j]
            if v:
                ax.text(j, i, v, ha="center", va="center", fontsize=9,
                        color="white" if np.log1p(v) > 0.6 * np.log1p(tab.values.max()) else INK)
    ax.set_xticks(range(len(tab)), STRATA_RQ1, rotation=30, ha="right")
    ax.set_yticks(range(len(tab)), STRATA_RQ1)
    ax.set_xlabel(f"stratum of the first {max_len} frames")
    ax.set_ylabel("stratum of the full recording")
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "strata_full_vs_window.png", dpi=200, facecolor=SURFACE)
    plt.close(fig)
    print(f"\nB1 recordings longer than {max_len} frames: {len(d)} (median {int(d.frames.median())} frames); "
          f"same stratum full vs first {max_len}: {(d.full == d.window).sum()} ({(d.full == d.window).mean():.0%})\n",
          tab)


def variance_shares(d, feats):
    """Share of the variance of each feature between patients, between recordings of one patient, and between
    sequences (windows) of one recording."""
    rows = {}
    for f in feats:
        x = d[["patient", "recording", f]].dropna()
        g = x[f].mean()
        pat = x.groupby("patient")[f].transform("mean")
        rec = x.groupby("recording")[f].transform("mean")
        tot = ((x[f] - g) ** 2).sum()
        rows[f] = {"between patients": ((pat - g) ** 2).sum() / tot,
                   "between recordings of a patient": ((rec - pat) ** 2).sum() / tot,
                   "between windows of a recording": ((x[f] - rec) ** 2).sum() / tot}
    return pd.DataFrame(rows).T


def plot_units(shares, counts, out_path):
    """(a) where the feature variance lies; (b) sequences, recordings and patients per class (mobile)."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), gridspec_kw={"width_ratios": [1.4, 1]})
    ax = axes[0]
    left = np.zeros(len(shares))
    for col, color in zip(shares.columns, ["#0d366b", "#3987e5", "#86b6ef"]):
        ax.barh(range(len(shares)), shares[col], left=left, color=color, edgecolor=SURFACE, lw=2, label=col)
        for i, v in enumerate(shares[col]):
            if v > 0.07:
                ax.text(left[i] + v / 2, i, f"{v:.0%}", ha="center", va="center", fontsize=8,
                        color="white" if color != "#86b6ef" else INK)
        left += shares[col].values
    ax.set_yticks(range(len(shares)), [f.replace("mean_", "").replace("_", " ") for f in shares.index])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("share of the variance (mobile sequences)")
    ax.legend(ncol=3, fontsize=8, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    ax = axes[1]
    x = np.arange(len(counts))
    for k, (col, color) in enumerate(zip(counts.columns, ["#86b6ef", "#3987e5", "#0d366b"])):
        ax.bar(x + (k - 1) * 0.27, counts[col], width=0.25, color=color, label=col)
        for xi, v in zip(x, counts[col]):
            ax.text(xi + (k - 1) * 0.27, v * 1.08, str(v), ha="center", fontsize=7)
    ax.set_yscale("log")
    ax.set_xticks(x, [f"class {c}" for c in counts.index])
    ax.set_ylabel("count (log scale)")
    ax.legend(fontsize=8, frameon=False)
    for a_, letter in zip(axes, "ab"):
        a_.text(-0.02 if letter == "b" else -0.3, 1.05, f"({letter})", transform=a_.transAxes, fontsize=10,
                fontweight="bold")
        a_.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    args = parser.parse_args()
    cfg = load_protocol_config(args.config)
    out = results_dir(f"{RQ1_DIR}/1_foundation")
    df, seqs = load(cfg)
    mob = df[df.disp_m >= cfg['windowing']['min_z_travel']]
    mob02 = mob[mob.sev < 3]
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 20)

    # A1 validity: between and within patients
    rows = []
    for f in SEV_FEATURES + OTHER:
        ok = mob[f].notna()
        pat = mob.groupby(["patient", "sev"])[f].median().reset_index()
        wrho, agree = within_patient_rho(mob, f)
        rows.append({"feature": f, "severity_set": f in SEV_FEATURES, "rho_sequence": spearmanr(mob.sev[ok], mob[f][ok])[0],
                     "rho_patient": spearmanr(pat.sev, pat[f])[0], "rho_within_patient": wrho,
                     "patients_same_sign": agree})
    val = pd.DataFrame(rows).set_index("feature")
    val.to_csv(out / "validity.csv")
    print("A1 validity (mobile sequences):\n", val.round(3))

    # A2 redundancy
    red = mob02[SEV_FEATURES + ["mean_cadence", "max_ankle_clearance"]].corr(method="spearman")
    red.to_csv(out / "redundancy.csv")
    print("\nA2 Spearman between features (mobile, classes 0-2):\n", red.round(2))
    print("\n   within class:\n", mob02.groupby("sev")[SEV_FEATURES].corr(method="spearman").round(2))
    ev = np.linalg.eigvalsh(mob02[SEV_FEATURES].corr(method="spearman").values)[::-1]
    print("   eigenvalues:", ev.round(2), "-> share of the first:", round(ev[0] / ev.sum(), 2))

    # A3 walking-mode dependence within class
    mode = pd.DataFrame({c: {f: epsilon_sq(g[f].dropna().values, g.loc[g[f].notna(), "stratum"].values)
                             for f in SEV_FEATURES + OTHER} for c, g in mob02.groupby("sev")})
    mode["between_class"] = [epsilon_sq(mob02[f].dropna().values, mob02.loc[mob02[f].notna(), "sev"].values)
                             for f in mode.index]
    mode.to_csv(out / "mode_dependence.csv")
    print("\nA3 epsilon^2 across strata within class (last column: across classes 0-2, for scale):\n", mode.round(3))

    # B strata
    full_vs_window(cfg, seqs, out)
    # B3 what makes variable gait variable (first rule that holds)
    var = df[df.stratum == "variable gait"]
    reasons = var.groupby(["variable_reason", "sev"]).agg(sequences=("key", "size"), recordings=("recording", "nunique"),
                                                          patients=("patient", "nunique")).unstack(fill_value=0)
    reasons.to_csv(out / "variable_gait_reasons.csv")
    print("\nB3 variable gait by first rule that holds (sequences / recordings / patients per class):\n", reasons)

    # C unit of analysis
    shares = variance_shares(mob, SEV_FEATURES + ["max_ankle_clearance"])
    counts = mob.groupby("sev").agg(sequences=("key", "size"), recordings=("recording", "nunique"),
                                    patients=("patient", "nunique"))
    shares.to_csv(out / "variance_shares.csv")
    counts.to_csv(out / "units_per_class.csv")
    print("\nC1 variance shares:\n", shares.round(2), "\nC2 mobile units per class:\n", counts)
    print("   windows per recording (median):", int(df.groupby("recording").size().median()))
    plot_units(shares, counts, out / "unit_of_analysis.png")
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
