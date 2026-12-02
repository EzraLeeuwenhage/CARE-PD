"""
Dataset overview for the methodology (Section 6.1): classes, walking strata, stationary sequences, patients and
sequence lengths, for the full dataset and per split. No model; reads the SMPL npz, the labels and the split.

The split is rebuilt with compute_patient_stratified_splits and the protocol settings, so it is the split of every
run. Eval is reported without the class-3 test sequences that are copied into it for monitoring (column eval_shared).
Stationary: planar root displacement below min_z_travel over the first max_sequence_len frames (the evaluated window).

Output: thesis/results/dataset_overview/{split_summary.csv, class_by_split.csv, strata_by_split.csv,
        class_by_stratum.csv, patients.csv, dataset_splits.png, strata_by_class.png}
Usage: python -m thesis.experiments.analysis.dataset_overview [--config PATH]
"""

import argparse
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from thesis.experiments.analysis.plot_style import CLASS_COLORS, INK, INK2, STRATA_COLORS, SURFACE
from thesis.experiments.common import DEFAULT_CONFIG, load_protocol_config, repo_path, results_dir
from thesis.src.data_splits import compute_patient_stratified_splits, extract_patient_id, normalize_clip_key
from thesis.src.dataloader import load_cached_raw_data, walking_strata_label_path
from thesis.src.walking_strata import REPORT_NAMES, STRATA

DARK_TEXT = {"#86b6ef", "#e87ba4"}  # fills that need dark ink for the count
SPLITS = ["Full", "Train", "Eval", "Test"]


def build_table(cfg):
    raw = load_cached_raw_data(repo_path(cfg["data"]["smpl_path"]))
    with open(repo_path(cfg["data"]["severity_labels_path"])) as f:
        sev = json.load(f)["key_to_severity"]
    with open(repo_path(walking_strata_label_path(cfg))) as f:
        strata = json.load(f)

    win, max_len, min_travel = (cfg["windowing"][k] for k in ("total_window_size", "max_sequence_len", "min_z_travel"))
    keys = [k for k in raw if not k.endswith("_trans")]
    n_short = sum(raw[k].shape[0] < win for k in keys)
    keys = [k for k in keys if raw[k].shape[0] >= win]

    t = cfg["training"]
    split_keys, _ = compute_patient_stratified_splits(
        keys, strata, sev, t["eval_split"], t["test_split"], t["split_seed"], tuple(t["eval_shared_test_severities"])
    )
    shared = set(split_keys["eval"]) & set(split_keys["test"])
    split_of = {k: s.capitalize() for s in ("train", "eval", "test") for k in split_keys[s] if k not in shared}
    for k in shared:
        split_of[k] = "Test"

    rows = []
    for k in keys:
        b, tr = normalize_clip_key(k), raw[f"{k}_trans"][:max_len]
        rows.append(
            {
                "key": k,
                "patient": extract_patient_id(k),
                "split": split_of[k],
                "class": sev.get(b, 0),
                "stratum": strata.get(b, "Steady_Mobile"),
                "frames": raw[k].shape[0],
                "disp_m": float(np.linalg.norm(tr[-1, [0, 2]] - tr[0, [0, 2]])),
                "eval_shared": k in shared,
            }
        )
    df = pd.DataFrame(rows)
    df["stationary"] = df.disp_m < min_travel
    return df, n_short


def by_split(df):
    """Yields (split name, rows); 'Full' is the whole dataset."""
    yield "Full", df
    for s in SPLITS[1:]:
        yield s, df[df.split == s]


def summarize(df):
    summary, cls, strat = [], [], []
    for s, d in by_split(df):
        summary.append(
            {
                "split": s,
                "patients": d.patient.nunique(),
                "sequences": len(d),
                "share_pct": 100 * len(d) / len(df),
                "stationary": int(d.stationary.sum()),
                "median_frames": d.frames.median(),
                "q1_frames": d.frames.quantile(0.25),
                "q3_frames": d.frames.quantile(0.75),
                "total_min": d.frames.sum() / 30 / 60,
                "eval_shared": int(df.eval_shared.sum()) if s == "Eval" else 0,
            }
        )
        for c in range(4):
            dc = d[d["class"] == c]
            cls.append(
                {
                    "split": s,
                    "class": c,
                    "sequences": len(dc),
                    "patients": dc.patient.nunique(),
                    "stationary": int(dc.stationary.sum()),
                }
            )
        for st in STRATA:
            strat.append({"split": s, "stratum": st, "sequences": int((d.stratum == st).sum())})
    cross = pd.crosstab(df.stratum, df["class"]).reindex(STRATA, fill_value=0)
    patients = (
        df.groupby(["patient", "split"])
        .agg(
            sequences=("key", "size"),
            classes=("class", lambda x: ",".join(map(str, sorted(set(x))))),
            stationary=("stationary", "sum"),
        )
        .reset_index()
    )
    return pd.DataFrame(summary), pd.DataFrame(cls), pd.DataFrame(strat), cross, patients


def stacked(ax, table, col, levels, colors, labels):
    """100% stacked horizontal bars, one per split, with the count in each segment that is wide enough."""
    for i, s in enumerate(SPLITS):
        counts = np.array([table[(table.split == s) & (table[col] == v)].sequences.sum() for v in levels])
        left, total = 0.0, counts.sum()
        for _, n, color in zip(levels, counts, colors):
            w = 100 * n / total
            ax.barh(i, w, left=left, color=color, height=0.62, edgecolor=SURFACE, linewidth=2)
            if w >= 6:
                ax.text(
                    left + w / 2,
                    i,
                    str(n),
                    ha="center",
                    va="center",
                    fontsize=8,
                    color=INK if color in DARK_TEXT else "white",
                )
            left += w
        ax.text(101, i, f"n = {total}", va="center", fontsize=8, color=INK2)
    ax.set_yticks(range(len(SPLITS)), SPLITS)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("share of sequences (%)")
    ax.legend(
        [plt.Rectangle((0, 0), 1, 1, color=c) for c in colors],
        labels,
        ncol=len(labels),
        fontsize=8,
        frameon=False,
        loc="upper left",
        bbox_to_anchor=(0, -0.3),
        columnspacing=1.4,
        handlelength=1.4,
    )
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)


def plot_splits(cls, strat, out_path):
    fig, axes = plt.subplots(2, 1, figsize=(8, 5.6), gridspec_kw={"hspace": 0.75})
    stacked(axes[0], cls, "class", range(4), CLASS_COLORS, [f"class {c}" for c in range(4)])
    stacked(axes[1], strat, "stratum", STRATA, STRATA_COLORS, [REPORT_NAMES[s] for s in STRATA])
    fig.savefig(out_path, dpi=200, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


def plot_cross(cross, out_path):
    fig, ax = plt.subplots(figsize=(6, 4.2))
    m = cross.values
    ax.imshow(np.log1p(m), cmap="Blues", aspect="auto", vmin=0, vmax=np.log1p(m.max()) * 1.15)
    for (r, c), n in np.ndenumerate(m):
        ax.text(
            c,
            r,
            str(n),
            ha="center",
            va="center",
            fontsize=9,
            color="white" if np.log1p(n) > 0.6 * np.log1p(m.max()) else INK,
        )
    ax.set_xticks(range(4), [f"class {c}" for c in range(4)])
    ax.set_yticks(range(len(STRATA)), [REPORT_NAMES[s] for s in STRATA])
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    fig.savefig(out_path, dpi=200, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    args = parser.parse_args()

    df, n_short = build_table(load_protocol_config(args.config))
    summary, cls, strat, cross, patients = summarize(df)
    out = results_dir("dataset_overview")
    summary.to_csv(out / "split_summary.csv", index=False)
    cls.to_csv(out / "class_by_split.csv", index=False)
    strat.to_csv(out / "strata_by_split.csv", index=False)
    cross.to_csv(out / "class_by_stratum.csv")
    patients.to_csv(out / "patients.csv", index=False)
    plot_splits(cls, strat, out / "dataset_splits.png")
    plot_cross(cross, out / "strata_by_class.png")

    print(f"Discarded (shorter than window): {n_short}")
    print(summary.round(1).to_string(index=False))
    print(cls.pivot(index="split", columns="class", values=["sequences", "patients", "stationary"]).reindex(SPLITS))
    print(strat.pivot(index="split", columns="stratum", values="sequences").reindex(SPLITS)[STRATA])
    print(cross)
    print(patients.to_string(index=False))
    print(df.groupby("class").frames.describe())
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
