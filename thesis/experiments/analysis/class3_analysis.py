"""
Class-3 (UPDRS gait 3) audit: how are the class-3 sequences divided over mobile / stationary, patients,
recordings and splits, and do the 'mobile' ones really walk?

Mobile = planar root displacement >= min_z_travel (same rule as the evaluation tracks, first max_sequence_len frames).
Output: printed report + thesis/results/class3_analysis/{class3_sequences.csv, class3_overview.png}

Usage: python -m thesis.experiments.analysis.class3_analysis [--config PATH]
"""

import argparse
import re
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from thesis.experiments.common import DEFAULT_CONFIG, extract_features, load_gt_sequences, load_protocol_config, results_dir
from thesis.src.utils.selection_metrics import FEATURES

FPS = 30
V_MOVING = 0.131  # m/s, the stationary/shuffling speed boundary used for the walking strata labels


def planar_speed(trans, smooth=15):
    d = np.linalg.norm(np.diff(trans[:, [0, 2]], axis=0), axis=1) * FPS
    return np.convolve(d, np.ones(smooth) / smooth, mode="same")


def parse_key(key):
    m = re.match(r"(\d+)__(.+?)_wid(\d+)_(\d+)", key)
    return (m.group(2), f"wid{m.group(3)}_{m.group(4)}") if m else (key, "")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    args = parser.parse_args()

    cfg = load_protocol_config(args.config)
    thr = cfg['windowing']['min_z_travel']
    out_dir = results_dir("class3_analysis")

    seqs = load_gt_sequences(cfg, "all")
    disp_all = np.array([np.linalg.norm(s["trans"][-1, [0, 2]] - s["trans"][0, [0, 2]]) for s in seqs])
    sev_all = np.array([s["sev"] for s in seqs])

    membership = defaultdict(set)
    for mode in ("train", "eval", "test"):
        for s in load_gt_sequences(cfg, mode):
            membership[s["key"]].add(mode)

    idx3 = np.flatnonzero(sev_all == 3)
    c3 = [seqs[i] for i in idx3]
    feats, disps, _ = extract_features(c3, thr)
    fi = {f: FEATURES.index(f) for f in ("mean_global_walking_speed", "mean_cadence", "mean_step_length", "ankle_bradykinesia")}

    rows = []
    for s, f, d in zip(c3, feats, disps):
        recording, window = parse_key(s["key"])
        speed = planar_speed(s["trans"])
        rows.append({
            "key": s["key"], "patient": s["patient"], "recording": recording, "window": window,
            "stratum": s["stratum"], "frames": len(s["pose"]), "disp_m": round(d, 2),
            "mobile": d >= thr, "split": "+".join(sorted(membership[s["key"]], key=("train", "eval", "test").index)),
            "peak_speed": round(float(speed.max()), 2), "frac_frames_moving": round(float((speed > V_MOVING).mean()), 2),
            "global_speed": round(f[fi["mean_global_walking_speed"]], 2), "cadence": round(f[fi["mean_cadence"]], 0),
            "step_length": round(f[fi["mean_step_length"]], 2), "ankle_brady": round(f[fi["ankle_bradykinesia"]], 1),
        })
    df = pd.DataFrame(rows).sort_values(["patient", "recording", "window"]).reset_index(drop=True)
    df.to_csv(out_dir / "class3_sequences.csv", index=False)

    print(f"\n=== Class 3 overview (mobile = planar displacement >= {thr} m) ===")
    print(f"{len(df)} sequences | {df.patient.nunique()} patients | {df.recording.nunique()} recordings | "
          f"{int(df.mobile.sum())} mobile, {int((~df.mobile).sum())} stationary")

    print("\n--- by patient ---")
    print(df.groupby("patient").agg(sequences=("key", "size"), recordings=("recording", "nunique"),
                                    mobile=("mobile", "sum"), stationary=("mobile", lambda m: int((~m).sum()))).to_string())

    print("\n--- by recording (a recording is cut into windows that share one label) ---")
    print(df.groupby(["patient", "recording"]).agg(windows=("key", "size"), mobile=("mobile", "sum"),
                                                   max_disp_m=("disp_m", "max")).to_string())

    print("\n--- by split (eval+test = shared class-3 sequences) ---")
    print(df.groupby("split").agg(sequences=("key", "size"), mobile=("mobile", "sum"),
                                  stationary=("mobile", lambda m: int((~m).sum()))).to_string())

    print("\n--- by walking stratum ---")
    print(pd.crosstab(df.stratum, df.mobile.map({True: "mobile", False: "stationary"})).to_string())

    print("\n--- context: share of sequences that are stationary, per class (all sequences) ---")
    for c in range(4):
        m = sev_all == c
        print(f"  class {c}: {int((disp_all[m] < thr).sum()):4d} / {int(m.sum()):4d} stationary ({(disp_all[m] < thr).mean():.1%})")

    print("\n--- the mobile class-3 sequences: do they really walk? ---")
    cols = ["key", "stratum", "frames", "disp_m", "peak_speed", "frac_frames_moving", "global_speed", "step_length", "cadence"]
    print(df[df.mobile][cols].to_string(index=False))
    near = df[(df.disp_m - thr).abs() < 0.3]
    print(f"\nWithin 0.3 m of the threshold: {len(near)} class-3 sequence(s): {near.disp_m.tolist()}")

    # Figure: displacement per window | speed profiles | split composition
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8), gridspec_kw={"width_ratios": [1.3, 1.3, 0.8]})
    colors = {p: c for p, c in zip(sorted(df.patient.unique()), ["cornflowerblue", "salmon", "seagreen", "goldenrod"])}
    order = df.sort_values("disp_m").reset_index(drop=True)
    axes[0].bar(range(len(order)), order.disp_m, color=[colors[p] for p in order.patient])
    axes[0].axhline(thr, color="red", linestyle="--", label=f"mobile threshold ({thr} m)")
    axes[0].set_yscale("symlog", linthresh=0.1)
    axes[0].set_xlabel("class-3 sequences (sorted)"); axes[0].set_ylabel("planar displacement (m)")
    axes[0].set_title("Displacement per class-3 sequence", fontweight="bold")
    axes[0].legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in colors.values()] + axes[0].get_lines(),
                   labels=[f"patient {p}" for p in colors] + [f"threshold {thr} m"], fontsize=8)

    for s in c3:
        mobile = np.linalg.norm(s["trans"][-1, [0, 2]] - s["trans"][0, [0, 2]]) >= thr
        axes[1].plot(np.arange(len(s["trans"]) - 1) / FPS, planar_speed(s["trans"]),
                     color="firebrick" if mobile else "lightgrey", linewidth=1.8 if mobile else 1, alpha=0.9)
    axes[1].axhline(V_MOVING, color="black", linestyle=":", linewidth=1)
    axes[1].set_xlabel("time (s)"); axes[1].set_ylabel("planar root speed (m/s, 0.5 s smoothing)")
    axes[1].set_title("Speed profiles: mobile (red) vs stationary (grey)", fontweight="bold")

    comp = df.groupby("split").mobile.agg(mobile="sum", total="size")
    comp["stationary"] = comp.total - comp.mobile
    comp[["mobile", "stationary"]].plot.bar(stacked=True, ax=axes[2], color=["firebrick", "lightgrey"], rot=0)
    axes[2].set_xlabel("split"); axes[2].set_ylabel("class-3 sequences")
    axes[2].set_title("Class 3 per split", fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_dir / "class3_overview.png", dpi=200)
    plt.close()
    print(f"\nSaved: {out_dir / 'class3_sequences.csv'} and class3_overview.png")


if __name__ == "__main__":
    main()
