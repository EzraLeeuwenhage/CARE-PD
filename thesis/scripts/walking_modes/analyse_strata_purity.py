"""
Analyse sequences classified as 'Steady_Mobile' to detect concealed kinematic
pathologies (Gait Initiation, Gait Termination, Mid-sequence Freezing, Shuffling)
swallowed by broad thresholding (frac_mob >= 0.80).
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


DATA_PATH = Path("thesis/data/raw/PD-GaM/3D_SMPL/PD-GaM_3D_SMPL_rot_trans_canonical.npz")
STRATA_JSON = Path("thesis/data/metadata/walking_strata_labels.json")
LABELS_JSON = Path("thesis/data/metadata/pd_gam_labels.json")
OUT_SUSPECT_JSON = Path("thesis/data/metadata/suspicious_steady_mobile.json")
OUT_AUDIT_PLOT = Path("thesis/visualizations/01_analyses/steady_mobile_purity_audit.png")

V_STATIONARY = 0.131  # Standing Exit (m/s)
V_MOBILITY = 0.310    # Shuffling Exit (m/s)
FPS = 30
SMOOTH_WINDOW = 30


def get_smoothed_planar_velocity(trans: np.ndarray, window_size: int = 30, fps: int = 30) -> np.ndarray:
    """Computes moving-average horizontal ground speed sqrt(vx^2 + vz^2)."""
    if trans.shape[0] < 2:
        return np.zeros(trans.shape[0])

    dx = np.diff(trans[:, 0])
    dz = np.diff(trans[:, 2])
    v_inst = np.sqrt(dx**2 + dz**2) * fps
    v_inst = np.pad(v_inst, (0, 1), mode="edge")
    kernel = np.ones(window_size) / window_size
    return np.convolve(v_inst, kernel, mode="same")


def find_longest_run(condition_mask: np.ndarray) -> int:
    """Finds the maximum number of consecutive True frames in a boolean mask."""
    max_run = 0
    current_run = 0
    for val in condition_mask:
        if val:
            current_run += 1
            if current_run > max_run:
                max_run = current_run
        else:
            current_run = 0
    return max_run


def audit_steady_mobile_sequence(v_smooth: np.ndarray, trans: np.ndarray) -> dict | None:
    """Analyzes a sequence for non-steady kinematic anomalies."""
    T = len(v_smooth)
    if T < 30:
        return None

    frac_stat = float(np.mean(v_smooth < V_STATIONARY))
    frac_shuff = float(np.mean((v_smooth >= V_STATIONARY) & (v_smooth < V_MOBILITY)))
    frac_non_mob = frac_stat + frac_shuff
    min_v = float(np.min(v_smooth))
    mean_v = float(np.mean(v_smooth))
    std_v = float(np.std(v_smooth))
    cv_v = float(std_v / (mean_v + 1e-6))

    # Longest continuous episodes
    run_stat = find_longest_run(v_smooth < V_STATIONARY)
    run_non_mob = find_longest_run(v_smooth < V_MOBILITY)

    # Edge analysis (Window = first/last 25% or 30 frames)
    w_edge = min(max(int(T * 0.25), 15), 45)
    start_v_mean = float(np.mean(v_smooth[:w_edge]))
    end_v_mean = float(np.mean(v_smooth[-w_edge:]))
    mid_v = v_smooth[w_edge:-w_edge] if T > 2 * w_edge else np.array([])
    mid_run_stat = find_longest_run(mid_v < V_STATIONARY) if len(mid_v) > 0 else 0

    suspect_reasons = []

    # Concealed Initiation (standing/shuffling at start, mobile later)
    if start_v_mean < V_MOBILITY and end_v_mean >= V_MOBILITY and (np.mean(v_smooth[:w_edge] < V_STATIONARY) >= 0.40 or start_v_mean < V_STATIONARY * 1.2):
        suspect_reasons.append("Concealed_Initiation")

    # Concealed Termination (mobile at start, stopping/shuffling at end)
    if end_v_mean < V_MOBILITY and start_v_mean >= V_MOBILITY and (np.mean(v_smooth[-w_edge:] < V_STATIONARY) >= 0.40 or end_v_mean < V_STATIONARY * 1.2):
        suspect_reasons.append("Concealed_Termination")

    # Mid-Sequence Freezing / Hesitation (Freeze in middle of sustained locomotion)
    if mid_run_stat >= 15 or (len(mid_v) > 0 and find_longest_run(mid_v < V_MOBILITY) >= 25):
        suspect_reasons.append("Mid_Sequence_Freezing")

    # Substantial Shuffling (Significant proportion of sequence is slow/shuffling)
    if frac_shuff >= 0.10:
        suspect_reasons.append("Substantial_Shuffling")

    # Erratic Oscillation / Highly Variable Speed (CV > 0.40 and notable drops)
    if cv_v >= 0.40 and min_v < V_MOBILITY:
        suspect_reasons.append("Erratic_Oscillation")

    if not suspect_reasons:
        return None

    # Suspicion score: Higher = more severe deviation from clean steady locomotion
    score = (
        (frac_stat * 3.0) +
        (frac_shuff * 1.5) +
        (0.25 if run_stat >= 15 else 0.0) +
        (0.20 if "Mid_Sequence_Freezing" in suspect_reasons else 0.0) +
        (0.15 if "Concealed_Initiation" in suspect_reasons or "Concealed_Termination" in suspect_reasons else 0.0)
    )

    return {
        "num_frames": int(T),
        "duration_sec": round(T / FPS, 2),
        "suspicion_score": round(score, 3),
        "primary_suspect_stratum": suspect_reasons[0],
        "all_suspect_reasons": suspect_reasons,
        "metrics": {
            "min_velocity": round(min_v, 3),
            "mean_velocity": round(mean_v, 3),
            "velocity_cv": round(cv_v, 3),
            "frac_stationary": round(frac_stat, 3),
            "frac_shuffling": round(frac_shuff, 3),
            "frac_non_mobile": round(frac_non_mob, 3),
            "longest_stationary_run_frames": int(run_stat),
            "longest_non_mobile_run_frames": int(run_non_mob),
            "start_mean_velocity": round(start_v_mean, 3),
            "end_mean_velocity": round(end_v_mean, 3),
        }
    }


def plot_audit_summary(all_steady_metrics: list[dict], flagged_records: list[dict], out_path: Path):
    """Generates an audit distribution summary plot."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))

    # Panel 1: Non-Mobile Frame Fraction Distribution
    non_mob_pcts = [m["frac_non_mobile"] * 100 for m in all_steady_metrics]
    axes[0].hist(non_mob_pcts, bins=40, color="#5b8def", edgecolor="black", alpha=0.7)
    axes[0].axvline(5.0, color="orange", linestyle="--", linewidth=2.0, label="5% Non-Mobile Threshold")
    axes[0].axvline(10.0, color="red", linestyle="--", linewidth=2.0, label="10% Non-Mobile Threshold")
    axes[0].set_title("Non-Mobile Frame Fraction in 'Steady_Mobile' (N={:,})".format(len(all_steady_metrics)), fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Percentage of Non-Mobile Frames (< 0.310 m/s)", fontsize=11)
    axes[0].set_ylabel("Frequency", fontsize=11)
    axes[0].legend(loc="upper right")
    axes[0].grid(axis="y", linestyle="--", alpha=0.5)

    # Panel 2: Flagged Candidate Subtypes
    reasons_flat = [r for item in flagged_records for r in item["all_suspect_reasons"]]
    counts = Counter(reasons_flat)
    sorted_labels = sorted(counts.keys(), key=lambda k: counts[k], reverse=True)
    sorted_vals = [counts[k] for k in sorted_labels]

    bars = axes[1].barh(sorted_labels, sorted_vals, color="#e15759", edgecolor="black", alpha=0.8)
    axes[1].set_title(f"Flagged Potential Misclassifications (Total Flagged = {len(flagged_records)})", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Count of Sequences", fontsize=11)
    axes[1].invert_yaxis()
    axes[1].grid(axis="x", linestyle="--", alpha=0.5)

    for bar in bars:
        w = bar.get_width()
        axes[1].text(w + 1, bar.get_y() + bar.get_height() / 2, f"{int(w)}", va="center", fontsize=10, fontweight="bold")

    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Saved audit plot to: {out_path.resolve()}")


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found at {DATA_PATH}")
    if not STRATA_JSON.exists():
        raise FileNotFoundError(f"Strata mapping JSON not found at {STRATA_JSON}")

    with open(STRATA_JSON, "r") as f:
        strata_map = json.load(f)

    key_to_severity = {}
    if LABELS_JSON.exists():
        with open(LABELS_JSON, "r") as f:
            meta = json.load(f)
            key_to_severity = meta.get("key_to_severity", meta)

    flagged_records = []
    all_steady_metrics = []

    with np.load(DATA_PATH, allow_pickle=True) as npz:
        trans_keys = [k for k in npz.files if k.endswith("_trans")]
        print(f"Scanning {len(trans_keys)} total sequences for 'Steady_Mobile' anomalies...")

        for k in trans_keys:
            base_key = k[:-6]  # Strip '_trans'
            if strata_map.get(base_key) != "Steady_Mobile":
                continue

            trans = npz[k]
            v_smooth = get_smoothed_planar_velocity(trans, window_size=SMOOTH_WINDOW, fps=FPS)

            frac_stat = float(np.mean(v_smooth < V_STATIONARY))
            frac_shuff = float(np.mean((v_smooth >= V_STATIONARY) & (v_smooth < V_MOBILITY)))
            all_steady_metrics.append({
                "key": base_key,
                "frac_non_mobile": frac_stat + frac_shuff
            })

            res = audit_steady_mobile_sequence(v_smooth, trans)
            if res is not None:
                res["key"] = base_key
                res["severity"] = key_to_severity.get(base_key, -1)
                flagged_records.append(res)

    # Sort descending by suspicion score
    flagged_records.sort(key=lambda x: x["suspicion_score"], reverse=True)

    print("\n" + "=" * 70)
    print("STEADY MOBILE PURITY AUDIT RESULTS")
    print("=" * 70)
    print(f"Total 'Steady_Mobile' Sequences Analyzed: {len(all_steady_metrics)}")
    print(f"Flagged Suspicious Sequences:              {len(flagged_records)} ({len(flagged_records) / max(len(all_steady_metrics), 1) * 100:.2f}%)")
    print("-" * 70)

    cat_counts = Counter([item["primary_suspect_stratum"] for item in flagged_records])
    for cat, c in cat_counts.most_common():
        print(f"  * {cat:<26}: {c} sequences")
    print("=" * 70)

    # Save detailed JSON registry
    OUT_SUSPECT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_SUSPECT_JSON, "w") as f:
        json.dump(flagged_records, f, indent=2)
    print(f"\nSaved suspicious candidate records to: {OUT_SUSPECT_JSON.resolve()}")

    plot_audit_summary(all_steady_metrics, flagged_records, OUT_AUDIT_PLOT)

    # Display Top 10 Worst Offenders
    print("\n--- TOP 10 STRONGEST RECLASSIFICATION CANDIDATES ---")
    header = f"{'Rank':<4} | {'Sequence Key':<28} | {'Score':<6} | {'Primary Concern':<24} | {'Non-Mob %':<9} | {'Sev':<4}"
    print(header)
    print("-" * len(header))
    for i, item in enumerate(flagged_records[:10], 1):
        print(
            f"{i:<4} | {item['key']:<28} | {item['suspicion_score']:<6.3f} | "
            f"{item['primary_suspect_stratum']:<24} | "
            f"{item['metrics']['frac_non_mobile'] * 100:>7.1f}% | "
            f"Class {item['severity']}"
        )
    print("=" * len(header))


if __name__ == "__main__":
    main()