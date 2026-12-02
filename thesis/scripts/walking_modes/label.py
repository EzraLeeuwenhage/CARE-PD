"""
Unified Walking Strata Classifier & Purity Auditor
Classifies motion sequences into 6 walking strata based on the exact [0:200] frame
window used during training and evaluation:
1. Strictly_Stationary: Net travel < 0.5m AND >= 75% frames < 0.131 m/s
2. Gait_Initiation: Starts non-mobile (< 0.310 m/s), accelerates into sustained mobility (>= 0.310 m/s)
3. Gait_Termination: Starts mobile, decelerates into standstill/shuffling
4. Steady_Mobile: Sustained locomotion (>= 80% frames >= 0.310 m/s)
5. Sustained_Shuffling: Low-velocity locomotion (0.131 - 0.310 m/s for >= 50% of frames)
6. Mixed_Oscillation: In-place trembling, motor blocks, freezing, or erratic speed
"""

from __future__ import annotations

import json
import shutil
from collections import Counter
from pathlib import Path
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np

from thesis.src.data_splits import normalize_clip_key
from thesis.src.dataloader import FullSequenceSMPLDataset
from thesis.src.utils.pipeline_utils import load_config

CONFIG_PATH = "thesis/configs/spatiotemporal_3d.yaml"

DATA_PATH = Path("thesis/data/raw/PD-GaM/3D_SMPL/PD-GaM_3D_SMPL_rot_trans_canonical.npz")
OUT_JSON = Path("thesis/data/metadata/walking_strata_labels.json")
BACKUP_JSON = Path("thesis/data/metadata/walking_strata_labels_backup.json")
OUT_PLOT = Path("thesis/visualizations/01_analyses/strata_classification_200f_audit.png")

# Empirical velocity boundaries
V_STAT = 0.131    # Standing Exit (m/s)
V_MOB = 0.310     # Shuffling Exit (m/s)
MAX_LEN = 200     # Model sequence window (frames)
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
    """Returns the maximum consecutive True frames in a boolean array."""
    max_run, curr_run = 0, 0
    for val in condition_mask:
        if val:
            curr_run += 1
            max_run = max(max_run, curr_run)
        else:
            curr_run = 0
    return max_run


def classify_sequence_slice(trans_slice: np.ndarray) -> tuple[str, dict]:
    """Classifies a <=200 frame trajectory slice into one of 6 walking strata."""
    T = trans_slice.shape[0]
    v_smooth = get_smoothed_planar_velocity(trans_slice, window_size=min(SMOOTH_WINDOW, max(3, T // 3)), fps=FPS)

    net_disp = float(np.linalg.norm(trans_slice[-1, [0, 2]] - trans_slice[0, [0, 2]]))
    frac_stat = float(np.mean(v_smooth < V_STAT))
    frac_mob = float(np.mean(v_smooth >= V_MOB))
    frac_shuff = float(np.mean((v_smooth >= V_STAT) & (v_smooth < V_MOB)))

    # Edge analysis (first and last quarter of the sequence)
    q = max(int(T * 0.25), 10)
    start_v = float(np.mean(v_smooth[:q]))
    end_v = float(np.mean(v_smooth[-q:]))
    start_stat_frac = float(np.mean(v_smooth[:q] < V_STAT))
    end_stat_frac = float(np.mean(v_smooth[-q:] < V_STAT))

    # Longest continuous episodes
    mid_slice = v_smooth[q:-q] if T > 2 * q else np.array([])
    mid_freeze_run = find_longest_run(mid_slice < V_STAT) if len(mid_slice) > 0 else 0

    stats = {
        "frames": T,
        "net_disp": round(net_disp, 3),
        "mean_v": round(float(np.mean(v_smooth)), 3),
        "frac_stat": round(frac_stat, 3),
        "frac_mob": round(frac_mob, 3),
        "frac_shuff": round(frac_shuff, 3),
    }

    # 1. Unified Strictly Stationary check
    if net_disp < 0.50 and frac_stat >= 0.75:
        return "Strictly_Stationary", stats

    # 2. In-place Tremor / Freezing (did not travel 0.5m, but moved limbs actively)
    if net_disp < 0.50:
        if frac_shuff >= 0.40:
            return "Sustained_Shuffling", stats
        return "Mixed_Oscillation", stats

    # 3. Transitions: Initiation (standing/shuffling -> mobile)
    if start_v < V_MOB and end_v >= V_MOB and (start_stat_frac >= 0.30 or start_v < V_STAT * 1.3):
        return "Gait_Initiation", stats

    # 4. Transitions: Termination (mobile -> standing/stopping)
    if start_v >= V_MOB and end_v < V_MOB and (end_stat_frac >= 0.30 or end_v < V_STAT * 1.3):
        return "Gait_Termination", stats

    # 5. Mid-Sequence Motor Block / Freezing of Gait
    if mid_freeze_run >= 15 and frac_mob >= 0.40:
        return "Mixed_Oscillation", stats

    # 6. Steady States
    if frac_mob >= 0.80:
        return "Steady_Mobile", stats

    if frac_shuff >= 0.45 or (frac_mob < 0.20 and frac_stat < 0.30):
        return "Sustained_Shuffling", stats

    # 7. Residual erratic speed fluctuations
    return "Mixed_Oscillation", stats


def plot_summary_dashboard(strata_map: dict[str, str], all_stats: dict[str, dict], out_path: Path):
    """Renders distribution of classifications and kinematic metrics."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(16, 5.5))

    counts = Counter(strata_map.values())
    labels = [
        "Steady_Mobile", "Strictly_Stationary", "Sustained_Shuffling",
        "Mixed_Oscillation", "Gait_Initiation", "Gait_Termination"
    ]
    vals = [counts.get(k, 0) for k in labels]
    colors = ["#59a14f", "#e15759", "#edc948", "#b07aa1", "#4e79a7", "#f28e2b"]

    bars = axes[0].bar(labels, vals, color=colors, edgecolor="black", alpha=0.85)
    axes[0].set_title("Walking Strata Distribution (First 200 Frames / ≤ 6.7s)", fontsize=12, fontweight="bold")
    axes[0].set_ylabel("Sequence Count", fontsize=11)
    axes[0].tick_params(axis="x", rotation=25)
    axes[0].grid(axis="y", linestyle="--", alpha=0.5)

    for bar in bars:
        h = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width() / 2, h + 8, f"{int(h)}", ha="center", fontsize=10, fontweight="bold")

    # Panel 2: Net displacement by stratum
    data_by_stratum = defaultdict(list)
    for k, stratum in strata_map.items():
        data_by_stratum[stratum].append(all_stats[k]["net_disp"])

    box_data = [data_by_stratum[k] for k in labels]
    bplot = axes[1].boxplot(box_data, labels=labels, patch_artist=True, showfliers=False)
    for patch, c in zip(bplot["boxes"], colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.7)

    axes[1].axhline(0.5, color="red", linestyle="--", alpha=0.7, label="Evaluator Threshold (0.5m)")
    axes[1].set_title("Net Travel Displacement per Stratum (m)", fontsize=12, fontweight="bold")
    axes[1].set_ylabel("Displacement (m)", fontsize=11)
    axes[1].tick_params(axis="x", rotation=25)
    axes[1].legend(loc="upper left")
    axes[1].grid(axis="y", linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Saved audit plot to: {out_path.resolve()}")


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found at {DATA_PATH}")

    if OUT_JSON.exists():
        shutil.copyfile(OUT_JSON, BACKUP_JSON)
        print(f"Backed up existing labels to: {BACKUP_JSON.resolve()}")

    cfg = load_config(CONFIG_PATH)
    cfg['data']['normalize'] = False
    cfg['data']['root_representation'] = 'absolute'
    cfg['model']['generation_mode'] = 'one_shot'
    cfg['windowing']['max_sequence_len'] = MAX_LEN

    print(f"Loading sequences via FullSequenceSMPLDataset (mode='all', max_len={MAX_LEN})...")
    dataset = FullSequenceSMPLDataset(cfg, mode="all")

    strata_map = {}
    all_stats = {}

    for idx in range(len(dataset)):
        key, start_idx = dataset.window_indices[idx]
        base_key = normalize_clip_key(key)

        num_frames = dataset.pose_data[key].shape[0]
        T = min(num_frames - start_idx, dataset.max_len)

        # Extract the exact physical 3D root trajectory slice loaded by the dataloader
        trans_slice = dataset.trans_data[key][start_idx : start_idx + T]

        mode, stats = classify_sequence_slice(trans_slice)
        strata_map[base_key] = mode
        all_stats[base_key] = stats

    counts = Counter(strata_map.values())
    total = sum(counts.values())

    print("\n" + "=" * 60)
    print(f"{'Walking Stratum (Dataloader 200f Slice)':<38} | {'Count':<8} | {'Percentage'}")
    print("-" * 60)
    for stratum, cnt in counts.most_common():
        pct = (cnt / total) * 100
        print(f"{stratum:<38} | {cnt:<8} | {pct:>6.2f}%")
    print("=" * 60)

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump(strata_map, f, indent=2)
    print(f"\nSaved updated strata labels to: {OUT_JSON.resolve()}")

    plot_summary_dashboard(strata_map, all_stats, OUT_PLOT)


if __name__ == "__main__":
    main()