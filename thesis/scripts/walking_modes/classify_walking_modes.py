"""
Classifies sequences into 6 walking strata based on 1s smoothed planar ground speed.
Utilizes a three-state model based on empirical distribution troughs:
- Stationary (< 0.131 m/s)
- Shuffling (0.131 - 0.310 m/s)
- Mobile (>= 0.310 m/s)
"""

from collections import Counter
import json
from pathlib import Path
import numpy as np


DATA_PATH = Path("thesis/data/raw/PD-GaM/3D_SMPL/PD-GaM_3D_SMPL_rot_trans_canonical.npz")
OUT_JSON = Path("thesis/data/metadata/walking_strata_labels.json")

# Empirical boundaries
V_STATIONARY = 0.131  # Standing Exit
V_MOBILITY = 0.310   # Shuffling Exit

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


def classify_sequence(v_smooth: np.ndarray, v_stat: float = 0.131, v_mob: float = 0.310) -> str:
    T = len(v_smooth)
    
    # Handle extremely short sequences
    if T < 30:
        if np.mean(v_smooth) >= v_mob: return "Steady_Mobile"
        if np.mean(v_smooth) < v_stat: return "Strictly_Stationary"
        return "Sustained_Shuffling"

    frac_stat = np.mean(v_smooth < v_stat)
    frac_mob = np.mean(v_smooth >= v_mob)
    frac_shuff = np.mean((v_smooth >= v_stat) & (v_smooth < v_mob))

    # Broad Boundary Filters (Steady States)
    if frac_mob >= 0.80:
        return "Steady_Mobile"
    if frac_stat >= 0.80:
        return "Strictly_Stationary"
    if frac_shuff >= 0.60 or (frac_mob < 0.20 and frac_stat < 0.20):
        return "Sustained_Shuffling"

    # Transition Window Analyses (first and last quarters)
    q = max(int(T * 0.25), 10)
    start_mob = np.mean(v_smooth[:q] >= v_mob) >= 0.50
    end_mob = np.mean(v_smooth[-q:] >= v_mob) >= 0.50

    if not start_mob and end_mob:
        return "Gait_Initiation"
    if start_mob and not end_mob:
        return "Gait_Termination"

    # Complex / Oscillating Sequences
    # Captures Freezing of Gait (Mobile -> Shuffling -> Mobile) and erratic stop-and-go walks
    return "Mixed_Oscillation"


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found at {DATA_PATH}")

    strata_map = {}
    with np.load(DATA_PATH, allow_pickle=True) as npz:
        trans_keys = [k for k in npz.files if k.endswith("_trans")]
        print(f"Classifying {len(trans_keys)} sequences using boundaries: {V_STATIONARY:.3f} m/s and {V_MOBILITY:.3f} m/s...")

        for k in trans_keys:
            base_key = k[:-6]  # Strip '_trans'
            trans = npz[k]
            v_smooth = get_smoothed_planar_velocity(trans, window_size=SMOOTH_WINDOW, fps=FPS)
            mode = classify_sequence(v_smooth, v_stat=V_STATIONARY, v_mob=V_MOBILITY)
            strata_map[base_key] = mode

    counts = Counter(strata_map.values())
    total = sum(counts.values())

    print("\n" + "=" * 55)
    print(f"{'Walking Stratum':<25} | {'Count':<10} | {'Percentage':<10}")
    print("-" * 55)
    for stratum, count in sorted(counts.items(), key=lambda x: x[1], reverse=True):
        pct = (count / total) * 100
        print(f"{stratum:<25} | {count:<10} | {pct:>6.2f}%")
    print("=" * 55)
    print(f"Total Sequences: {total}")

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump(strata_map, f, indent=2)
    print(f"Saved strata mapping to: {OUT_JSON.resolve()}")


if __name__ == "__main__":
    main()