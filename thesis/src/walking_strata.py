"""
Walking strata: one rule, from GT root positions only (no prior, no normalizer). Used for the split, oversampling,
evaluation, anchors and every analysis script.

A window is labelled on exactly the frames it covers:
  eval / test / analysis   the first 200 frames of a recording (the evaluated window)
  one-shot training        each 200-frame training window (stride 100) on its own frames
  AR training              each 60-frame training window on its own frames

Rules, checked in this order (first match decides), on the 0.5 s-smoothed planar root speed:
  1 stationary       planar root displacement below `min_travel` (0.65 m for a 200-frame window: identical to the
                     stationary evaluation track; scaled with the window length for shorter training windows)
  2 gait initiation  starts slowly (< 0.45 m/s in the observed frames or the first second) and speeds up by >= 0.40
                     m/s to >= 0.45 m/s; or accelerates steadily from below 0.85 m/s
  3 shuffling        mean speed < 0.62 m/s and >= 60% of frames below 0.62 m/s
  4 variable gait    a freeze (>= 0.5 s), irregular speed (CV >= 0.25), a path >= 12% longer than the straight line,
                     or a heading change >= 25 deg after the observed frames
  5 steady walking   none of the above
Gait termination is not a stratum (2026-11-05): almost all former cases slow down but keep walking.

Identifiers stay the label-file names of earlier runs; REPORT_NAMES gives the names used in the thesis.
Usage (writes and checks the label file of the evaluated windows):
  python -m thesis.src.walking_strata            write thesis/data/metadata/walking_strata_labels_200f.json
  python -m thesis.src.walking_strata --check    only check that the file matches the rule
"""

import argparse
import json
from pathlib import Path

import numpy as np

STRATA = ["Steady_Mobile", "Gait_Initiation", "Mixed_Oscillation", "Sustained_Shuffling", "Strictly_Stationary"]
REPORT_NAMES = {
    "Steady_Mobile": "steady walking",
    "Gait_Initiation": "gait initiation",
    "Mixed_Oscillation": "variable gait",
    "Sustained_Shuffling": "shuffling",
    "Strictly_Stationary": "stationary",
}

FPS = 30
PREFIX_LEN = 15  # observed frames (0.5 s)
SMOOTH_WINDOW = 15  # 0.5 s moving average of the planar root speed
EVAL_LEN = 200  # evaluated window
MIN_TRAVEL = 0.65  # m over EVAL_LEN frames: stationary evaluation track (windowing.min_z_travel)
V_STAT = 0.131  # m/s, standing / postural sway ceiling (freeze detection)
V_SHUFFLE_MAX = 0.620  # m/s, shuffling ceiling
LABEL_FILE = Path("thesis/data/metadata/walking_strata_labels_200f.json")


def smoothed_speed(trans, window=SMOOTH_WINDOW, fps=FPS):
    """Instantaneous and edge-padded moving-average planar speed (m/s) of root positions (T, 3), y up."""
    T = trans.shape[0]
    if T < 2:
        return np.zeros(T), np.zeros(T)
    v_inst = np.linalg.norm(np.diff(trans[:, [0, 2]], axis=0), axis=1) * fps
    v_inst = np.pad(v_inst, (0, 1), mode="edge")
    w = min(window, T)
    v_pad = np.pad(v_inst, (w // 2, w - 1 - w // 2), mode="edge")
    return v_inst, np.convolve(v_pad, np.ones(w) / w, mode="valid")


def heading_change_deg(trans, prefix_len=PREFIX_LEN):
    """Angle between the planar direction of the observed frames and the net direction after them (0 when either
    displacement is too small to define a direction)."""
    pref = trans[prefix_len - 1, [0, 2]] - trans[0, [0, 2]]
    targ = trans[-1, [0, 2]] - trans[prefix_len - 1, [0, 2]]
    n_p, n_t = float(np.linalg.norm(pref)), float(np.linalg.norm(targ))
    if n_p <= 0.05 or n_t <= 0.20:
        return 0.0
    return float(np.degrees(np.arccos(np.clip(np.dot(pref, targ) / (n_p * n_t), -1.0, 1.0))))


def longest_run(mask):
    best = cur = 0
    for m in mask:
        cur = cur + 1 if m else 0
        best = max(best, cur)
    return best


def travel_threshold(n_frames, min_travel=MIN_TRAVEL):
    """Stationary displacement limit for a window of n_frames: min_travel for the 200-frame evaluated window, the
    same mean speed (min_travel / 200 frames) for shorter training windows. Evaluated windows shorter than 200 frames
    use min_travel itself, like the stationary evaluation track."""
    return min_travel * min(1.0, n_frames / EVAL_LEN)


def classify(trans, min_travel=MIN_TRAVEL, prefix_len=PREFIX_LEN):
    """Stratum of one window from its root positions (T, 3) in metres, y up. Returns (stratum, stats).
    min_travel: displacement below which the window is stationary (see travel_threshold)."""
    trans = np.asarray(trans, dtype=np.float64)
    T = trans.shape[0]
    v_inst, v = smoothed_speed(trans, window=min(SMOOTH_WINDOW, max(3, T // 3)))
    path_len = float(np.sum(v_inst) / FPS)
    net_disp = float(np.linalg.norm(trans[-1, [0, 2]] - trans[0, [0, 2]]))
    tortuosity = float(min(path_len / (net_disp + 1e-6), 5.0)) if net_disp >= 0.30 else 1.0
    mean_v = float(np.mean(v))
    cv_v = float(np.std(v) / (mean_v + 1e-6))
    p_len = min(prefix_len, T)
    w_edge = min(30, max(10, T // 4))
    prefix_v = float(np.mean(v_inst[:p_len]))
    early_v = float(np.mean(v[:w_edge]))
    target_v = v[p_len:] if T > p_len else v
    peak_v = float(np.percentile(target_v, 90)) if len(target_v) else mean_v
    slope = float(np.polyfit(np.arange(T) / FPS, v, deg=1)[0]) if T > 10 else 0.0
    frac_slow = float(np.mean(v < V_SHUFFLE_MAX))
    mid = v[w_edge:-w_edge] if T > 2 * w_edge else np.array([])
    freeze_run = longest_run(mid < max(V_STAT * 1.5, 0.45 * mean_v)) if len(mid) else 0
    heading = heading_change_deg(trans, prefix_len) if T > prefix_len else 0.0
    stats = {
        "frames": T,
        "net_disp": net_disp,
        "mean_v": mean_v,
        "prefix_v": prefix_v,
        "early_v": early_v,
        "delta_v_init": peak_v - prefix_v,
        "slope": slope,
        "cv_v": cv_v,
        "tortuosity": tortuosity,
        "mid_freeze_run": freeze_run,
        "heading_dev_deg": heading,
    }

    if net_disp < min_travel:
        return "Strictly_Stationary", stats
    slow_start = prefix_v < 0.45 or early_v < 0.45
    surge = (peak_v - prefix_v >= 0.45) or (peak_v - early_v >= 0.40)
    ramp = prefix_v < 0.85 and (peak_v - prefix_v >= 0.55) and slope >= 0.14
    if (slow_start and surge and peak_v >= 0.45) or ramp:
        return "Gait_Initiation", stats
    if mean_v < V_SHUFFLE_MAX and frac_slow >= 0.60:
        return "Sustained_Shuffling", stats
    if freeze_run >= 15 or cv_v >= 0.25 or tortuosity >= 1.12 or heading >= 25.0:
        return "Mixed_Oscillation", stats
    return "Steady_Mobile", stats


def classify_eval_window(trans, min_travel=MIN_TRAVEL):
    """Stratum of the evaluated window (first 200 frames) of a recording."""
    return classify(np.asarray(trans)[:EVAL_LEN], min_travel=min_travel)[0]


def classify_training_window(trans_window, min_travel=MIN_TRAVEL):
    """Stratum of a training window, on its own frames (shorter windows: same mean-speed limit)."""
    return classify(trans_window, min_travel=travel_threshold(len(trans_window), min_travel))[0]


def label_recordings(trans_by_key, min_travel=MIN_TRAVEL):
    """{base key: stratum of its evaluated window} for {base key: root positions}."""
    return {k: classify_eval_window(t, min_travel) for k, t in trans_by_key.items()}


def load_root_positions(npz_path="thesis/data/raw/PD-GaM/3D_SMPL/PD-GaM_3D_SMPL_rot_trans_canonical.npz"):
    """{base key: canonical root positions (T, 3)} of every PD-GaM recording, as the dataloader reads them."""
    from thesis.src.dataloader import normalize_clip_key

    data = np.load(npz_path, allow_pickle=True)
    out = {}
    for k in data.files:
        if k.endswith("_trans"):
            out[normalize_clip_key(k)] = np.asarray(data[k])
    if not out:
        raise RuntimeError(f"No *_trans arrays in {npz_path}; check the key layout")
    return out


def check_label_file(key_to_stratum, trans_by_key, min_travel=MIN_TRAVEL):
    """Raise when a label file disagrees with the rule on any recording it shares with trans_by_key."""
    bad = [
        (k, key_to_stratum[k], classify_eval_window(t, min_travel))
        for k, t in trans_by_key.items()
        if k in key_to_stratum and key_to_stratum[k] != classify_eval_window(t, min_travel)
    ]
    if bad:
        raise RuntimeError(
            f"Walking strata label file disagrees with the rule on {len(bad)} recordings, e.g. {bad[:3]}."
            f" Rerun: python -m thesis.src.walking_strata"
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--min_travel", type=float, default=MIN_TRAVEL)
    args = parser.parse_args()
    trans = load_root_positions()
    if args.check:
        check_label_file(json.loads(LABEL_FILE.read_text()), trans, args.min_travel)
        print(f"OK: {LABEL_FILE} matches the rule ({len(trans)} recordings)")
        return
    labels = label_recordings(trans, args.min_travel)
    LABEL_FILE.write_text(json.dumps(labels, indent=2))
    counts = {REPORT_NAMES[s]: sum(v == s for v in labels.values()) for s in STRATA}
    print(f"Saved {len(labels)} labels to {LABEL_FILE}: {counts}")


if __name__ == "__main__":
    main()
