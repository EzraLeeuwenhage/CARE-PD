"""
Visualizes 3D H36M skeletal sequences stratified by kinematic walking mode
(e.g., Strictly_Stationary, Gait_Initiation, Gait_Termination, Interrupted_Freezing).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

from thesis.src.care_pd.visualize_skel_walk_func import (
    h36m_joint_paths,
    visualize_sequence,
)

VALID_STRATA = [
    "Strictly_Stationary",
    "Gait_Initiation",
    "Gait_Termination",
    "Sustained_Shuffling",
    "Mixed_Oscillation",
    "Steady_Mobile",
]


def resolve_default_paths() -> tuple[str, str, str]:
    default_npz = Path("thesis/data/raw/PD-GaM/h36m/PD-GaM_h36m_rot_trans_canonical.npz")
    default_strata = Path("thesis/data/metadata/walking_strata_labels.json")
    default_labels = Path("thesis/data/metadata/pd_gam_labels.json")
    return str(default_npz), str(default_strata), str(default_labels)


def main():
    default_npz, default_strata, default_labels = resolve_default_paths()

    parser = argparse.ArgumentParser(
        description="Visualize skeletal walking sequences for a specific kinematic stratum."
    )
    parser.add_argument(
        "-s",
        "--stratum",
        type=str,
        required=True,
        help=f"Target stratum to visualize. Options: {VALID_STRATA} or 'all'.",
    )
    parser.add_argument(
        "-m",
        "--strata-labels",
        type=str,
        default=default_strata,
        help="Path to walking strata mapping JSON file.",
    )
    parser.add_argument(
        "-n",
        "--npzf",
        type=str,
        default=default_npz,
        help="Path to ground truth H36M NPZ file.",
    )
    parser.add_argument(
        "-l",
        "--labels",
        type=str,
        default=default_labels,
        help="Path to clinical severity labels JSON file.",
    )
    parser.add_argument("-fps", "--fps", type=int, default=30, help="Frames per second for playback.")
    parser.add_argument(
        "-p", "--projection", type=str, default="3d", choices=["2d", "3d"], help="Projection type."
    )
    parser.add_argument(
        "--save-gif",
        action="store_true",
        help="Save visualization to GIF instead of interactive display.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional limit on number of sequences to visualize.",
    )
    args = parser.parse_args()

    npz_path = Path(args.npzf)
    strata_path = Path(args.strata_labels)
    labels_path = Path(args.labels)

    if not npz_path.exists():
        raise FileNotFoundError(f"H36M NPZ file not found at '{npz_path}'.")
    if not strata_path.exists():
        raise FileNotFoundError(f"Strata labels JSON file not found at '{strata_path}'.")

    # Load H36M sequences
    raw_data = np.load(npz_path, allow_pickle=True)
    fname = npz_path.name

    # Load strata mapping
    with open(strata_path, "r") as f:
        key_to_stratum: dict[str, str] = json.load(f)

    # Load severity labels (if available)
    key_to_severity = {}
    if labels_path.exists():
        with open(labels_path, "r") as f:
            meta = json.load(f)
            key_to_severity = meta.get("key_to_severity", meta)

    # Resolve stratum argument (case-insensitive lookup)
    target_stratum = args.stratum.strip()
    strata_lookup = {s.lower(): s for s in VALID_STRATA}
    strata_lookup["all"] = "all"

    if target_stratum.lower() not in strata_lookup:
        valid_options = ", ".join(VALID_STRATA)
        raise ValueError(f"Unknown stratum '{target_stratum}'. Valid options: {valid_options}, or 'all'.")

    canonical_stratum = strata_lookup[target_stratum.lower()]

    # Filter matching sequences
    filtered_sequences = {}
    for key in raw_data.files:
        if key.endswith("_trans") or key.endswith("_frame_ids"):
            continue

        base_key = key.split("_down")[0] if "_down" in key else key
        base_key = base_key.replace("generated_walk_", "")

        stratum = key_to_stratum.get(base_key, key_to_stratum.get(key, None))
        if stratum is None:
            continue

        if canonical_stratum == "all" or stratum == canonical_stratum:
            filtered_sequences[key] = (raw_data[key], stratum, key_to_severity.get(base_key, None))

    total_seqs = len(filtered_sequences)
    print(f"\nTarget Stratum: {canonical_stratum}")
    print(f"Found {total_seqs} matching sequences in {fname}.")
    if total_seqs == 0:
        print("No matching sequences found. Check key alignment between NPZ and strata JSON.")
        return

    keys_to_play = list(filtered_sequences.keys())
    if args.limit:
        keys_to_play = keys_to_play[:args.limit]
        print(f"Limiting playback to first {args.limit} sequences.")

    # Sequential visualization loop
    for idx, name in enumerate(keys_to_play, 1):
        seq, stratum_name, sev_score = filtered_sequences[name]
        num_frames = seq.shape[0]
        duration_sec = num_frames / args.fps
        sev_str = f"Class {sev_score}" if sev_score is not None else "Unknown"

        print(f"\n[{idx}/{len(keys_to_play)}] Visualizing: {name}")
        print(f"    * Frames: {num_frames} ({duration_sec:.2f}s) | Stratum: {stratum_name} | Severity: {sev_str}")

        title = f"{name}\nStratum: {stratum_name} | Severity: {sev_str}"
        visualize_sequence(
            seq,
            title,
            show_joint_indexes=True,
            joint_paths=h36m_joint_paths,
            projection=args.projection,
            fps=args.fps,
            invert=None,
            minmax=None,
            save_gif=args.save_gif,
            heel_strikes=None,
            severity=sev_score if isinstance(sev_score, int) else None,
        )


if __name__ == "__main__":
    main()