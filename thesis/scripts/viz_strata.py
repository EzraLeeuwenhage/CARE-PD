"""
Visualizes 3D H36M skeletal sequences stratified by kinematic walking mode.
Supports standard strata (Strictly_Stationary, Steady_Mobile, etc.) as well as
audit suspect filters (suspect, Concealed_Initiation, Mid_Sequence_Freezing, etc.).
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

AUDIT_SUBTYPES = [
    "Concealed_Initiation",
    "Concealed_Termination",
    "Mid_Sequence_Freezing",
    "Substantial_Shuffling",
    "Erratic_Oscillation",
]


def resolve_default_paths() -> tuple[str, str, str, str]:
    default_npz = Path("thesis/data/raw/PD-GaM/h36m/PD-GaM_h36m_rot_trans_canonical.npz")
    default_strata = Path("thesis/data/metadata/walking_strata_labels.json")
    default_labels = Path("thesis/data/metadata/pd_gam_labels.json")
    default_audit = Path("thesis/data/metadata/suspicious_steady_mobile.json")
    return str(default_npz), str(default_strata), str(default_labels), str(default_audit)


def main():
    default_npz, default_strata, default_labels, default_audit = resolve_default_paths()

    parser = argparse.ArgumentParser(
        description="Visualize skeletal sequences by stratum or audit suspect classification."
    )
    parser.add_argument(
        "-s",
        "--stratum",
        type=str,
        required=True,
        help=(
            f"Target stratum or audit category. Standard options: {VALID_STRATA}, 'all'. "
            f"Audit options: 'suspect', {AUDIT_SUBTYPES}."
        ),
    )
    parser.add_argument(
        "-m",
        "--strata-labels",
        type=str,
        default=default_strata,
        help="Path to walking strata mapping JSON file.",
    )
    parser.add_argument(
        "-a",
        "--audit-file",
        type=str,
        default=default_audit,
        help="Path to suspicious_steady_mobile.json audit registry.",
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
    audit_path = Path(args.audit_file)
    labels_path = Path(args.labels)

    if not npz_path.exists():
        raise FileNotFoundError(f"H36M NPZ file not found at '{npz_path}'.")

    raw_data = np.load(npz_path, allow_pickle=True)
    fname = npz_path.name

    # Load severity labels
    key_to_severity = {}
    if labels_path.exists():
        with open(labels_path, "r") as f:
            meta = json.load(f)
            key_to_severity = meta.get("key_to_severity", meta)

    target_query = args.stratum.strip().lower()

    # Determine mode: Audit Inspection vs. Standard Stratum Inspection
    is_audit_mode = (
        target_query in ["suspect", "suspects", "audit"] or
        any(target_query == sub.lower() for sub in AUDIT_SUBTYPES)
    )

    filtered_sequences = {}

    if is_audit_mode:
        if not audit_path.exists():
            raise FileNotFoundError(
                f"Audit JSON not found at '{audit_path}'. Run `python audit_strata_purity.py` first."
            )
        with open(audit_path, "r") as f:
            audit_list = json.load(f)

        # Match and index suspects
        for item in audit_list:
            base_key = item["key"]
            primary_reason = item["primary_suspect_stratum"]
            all_reasons = item.get("all_suspect_reasons", [])

            matches = (
                target_query in ["suspect", "suspects", "audit"] or
                target_query == primary_reason.lower() or
                any(target_query == r.lower() for r in all_reasons)
            )

            if not matches:
                continue

            # Look up sequence in NPZ
            seq_found = None
            for key_variant in [base_key, f"{base_key}_down", f"generated_walk_{base_key}"]:
                if key_variant in raw_data:
                    seq_found = raw_data[key_variant]
                    break

            if seq_found is not None:
                annotation = (
                    f"SUSPECT: {primary_reason} | Score={item['suspicion_score']:.2f} | "
                    f"NonMob={item['metrics']['frac_non_mobile']*100:.1f}%"
                )
                filtered_sequences[base_key] = (seq_found, annotation, item.get("severity", key_to_severity.get(base_key, None)))

        mode_desc = f"Audit Suspects (Filter: '{args.stratum}')"

    else:
        # Standard Strata Mode
        if not strata_path.exists():
            raise FileNotFoundError(f"Strata labels JSON file not found at '{strata_path}'.")

        with open(strata_path, "r") as f:
            key_to_stratum: dict[str, str] = json.load(f)

        strata_lookup = {s.lower(): s for s in VALID_STRATA}
        strata_lookup["all"] = "all"

        if target_query not in strata_lookup:
            valid_opts = ", ".join(VALID_STRATA + ["suspect"] + AUDIT_SUBTYPES)
            raise ValueError(f"Unknown stratum or audit filter '{args.stratum}'. Valid options: {valid_opts}, or 'all'.")

        canonical_stratum = strata_lookup[target_query]
        mode_desc = f"Standard Stratum: {canonical_stratum}"

        for key in raw_data.files:
            if key.endswith("_trans") or key.endswith("_frame_ids"):
                continue

            base_key = key.split("_down")[0] if "_down" in key else key
            base_key = base_key.replace("generated_walk_", "")

            stratum = key_to_stratum.get(base_key, key_to_stratum.get(key, None))
            if stratum is None:
                continue

            if canonical_stratum == "all" or stratum == canonical_stratum:
                filtered_sequences[key] = (raw_data[key], f"Stratum: {stratum}", key_to_severity.get(base_key, None))

    total_seqs = len(filtered_sequences)
    print(f"\nMode: {mode_desc}")
    print(f"Found {total_seqs} matching sequences in {fname}.")
    if total_seqs == 0:
        print("No matching sequences found. Check key alignment.")
        return

    keys_to_play = list(filtered_sequences.keys())
    if args.limit:
        keys_to_play = keys_to_play[:args.limit]
        print(f"Limiting playback to first {args.limit} sequences.")

    # Visualization loop
    for idx, name in enumerate(keys_to_play, 1):
        seq, annotation, sev_score = filtered_sequences[name]
        num_frames = seq.shape[0]
        duration_sec = num_frames / args.fps
        sev_str = f"Class {sev_score}" if sev_score is not None else "Unknown"

        print(f"\n[{idx}/{len(keys_to_play)}] Visualizing: {name}")
        print(f"    * Frames: {num_frames} ({duration_sec:.2f}s) | {annotation} | Severity: {sev_str}")

        title = f"{name}\n{annotation} | Severity: {sev_str}"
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