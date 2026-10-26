"""
Visualizes 3D H36M skeletal sequences stratified by kinematic walking mode.
Supports:
  - Standard strata (Strictly_Stationary, Gait_Initiation, Steady_Mobile, etc.)
  - Severity sub-strata (e.g., Steady_Mobile_sev_0, Steady_Mobile_sev_2)
  - 60-frame AR window or 200-frame One-Shot canvas alignment (--use-60f, --use-200f)
  - SMPL-to-H36M auto-conversion if SMPL NPZ is passed
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
import torch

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


def resolve_default_paths() -> tuple[str, str, str, str, str]:
    default_h36m_npz = Path("thesis/data/raw/PD-GaM/h36m/PD-GaM_h36m_rot_trans_canonical.npz")
    default_strata = Path("thesis/data/metadata/walking_strata_labels.json")
    default_labels = Path("thesis/data/metadata/pd_gam_labels.json")
    default_audit = Path("thesis/data/metadata/suspicious_steady_mobile.json")
    default_config = Path("thesis/configs/spatiotemporal_3d.yaml")

    return (
        str(default_h36m_npz),
        str(default_strata),
        str(default_labels),
        str(default_audit),
        str(default_config),
    )


def resolve_matched_strata(target_query: str, available_strata: list[str]) -> tuple[list[str], int | None]:
    """Resolves CLI string query to canonical strata and optional severity constraint."""
    q = target_query.lower().strip()
    sev_filter = None

    if "_sev_" in q:
        parts = q.split("_sev_")
        q = parts[0]
        if parts[1].isdigit():
            sev_filter = int(parts[1])

    if q == "all":
        return available_strata, sev_filter

    exact_map = {s.lower(): s for s in available_strata}
    if q in exact_map:
        return [exact_map[q]], sev_filter

    if q in ["steady_mobile", "mobile", "steady"]:
        matches = [s for s in available_strata if s == "Steady_Mobile" or s.startswith("Steady_")]
        if matches:
            return matches, sev_filter

    substr_matches = [s for s in available_strata if q in s.lower()]
    if substr_matches:
        return substr_matches, sev_filter

    return [], sev_filter


def convert_smpl_to_h36m(pose_seq: np.ndarray, trans_seq: np.ndarray) -> np.ndarray:
    """Converts (T, 24, D) SMPL pose and (T, 3) translation into (T, 17, 3) H36M world skeletons."""
    from smplx.body_models import SMPL
    from thesis.src.utils.geometry_utils import batched_forward_to_h36m

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    smpl_model = SMPL(model_path="thesis/data/care_pd_preprocessing/SMPL_NEUTRAL.pkl", num_betas=10).eval().to(device)
    h36m_regressor = torch.tensor(
        np.load("thesis/data/care_pd_preprocessing/J_regressor_h36m_correct.npy"), dtype=torch.float32
    ).to(device)

    p_tensor = torch.tensor(pose_seq, dtype=torch.float32).unsqueeze(0)
    t_tensor = torch.tensor(trans_seq, dtype=torch.float32).unsqueeze(0)

    h36m_out = batched_forward_to_h36m([p_tensor], [t_tensor], smpl_model, h36m_regressor, device)
    return h36m_out[0]


def get_dataloader_slice(
    raw_seq: np.ndarray,
    stratum: str,
    max_len: int = 200,
) -> tuple[np.ndarray, int, int]:
    """Extracts exact model window slice consistent with FullSequenceSMPLDataset / SMPLDataset.

    - Gait_Termination: anchors to terminal max_len frames (where stopping occurs).
    - All other strata: anchors to entry max_len frames [0:max_len].
    """
    total_frames = raw_seq.shape[0]
    if total_frames <= max_len:
        return raw_seq, 0, total_frames

    if stratum == "Gait_Termination":
        start_idx = total_frames - max_len
        end_idx = total_frames
    else:
        start_idx = 0
        end_idx = max_len

    return raw_seq[start_idx:end_idx], start_idx, end_idx


def main():
    default_npz, default_strata, default_labels, default_audit, default_config = resolve_default_paths()

    parser = argparse.ArgumentParser(
        description="Visualize skeletal sequences by stratum or severity sub-group."
    )
    parser.add_argument(
        "-s",
        "--stratum",
        type=str,
        required=True,
        help=(
            f"Target stratum. Standard: {VALID_STRATA}. "
            f"Or severity query: 'steady_mobile_sev_0' to 'steady_mobile_sev_3'. Or 'all'."
        ),
    )
    parser.add_argument(
        "--use-60f",
        "--slice-60f",
        action="store_true",
        help="Extract the exact 60-frame window slice (AR window size).",
    )
    parser.add_argument(
        "--use-200f",
        "--slice-200f",
        action="store_true",
        help="Extract the exact 200-frame model window (One-Shot canvas).",
    )
    parser.add_argument(
        "--max-len",
        type=int,
        default=None,
        help="Custom sequence slice length (overrides --use-60f / --use-200f).",
    )
    parser.add_argument(
        "--sev",
        "--severity",
        type=int,
        default=None,
        choices=[0, 1, 2, 3],
        help="Filter sequences by clinical severity class (0, 1, 2, 3).",
    )
    parser.add_argument(
        "-m",
        "--strata-labels",
        type=str,
        default=None,
        help="Path to walking strata mapping JSON file (defaults to matching length labels if available).",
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
        help="Path to ground truth H36M or SMPL NPZ file.",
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

    # Determine slice length
    slice_len = None
    if args.max_len is not None:
        slice_len = args.max_len
    elif args.use_60f:
        slice_len = 60
    elif args.use_200f:
        slice_len = 200

    use_slice = slice_len is not None
    active_max_len = slice_len if use_slice else 200

    # Auto-resolve strata labels file matching slice length if not explicitly passed
    if args.strata_labels is not None:
        strata_path = Path(args.strata_labels)
    elif use_slice and Path(f"thesis/data/metadata/walking_strata_labels_{active_max_len}f.json").exists():
        strata_path = Path(f"thesis/data/metadata/walking_strata_labels_{active_max_len}f.json")
    else:
        strata_path = Path(default_strata)

    npz_path = Path(args.npzf)
    audit_path = Path(args.audit_file)
    labels_path = Path(args.labels)

    if not npz_path.exists():
        raise FileNotFoundError(f"NPZ file not found at '{npz_path}'.")

    raw_data = np.load(npz_path, allow_pickle=True)
    fname = npz_path.name

    key_to_severity = {}
    if labels_path.exists():
        with open(labels_path, "r") as f:
            meta = json.load(f)
            key_to_severity = meta.get("key_to_severity", meta)

    target_query = args.stratum.strip()
    is_audit_mode = (
        target_query.lower() in ["suspect", "suspects", "audit"]
        or any(target_query.lower() == sub.lower() for sub in AUDIT_SUBTYPES)
    )

    filtered_sequences = {}

    if is_audit_mode:
        if not audit_path.exists():
            raise FileNotFoundError(f"Audit JSON not found at '{audit_path}'.")
        with open(audit_path, "r") as f:
            audit_list = json.load(f)

        for item in audit_list:
            base_key = item["key"]
            primary_reason = item["primary_suspect_stratum"]
            all_reasons = item.get("all_suspect_reasons", [])

            matches = (
                target_query.lower() in ["suspect", "suspects", "audit"]
                or target_query.lower() == primary_reason.lower()
                or any(target_query.lower() == r.lower() for r in all_reasons)
            )
            if not matches:
                continue

            seq_found = None
            for key_variant in [base_key, f"{base_key}_down", f"generated_walk_{base_key}"]:
                if key_variant in raw_data:
                    seq_found = raw_data[key_variant]
                    break

            if seq_found is not None:
                sev_val = item.get("severity", key_to_severity.get(base_key, None))
                if args.sev is not None and sev_val != args.sev:
                    continue

                if use_slice:
                    seq_found, s_idx, e_idx = get_dataloader_slice(seq_found, primary_reason, active_max_len)
                    slice_note = f"[{active_max_len}f Slice: frames {s_idx:03d} -> {e_idx:03d}]"
                else:
                    slice_note = "[Full Sequence]"

                annotation = (
                    f"SUSPECT: {primary_reason} | {slice_note} | "
                    f"Score={item['suspicion_score']:.2f} | NonMob={item['metrics']['frac_non_mobile']*100:.1f}%"
                )
                filtered_sequences[base_key] = (seq_found, annotation, sev_val)

        mode_desc = f"Audit Suspects (Filter: '{args.stratum}')"

    else:
        if not strata_path.exists():
            raise FileNotFoundError(f"Strata labels JSON file not found at '{strata_path}'.")

        with open(strata_path, "r") as f:
            key_to_stratum: dict[str, str] = json.load(f)

        available_strata = sorted(list(set(key_to_stratum.values())))
        matched_strata, inline_sev = resolve_matched_strata(target_query, available_strata)

        effective_sev = args.sev if args.sev is not None else inline_sev

        if not matched_strata:
            available_str_list = "\n  - " + "\n  - ".join(available_strata)
            raise ValueError(
                f"Could not match query '{args.stratum}' to any strata in {strata_path.name}.\n"
                f"Available strata in file:{available_str_list}"
            )

        sev_desc = f" (Severity Class {effective_sev})" if effective_sev is not None else ""
        mode_desc = f"Matched Strata: {', '.join(matched_strata)}{sev_desc}"

        for key in raw_data.files:
            if key.endswith("_trans") or key.endswith("_frame_ids"):
                continue

            base_key = key.split("_down")[0] if "_down" in key else key
            base_key = base_key.replace("generated_walk_", "")

            stratum = key_to_stratum.get(base_key, key_to_stratum.get(key, None))
            if stratum not in matched_strata:
                continue

            sev_val = key_to_severity.get(base_key, None)
            if effective_sev is not None and sev_val != effective_sev:
                continue

            raw_seq = raw_data[key]

            if raw_seq.ndim == 4 or (raw_seq.ndim == 3 and raw_seq.shape[1] in [24, 25]):
                trans_k = f"{key}_trans"
                trans_raw = raw_data[trans_k] if trans_k in raw_data else np.zeros((raw_seq.shape[0], 3))
                if use_slice:
                    p_slice, s_idx, e_idx = get_dataloader_slice(raw_seq, stratum, active_max_len)
                    t_slice, _, _ = get_dataloader_slice(trans_raw, stratum, active_max_len)
                    seq_h36m = convert_smpl_to_h36m(p_slice, t_slice)
                    slice_info = f"[{active_max_len}f Slice: frames {s_idx:03d} -> {e_idx:03d}]"
                else:
                    seq_h36m = convert_smpl_to_h36m(raw_seq, trans_raw)
                    slice_info = "[Full Sequence]"
            else:
                if use_slice:
                    seq_h36m, s_idx, e_idx = get_dataloader_slice(raw_seq, stratum, active_max_len)
                    slice_info = f"[{active_max_len}f Slice: frames {s_idx:03d} -> {e_idx:03d}]"
                else:
                    seq_h36m = raw_seq
                    slice_info = "[Full Sequence]"

            annotation = f"Stratum: {stratum} | {slice_info}"
            filtered_sequences[key] = (seq_h36m, annotation, sev_val)

    total_seqs = len(filtered_sequences)
    print(f"\nMode: {mode_desc}")
    print(f"Canvas Windowing: {f'{active_max_len}-Frame Slices' if use_slice else 'Full Raw Sequences'}")
    print(f"Loaded Strata File: {strata_path}")
    print(f"Found {total_seqs} matching sequences in {fname}.")
    if total_seqs == 0:
        print("No matching sequences found. Check strata name or severity filter.")
        return

    keys_to_play = list(filtered_sequences.keys())
    if args.limit:
        keys_to_play = keys_to_play[:args.limit]
        print(f"Limiting playback to first {args.limit} sequences.")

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