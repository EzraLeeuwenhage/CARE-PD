"""
Applies verified reclassifications from suspicious_steady_mobile.json to 
thesis/data/metadata/walking_strata_labels.json with an automatic backup.

Reclassification Rules:
- Concealed_Initiation   -> Gait_Initiation
- Concealed_Termination  -> Gait_Termination
- Substantial_Shuffling  -> Sustained_Shuffling
- Mid_Sequence_Freezing  -> Sustained_Shuffling
- Erratic_Oscillation    -> Retained as Steady_Mobile
"""

import json
import shutil
from collections import Counter
from pathlib import Path

STRATA_JSON = Path("thesis/data/metadata/walking_strata_labels.json")
BACKUP_JSON = Path("thesis/data/metadata/walking_strata_labels_backup.json")
AUDIT_JSON = Path("thesis/data/metadata/suspicious_steady_mobile.json")

# Explicit reclassification mapping
RECLASSIFICATION_MAP = {
    "Concealed_Initiation": "Gait_Initiation",
    "Concealed_Termination": "Gait_Termination",
    "Substantial_Shuffling": "Sustained_Shuffling",
    "Mid_Sequence_Freezing": "Sustained_Shuffling",
}


def main():
    if not STRATA_JSON.exists():
        raise FileNotFoundError(f"Original strata file not found: {STRATA_JSON}")
    if not AUDIT_JSON.exists():
        raise FileNotFoundError(f"Audit file not found: {AUDIT_JSON}")

    # Create a safe backup before modifying
    shutil.copyfile(STRATA_JSON, BACKUP_JSON)
    print(f"Created backup at: {BACKUP_JSON.resolve()}")

    with open(STRATA_JSON, "r") as f:
        strata_dict: dict[str, str] = json.load(f)

    with open(AUDIT_JSON, "r") as f:
        audit_records: list[dict] = json.load(f)

    initial_counts = Counter(strata_dict.values())
    reassigned_counts = Counter()
    ignored_counts = Counter()

    # Apply reclassifications
    for item in audit_records:
        key = item["key"]
        primary_reason = item["primary_suspect_stratum"]

        if primary_reason in RECLASSIFICATION_MAP:
            new_stratum = RECLASSIFICATION_MAP[primary_reason]
            old_stratum = strata_dict.get(key, "Unknown")
            strata_dict[key] = new_stratum
            reassigned_counts[f"{primary_reason} -> {new_stratum}"] += 1
        elif primary_reason == "Erratic_Oscillation":
            ignored_counts["Erratic_Oscillation (Kept as Steady_Mobile)"] += 1
        else:
            ignored_counts[f"Unhandled ({primary_reason})"] += 1

    # Write updated source of truth
    with open(STRATA_JSON, "w") as f:
        json.dump(strata_dict, f, indent=2)

    final_counts = Counter(strata_dict.values())
    total_seqs = sum(final_counts.values())

    # Print change report
    print("\n" + "=" * 65)
    print("RECLASSIFICATION SUMMARY")
    print("=" * 65)
    for change, cnt in reassigned_counts.most_common():
        print(f"  * {change:<42}: {cnt:>3} sequences")
    for change, cnt in ignored_counts.most_common():
        print(f"  * {change:<42}: {cnt:>3} sequences")

    print("\n" + "=" * 65)
    print(f"{'Walking Stratum':<25} | {'Original':<8} | {'Updated':<8} | {'Shift':<6}")
    print("-" * 65)
    all_strata = sorted(
        set(initial_counts.keys()).union(final_counts.keys()),
        key=lambda s: final_counts[s],
        reverse=True,
    )
    for stratum in all_strata:
        orig = initial_counts.get(stratum, 0)
        upd = final_counts.get(stratum, 0)
        diff = upd - orig
        shift_str = f"+{diff}" if diff > 0 else (f"{diff}" if diff < 0 else "0")
        print(f"{stratum:<25} | {orig:<8} | {upd:<8} | {shift_str:<6}")
    print("=" * 65)
    print(f"Total Sequences: {total_seqs}")
    print(f"Updated metadata successfully saved to: {STRATA_JSON.resolve()}\n")


if __name__ == "__main__":
    main()