"""
Audits patient distribution across walking strata and clinical severity classes
to design a zero-leakage subject-exclusive split.
"""

import json
from collections import defaultdict
from pathlib import Path
import numpy as np

DATA_PATH = Path("thesis/data/raw/PD-GaM/3D_SMPL/PD-GaM_3D_SMPL_rot_trans_canonical.npz")
STRATA_JSON = Path("thesis/data/metadata/walking_strata_labels.json")
LABELS_JSON = Path("thesis/data/metadata/pd_gam_labels.json")

def main():
    with open(STRATA_JSON, "r") as f:
        key_to_stratum = json.load(f)

    with open(LABELS_JSON, "r") as f:
        meta = json.load(f)
        key_to_sev = meta.get("key_to_severity", meta)

    patient_to_seqs = defaultdict(list)
    patient_strata = defaultdict(set)
    patient_sevs = defaultdict(set)

    with np.load(DATA_PATH, allow_pickle=True) as npz:
        keys = [k for k in npz.files if not k.endswith("_trans")]

        for k in keys:
            base_k = k.split("_down")[0] if "_down" in k else k
            base_k = base_k.replace("generated_walk_", "")
            
            # Extract patient ID from key prefix
            patient_id = k.split("__")[0] if "__" in k else k.split("-")[0]
            
            stratum = key_to_stratum.get(base_k, "Unclassified")
            sev = key_to_sev.get(base_k, -1)

            patient_to_seqs[patient_id].append(k)
            patient_strata[patient_id].add(stratum)
            patient_sevs[patient_id].add(sev)

    print("=" * 70)
    print(f"PATIENT-LEVEL DATASET SUMMARY (Total Patients: {len(patient_to_seqs)})")
    print("=" * 70)

    # Check scarce strata patient counts
    scarce_strata = [
        "Strictly_Stationary", 
        "Sustained_Shuffling", 
        "Mixed_Oscillation", 
        "Gait_Termination", 
        "Gait_Initiation"
    ]

    print(f"{'Walking Stratum':<24} | {'Total Seqs':<12} | {'Unique Patients':<16} | {'Patient IDs'}")
    print("-" * 75)
    for s in scarce_strata:
        patients_with_s = [p for p, strata_set in patient_strata.items() if s in strata_set]
        total_s = sum(1 for p in patients_with_s for k in patient_to_seqs[p] if key_to_stratum.get(k.split('_down')[0].replace('generated_walk_', '')) == s)
        p_list_str = ", ".join(patients_with_s[:5]) + ("..." if len(patients_with_s) > 5 else "")
        print(f"{s:<24} | {total_s:<12} | {len(patients_with_s):<16} | {p_list_str}")

    print("=" * 75)

if __name__ == "__main__":
    main()