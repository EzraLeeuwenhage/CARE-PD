"""Builds the severity registry thesis/data/metadata/pd_gam_labels.json from the downloaded PD-GaM.pkl.

Usage (from the repository root): python -m thesis.data.metadata.load_severity_labels
"""

import json
import pickle

from thesis.src.paths import PD_GAM_PKL_PATH, SEVERITY_LABELS_PATH


def build_metadata_registry(pkl_path=PD_GAM_PKL_PATH, output_json_path=SEVERITY_LABELS_PATH):
    """Extracts the UPDRS-gait score of every walk and saves it as a JSON registry.

    Walks are keyed as "<patientID>__<walkID>" to match the keys of the preprocessed .npz files.
    """
    print(f"Loading heavy .pkl file from: {pkl_path}")
    with open(pkl_path, "rb") as f:
        data = pickle.load(f)

    key_to_severity = {}
    severity_to_keys = {}

    for patient_id, patient_walks in data.items():
        if not isinstance(patient_walks, dict):
            continue

        for walk_id, walk_entry in patient_walks.items():
            if isinstance(walk_entry, dict) and "UPDRS_GAIT" in walk_entry:
                score = int(walk_entry["UPDRS_GAIT"])
                composite_key = f"{patient_id}__{walk_id}"
                key_to_severity[composite_key] = score

                if score not in severity_to_keys:
                    severity_to_keys[score] = []
                severity_to_keys[score].append(composite_key)

    registry = {"key_to_severity": key_to_severity, "severity_to_keys": severity_to_keys}

    with open(output_json_path, "w") as f:
        json.dump(registry, f, indent=4)

    print(f"Successfully extracted metadata for {len(key_to_severity)} sequences.")
    print(f"Saved registry to: {output_json_path}")


if __name__ == "__main__":
    build_metadata_registry()
