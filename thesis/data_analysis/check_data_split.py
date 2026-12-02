"""Audits how patients spread over walking strata and severity classes, and checks the split for leakage.

1. Per-patient table of the sequence counts per severity class and walking stratum (200-frame labels).
2. Simulates compute_patient_stratified_splits for several (eval_split, test_split) candidates.
3. Builds the real train / eval / test datasets (AR and one-shot modes) from a config and verifies that their
   patient sets are disjoint.

Usage (from the repository root): python -m thesis.data_analysis.check_data_split [config_path]
"""

import contextlib
import copy
import io
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from thesis.src.data_splits import (
    compute_patient_stratified_splits,
    extract_patient_id,
    normalize_clip_key,
    verify_no_patient_leakage,
)
from thesis.src.dataloader import BaseSMPLDataset
from thesis.src.paths import CANONICAL_3D_PATH, SEVERITY_LABELS_PATH, STRATA_LABELS_PATH
from thesis.src.utils.pipeline_utils import load_config
from thesis.src.walking_strata import STRATA

MIN_FRAMES = 60

SPLIT_CANDIDATES = [(0.1, 0.2), (0.2, 0.2), (0.15, 0.15)]
SHARED_EVAL_SEVERITIES = (3,)  # test sequences of these classes are also copied into eval


def load_metadata():
    """Reads the strata and severity labels and the keys of all sequences with at least MIN_FRAMES frames."""
    with open(STRATA_LABELS_PATH) as f:
        key_to_stratum = json.load(f)
    with open(SEVERITY_LABELS_PATH) as f:
        meta = json.load(f)
        key_to_sev = meta.get("key_to_severity", meta)
    with np.load(CANONICAL_3D_PATH, allow_pickle=True) as npz:
        keys = [k for k in npz.files if not k.endswith("_trans") and npz[k].shape[0] >= MIN_FRAMES]
    return keys, key_to_stratum, key_to_sev


def print_patient_table(keys, key_to_stratum, key_to_sev):
    """Prints, per patient, the number of sequences per severity class and walking stratum."""
    patient_to_seqs = defaultdict(list)
    for k in keys:
        patient_to_seqs[extract_patient_id(k)].append(k)

    print("=" * 100)
    print(f"PATIENT-LEVEL DATASET SUMMARY (Patients: {len(patient_to_seqs)} | Sequences >= {MIN_FRAMES}f: {len(keys)})")
    print("=" * 100)
    print(
        f"{'PID':>4} {'Seqs':>5} | {'Sev0':>4} {'Sev1':>4} {'Sev2':>4} {'Sev3':>4} | "
        + " ".join(f"{s[:8]:>8}" for s in STRATA)
    )
    print("-" * 100)
    for p in sorted(patient_to_seqs):
        ks = patient_to_seqs[p]
        sev_c = Counter(key_to_sev.get(normalize_clip_key(k), 0) for k in ks)
        str_c = Counter(key_to_stratum.get(normalize_clip_key(k), "Steady_Mobile") for k in ks)
        print(
            f"{p:>4} {len(ks):>5} | "
            + " ".join(f"{sev_c.get(c, 0):>4}" for c in range(4))
            + " | "
            + " ".join(f"{str_c.get(s, 0):>8}" for s in STRATA)
        )
    print("=" * 100 + "\n")


def simulate_split_candidates(keys, key_to_stratum, key_to_sev, seed=42):
    """Prints, for each candidate (eval, test) size, the sequences per class and the rare strata per split."""
    print("=" * 100)
    print("SPLIT CANDIDATES (sequences per severity class | rare strata sequences)")
    print("=" * 100)
    for eval_split, test_split in SPLIT_CANDIDATES:
        with contextlib.redirect_stdout(io.StringIO()):
            split_keys, stats = compute_patient_stratified_splits(
                keys,
                key_to_stratum,
                key_to_sev,
                eval_split=eval_split,
                test_split=test_split,
                seed=seed,
                eval_shared_severities=SHARED_EVAL_SEVERITIES,
            )
        print(f"\n eval={eval_split:.2f} test={test_split:.2f} (train={1 - eval_split - test_split:.2f})")
        for s_name in ["train", "eval", "test"]:
            ks = split_keys[s_name]
            sev_c = Counter(key_to_sev.get(normalize_clip_key(k), 0) for k in ks)
            str_c = Counter(key_to_stratum.get(normalize_clip_key(k), "Steady_Mobile") for k in ks)
            sev_str = " ".join(f"{sev_c.get(c, 0):>4}" for c in range(4))
            rare_str = " ".join(f"{s[:8]}={str_c.get(s, 0):<3}" for s in STRATA[1:])
            print(
                f"  {s_name.upper():<5} | {len(stats[s_name]['patients']):>2} pts {len(ks):>5} seqs | sev {sev_str} | "
                f"{rare_str}"
            )
            print(f"        patients: {', '.join(stats[s_name]['patients'])}")
    print()


def verify_dataset_splits(cfg, key_to_sev):
    """Instantiates the real datasets for each generation mode and checks cross-split patient leakage."""
    print("=" * 100)
    print(
        f"DATASET LEAKAGE CHECK (eval_split={cfg['training'].get('eval_split')}, "
        f"test_split={cfg['training'].get('test_split')})"
    )
    print("=" * 100)
    for gen_mode in ["ar_rollout", "one_shot"]:
        mode_cfg = copy.deepcopy(cfg)
        mode_cfg["model"]["generation_mode"] = gen_mode
        mode_cfg["data"]["normalize"] = mode_cfg["data"]["normalize_pose"] = mode_cfg["data"]["normalize_trans"] = False

        split_keys = {}
        with contextlib.redirect_stdout(io.StringIO()):
            for mode in ["train", "eval", "test"]:
                ds = BaseSMPLDataset(mode_cfg, mode=mode)
                split_keys[mode] = list(ds.valid_keys)
                if mode == "train":
                    train_strata_file = Path(ds.strata_labels_path).name

        # Strict check; the only allowed eval/test overlap is the declared shared-severity test sequences
        shared_sevs = tuple(cfg["training"].get("eval_shared_test_severities", []))
        overlap = set(split_keys["eval"]) & set(split_keys["test"])
        expected_overlap = {k for k in split_keys["test"] if key_to_sev.get(normalize_clip_key(k), 0) in shared_sevs}
        assert overlap == expected_overlap, "Eval/test overlap differs from the declared shared severities"
        verify_no_patient_leakage(
            {
                "train": split_keys["train"],
                "eval": [k for k in split_keys["eval"] if k not in overlap],
                "test": split_keys["test"],
            }
        )
        assert not ({extract_patient_id(k) for k in overlap} & {extract_patient_id(k) for k in split_keys["train"]})

        pids = {m: sorted({extract_patient_id(k) for k in ks}) for m, ks in split_keys.items()}
        print(
            f" [{gen_mode}] train strata labels: {train_strata_file} -> no patient leakage "
            f"({len(overlap)} shared severity-{list(shared_sevs)} test sequences in eval)"
        )
        for m in ["train", "eval", "test"]:
            sev_c = Counter(key_to_sev.get(normalize_clip_key(k), 0) for k in split_keys[m])
            sev_str = " ".join(f"{sev_c.get(c, 0):>4}" for c in range(4))
            print(
                f"   {m.upper():<5} {len(pids[m]):>2} patients / {len(split_keys[m]):>5} seqs | sev {sev_str} | "
                f"{', '.join(pids[m])}"
            )
    print()


def main():
    """Prints the patient table, simulates the split candidates and verifies the real splits of a config."""
    config_path = sys.argv[1] if len(sys.argv) > 1 else "thesis/configs/spatiotemporal_3d.yaml"
    keys, key_to_stratum, key_to_sev = load_metadata()

    print_patient_table(keys, key_to_stratum, key_to_sev)
    simulate_split_candidates(keys, key_to_stratum, key_to_sev)
    verify_dataset_splits(load_config(config_path), key_to_sev)


if __name__ == "__main__":
    main()
