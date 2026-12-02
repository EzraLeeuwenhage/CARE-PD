"""Patient-exclusive train / eval / test split with walking-strata and severity coverage, and its leakage checks."""

from __future__ import annotations

import random
from collections import defaultdict

from thesis.src.walking_strata import STRATA


def extract_patient_id(key: str) -> str:
    """Extracts base patient ID prefix from trial key (e.g. '037__037-16-001545' -> '037')."""
    k = key.split("_down")[0] if "_down" in key else key
    k = k.replace("generated_walk_", "").replace("_trans", "")
    if "__" in k:
        return k.split("__")[0]
    return k.split("-")[0]


def normalize_clip_key(key: str) -> str:
    """Normalizes trial key string for consistent metadata dictionary lookups."""
    base = key.split("_down")[0] if "_down" in key else key
    base = base.replace("generated_walk_", "").replace("_trans", "")
    return base


def share_severity_sequences_with_eval(
    split_keys: dict[str, list[str]],
    key_to_severity: dict[str, int],
    severities: tuple[int, ...],
) -> dict[str, list[str]]:
    """Copies test sequences of the given severity classes into eval (the only allowed eval/test overlap).

    Intended for classes held by too few patients to split (class 3), which are excluded from checkpoint
    selection and only monitored on eval. Train stays fully disjoint from eval/test.
    """
    shared = [k for k in split_keys["test"] if key_to_severity.get(normalize_clip_key(k), 0) in severities]
    shared_set = set(shared)
    split_keys = {**split_keys, "eval": sorted(set(split_keys["eval"]) | shared_set)}

    train_pids = {extract_patient_id(k) for k in split_keys["train"]}
    leaked = {extract_patient_id(k) for k in split_keys["eval"]} & train_pids
    if leaked:
        raise RuntimeError(f"[DataLoader] Patient leakage between 'train' and 'eval': {sorted(leaked)}")
    overlap = set(split_keys["eval"]) & set(split_keys["test"])
    if overlap != shared_set:
        raise RuntimeError("[DataLoader] Eval/test overlap contains sequences outside the declared shared severities.")
    return split_keys


def verify_no_patient_leakage(split_keys: dict[str, list[str]], expected_keys: list[str] | None = None) -> None:
    """Raises if any patient (or sequence) appears in more than one split, or if sequences were lost."""
    split_pids = {s: {extract_patient_id(k) for k in keys} for s, keys in split_keys.items()}
    names = list(split_keys.keys())
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            shared = split_pids[a] & split_pids[b]
            if shared:
                raise RuntimeError(f"[DataLoader] Patient leakage between '{a}' and '{b}': {sorted(shared)}")

    all_split_keys = [k for keys in split_keys.values() for k in keys]
    if len(all_split_keys) != len(set(all_split_keys)):
        raise RuntimeError("[DataLoader] Duplicate sequence keys across splits.")
    if expected_keys is not None and set(all_split_keys) != set(expected_keys):
        raise RuntimeError("[DataLoader] Split keys do not match the candidate pool.")


def compute_patient_stratified_splits(
    all_keys: list[str],
    key_to_stratum: dict[str, str],
    key_to_severity: dict[str, int],
    eval_split: float = 0.1,
    test_split: float = 0.2,
    seed: int = 42,
    eval_shared_severities: tuple[int, ...] = (),
) -> tuple[dict[str, list[str]], dict[str, dict]]:
    """Generates a zero-leakage, subject-exclusive dataset split ensuring walking strata and severity coverage.

    Coverage items (strata + severity classes) are assigned rarest-first in split priority order
    train -> test -> eval, so items held by only 2 patients (e.g. severity 3) land in train and test.
    `eval_shared_severities` additionally copies the test sequences of those classes into eval (see
    share_severity_sequences_with_eval); everything else stays patient-disjoint.
    """
    patient_to_keys = defaultdict(list)
    patient_strata = defaultdict(set)
    patient_sevs = defaultdict(set)
    # Coverage items: walking strata and severity classes ("sev_<c>"), with per-patient sequence counts
    patient_item_counts = defaultdict(lambda: defaultdict(int))

    for k in all_keys:
        pid = extract_patient_id(k)
        base_k = normalize_clip_key(k)
        stratum = key_to_stratum.get(base_k, "Steady_Mobile")
        sev = key_to_severity.get(base_k, 0)

        patient_to_keys[pid].append(k)
        patient_strata[pid].add(stratum)
        patient_sevs[pid].add(sev)
        patient_item_counts[pid][stratum] += 1
        patient_item_counts[pid][f"sev_{sev}"] += 1

    patient_items = {p: set(c.keys()) for p, c in patient_item_counts.items()}

    all_patients = sorted(patient_to_keys.keys())
    total_seqs = len(all_keys)

    # Edge-case guard: Single patient runs (e.g. overfit diagnostic)
    if len(all_patients) < 3:
        print(f"\n[DataLoader Notice] Single patient run detected ({all_patients}). Fallback to sequence slicing.")
        n_test = max(1, int(total_seqs * test_split)) if total_seqs >= 3 else 0
        n_eval = max(1, int(total_seqs * eval_split)) if total_seqs >= 2 else 0
        train_end = max(0, total_seqs - n_eval - n_test)
        eval_end = total_seqs - n_test
        return {
            "train": all_keys[:train_end],
            "eval": all_keys[train_end:eval_end],
            "test": all_keys[eval_end:],
        }, {}

    target_counts = {
        "eval": max(1, int(total_seqs * eval_split)),
        "test": max(1, int(total_seqs * test_split)),
        "train": total_seqs - int(total_seqs * eval_split) - int(total_seqs * test_split),
    }

    # Count patients per coverage item to order rarity
    item_patient_counts = defaultdict(int)
    for i_set in patient_items.values():
        for item in i_set:
            item_patient_counts[item] += 1

    sorted_items = sorted(item_patient_counts.keys(), key=lambda i: (item_patient_counts[i], i))

    split_patients = {"train": set(), "eval": set(), "test": set()}
    split_seq_counts = {"train": 0, "eval": 0, "test": 0}
    split_strata_covered = {"train": set(), "eval": set(), "test": set()}
    split_items_covered = {"train": set(), "eval": set(), "test": set()}
    assigned_patients = set()
    # Test before eval: when an item is held by only 2 patients, the final test set gets the second one
    active_splits = ["train"] + [s for s in ["test", "eval"] if target_counts[s] > 0]

    # Guaranteed Strata + Severity Coverage
    for item in sorted_items:
        for split_name in active_splits:
            if item in split_items_covered[split_name]:
                continue

            candidates = [p for p in all_patients if p not in assigned_patients and item in patient_items[p]]
            if not candidates:
                continue

            def candidate_score(p, split_name=split_name, item=item):
                new_items_cnt = len(patient_items[p] - split_items_covered[split_name])
                item_seqs = patient_item_counts[p][item]
                budget_penalty = -abs(
                    (split_seq_counts[split_name] + len(patient_to_keys[p])) - target_counts[split_name]
                )
                return (new_items_cnt, item_seqs, budget_penalty)

            candidates.sort(key=lambda p: (candidate_score(p), p), reverse=True)
            chosen = candidates[0]

            split_patients[split_name].add(chosen)
            assigned_patients.add(chosen)
            split_seq_counts[split_name] += len(patient_to_keys[chosen])
            split_strata_covered[split_name].update(patient_strata[chosen])
            split_items_covered[split_name].update(patient_items[chosen])

    # Budget Filling with Remaining Patients
    rng = random.Random(seed)
    remaining_patients = [p for p in all_patients if p not in assigned_patients]
    rng.shuffle(remaining_patients)

    for p in remaining_patients:
        p_seqs = len(patient_to_keys[p])
        deficits = {s: target_counts[s] - split_seq_counts[s] for s in ["eval", "test"]}
        # Only assign if it brings the split closer to its target (avoids overshooting by a whole patient)
        eligible = [s for s in ["eval", "test"] if deficits[s] > 0 and deficits[s] * 2 >= p_seqs]

        if eligible:
            best_split = max(eligible, key=lambda s: deficits[s])
            split_patients[best_split].add(p)
            split_seq_counts[best_split] += p_seqs
            split_strata_covered[best_split].update(patient_strata[p])
        else:
            split_patients["train"].add(p)
            split_seq_counts["train"] += p_seqs
            split_strata_covered["train"].update(patient_strata[p])

        assigned_patients.add(p)

    split_keys = {
        "train": [k for p in sorted(split_patients["train"]) for k in sorted(patient_to_keys[p])],
        "eval": [k for p in sorted(split_patients["eval"]) for k in sorted(patient_to_keys[p])],
        "test": [k for p in sorted(split_patients["test"]) for k in sorted(patient_to_keys[p])],
    }

    verify_no_patient_leakage(split_keys, expected_keys=all_keys)

    n_shared = 0
    if eval_shared_severities:
        split_keys = share_severity_sequences_with_eval(split_keys, key_to_severity, tuple(eval_shared_severities))
        n_shared = len(set(split_keys["eval"]) & set(split_keys["test"]))

    split_sevs = {
        s: sorted({key_to_severity.get(normalize_clip_key(k), 0) for k in split_keys[s]})
        for s in ["train", "eval", "test"]
    }
    # Patients that are in eval only through shared test sequences (their other sequences stay in test)
    split_strata = {
        s: sorted({key_to_stratum.get(normalize_clip_key(k), "Steady_Mobile") for k in split_keys[s]})
        for s in ["train", "eval", "test"]
    }
    shared_pids = sorted({extract_patient_id(k) for k in split_keys["eval"]} - split_patients["eval"])
    stats = {
        split_name: {
            "patients": sorted(split_patients[split_name]),
            "shared_patients": shared_pids if split_name == "eval" else [],
            "num_seqs": len(split_keys[split_name]),
            "strata_covered": split_strata[split_name],
            "severities_covered": split_sevs[split_name],
        }
        for split_name in ["train", "eval", "test"]
    }

    # High-level overview table
    strata_header = f"Strata (of {len(STRATA)})"
    print("\n" + "=" * 104)
    print(f"ZERO-LEAKAGE SUBJECT-EXCLUSIVE DATASET SPLIT (Patients: {len(all_patients)} | Sequences: {total_seqs:,})")
    print("=" * 104)
    print(
        f"{'Split':<6} | {'Patients':<9} | {'Sequences (Pct)':<17} | {strata_header:<14} | {'Sev Classes':<13} | "
        f"{'Patient IDs'}"
    )
    print("-" * 104)
    for s_name in ["train", "eval", "test"]:
        p_list = stats[s_name]["patients"]
        shared_list = stats[s_name]["shared_patients"]
        # '+N*' / 'ID*' mark patients present in eval only via shared test sequences (see footnote)
        p_cnt = f"{len(p_list)} (+{len(shared_list)}*)" if shared_list else str(len(p_list))
        s_cnt = stats[s_name]["num_seqs"]
        pct = (s_cnt / max(total_seqs, 1)) * 100
        strata_cnt = len(stats[s_name]["strata_covered"])
        sev_str = ",".join(str(c) for c in stats[s_name]["severities_covered"])
        id_list = p_list + [f"{p}*" for p in shared_list]
        p_str = ", ".join(id_list[:6]) + ("..." if len(id_list) > 6 else "")
        print(
            f"{s_name.upper():<6} | {p_cnt:<9} | {s_cnt:>5} ({pct:>5.1f}%)   | "
            f"{strata_cnt:<2} / {len(STRATA)} present  | {sev_str:<13} | {p_str}"
        )
    print("=" * 104)
    if n_shared:
        print(
            f"  * Patient leakage check passed: train is disjoint from eval/test. '*' marks test patients whose "
            f"{n_shared} severity-{list(eval_shared_severities)} sequences are also in eval (monitoring only, not used "
            f"for checkpoint selection); their other sequences are test-only.\n"
        )
    else:
        print("  * Patient leakage check passed: train / eval / test patient sets are disjoint.\n")

    return split_keys, stats
