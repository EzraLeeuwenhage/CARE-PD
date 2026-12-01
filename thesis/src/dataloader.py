from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from thesis.src.walking_strata import STRATA, check_label_file, classify_training_window


_RAW_DATA_CACHE: dict[str, dict[str, np.ndarray]] = {}
_SPLIT_CACHE: dict[tuple, tuple[dict[str, list[str]], dict[str, dict]]] = {}
_CHECKED_LABEL_FILES: set[str] = set()


def walking_strata_label_path(cfg) -> Path:
    """Label file of the evaluated windows (walking_strata_labels_<max_sequence_len>f.json next to the configured
    path). Fails loudly instead of falling back to another file."""
    configured = Path(cfg['data'].get('walking_strata_labels_path', 'thesis/data/metadata/walking_strata_labels.json'))
    path = configured.parent / f"walking_strata_labels_{cfg['windowing']['max_sequence_len']}f.json"
    if not path.exists():
        raise FileNotFoundError(f"Walking strata labels not found: {path}. Create them: python -m thesis.src.walking_strata")
    return path


def extract_patient_id(key: str) -> str:
    """Extracts base patient ID prefix from trial key (e.g. '037__037-16-001545' -> '037')."""
    k = key.split('_down')[0] if '_down' in key else key
    k = k.replace('generated_walk_', '').replace('_trans', '')
    if '__' in k:
        return k.split('__')[0]
    return k.split('-')[0]


def normalize_clip_key(key: str) -> str:
    """Normalizes trial key string for consistent metadata dictionary lookups."""
    base = key.split('_down')[0] if '_down' in key else key
    base = base.replace('generated_walk_', '').replace('_trans', '')
    return base


def load_cached_raw_data(smpl_path: str | Path) -> dict[str, np.ndarray]:
    """Loads and caches raw NPZ dictionary to avoid multiple heavy disk reads."""
    path_str = str(smpl_path)
    if path_str not in _RAW_DATA_CACHE:
        with np.load(path_str, allow_pickle=True) as npz:
            _RAW_DATA_CACHE[path_str] = {k: np.array(v) for k, v in npz.items()}
    return _RAW_DATA_CACHE[path_str]


class MotionNormalizer:
    """Handles bidirectional Z-score normalization for poses and translations/velocities."""

    def __init__(self, stats: dict[str, np.ndarray]):
        self.pose_mean = stats["pose_mean"]
        self.pose_std = np.clip(stats["pose_std"], a_min=1e-5, a_max=None)
        self.trans_mean = stats["trans_mean"]
        self.trans_std = np.clip(stats["trans_std"], a_min=1e-5, a_max=None)

    @classmethod
    def from_sequences(cls, poses: list[np.ndarray], trans_features: list[np.ndarray]) -> MotionNormalizer:
        cat_poses = np.concatenate(poses, axis=0)
        cat_trans = np.concatenate(trans_features, axis=0)
        return cls({
            "pose_mean": np.mean(cat_poses, axis=0, keepdims=True),
            "pose_std": np.std(cat_poses, axis=0, keepdims=True),
            "trans_mean": np.mean(cat_trans, axis=0, keepdims=True),
            "trans_std": np.std(cat_trans, axis=0, keepdims=True),
        })

    def normalize_pose(self, pose: torch.Tensor | np.ndarray) -> torch.Tensor | np.ndarray:
        if isinstance(pose, torch.Tensor):
            mean = torch.as_tensor(self.pose_mean, dtype=pose.dtype, device=pose.device)
            std = torch.as_tensor(self.pose_std, dtype=pose.dtype, device=pose.device)
            return (pose - mean) / std
        return (pose - self.pose_mean) / self.pose_std

    def denormalize_pose(self, pose: torch.Tensor | np.ndarray) -> torch.Tensor | np.ndarray:
        if isinstance(pose, torch.Tensor):
            mean = torch.as_tensor(self.pose_mean, dtype=pose.dtype, device=pose.device)
            std = torch.as_tensor(self.pose_std, dtype=pose.dtype, device=pose.device)
            return (pose * std) + mean
        return (pose * self.pose_std) + self.pose_mean

    def normalize_trans(self, trans: torch.Tensor | np.ndarray) -> torch.Tensor | np.ndarray:
        if isinstance(trans, torch.Tensor):
            mean = torch.as_tensor(self.trans_mean, dtype=trans.dtype, device=trans.device)
            std = torch.as_tensor(self.trans_std, dtype=trans.dtype, device=trans.device)
            return (trans - mean) / std
        return (trans - self.trans_mean) / self.trans_std

    def denormalize_trans(self, trans: torch.Tensor | np.ndarray) -> torch.Tensor | np.ndarray:
        if isinstance(trans, torch.Tensor):
            mean = torch.as_tensor(self.trans_mean, dtype=trans.dtype, device=trans.device)
            std = torch.as_tensor(self.trans_std, dtype=trans.dtype, device=trans.device)
            return (trans * std) + mean
        return (trans * self.trans_std) + self.trans_mean


def share_severity_sequences_with_eval(
    split_keys: dict[str, list[str]],
    key_to_severity: dict[str, int],
    severities: tuple[int, ...],
) -> dict[str, list[str]]:
    """Copies test sequences of the given severity classes into eval (the only allowed eval/test overlap).

    Intended for classes held by too few patients to split (class 3), which are excluded from checkpoint
    selection and only monitored on eval. Train stays fully disjoint from eval/test.
    """
    shared = [k for k in split_keys['test'] if key_to_severity.get(normalize_clip_key(k), 0) in severities]
    shared_set = set(shared)
    split_keys = {**split_keys, 'eval': sorted(set(split_keys['eval']) | shared_set)}

    train_pids = {extract_patient_id(k) for k in split_keys['train']}
    leaked = {extract_patient_id(k) for k in split_keys['eval']} & train_pids
    if leaked:
        raise RuntimeError(f"[DataLoader] Patient leakage between 'train' and 'eval': {sorted(leaked)}")
    overlap = set(split_keys['eval']) & set(split_keys['test'])
    if overlap != shared_set:
        raise RuntimeError("[DataLoader] Eval/test overlap contains sequences outside the declared shared severities.")
    return split_keys


def verify_no_patient_leakage(split_keys: dict[str, list[str]], expected_keys: list[str] | None = None) -> None:
    """Raises if any patient (or sequence) appears in more than one split, or if sequences were lost."""
    split_pids = {s: {extract_patient_id(k) for k in keys} for s, keys in split_keys.items()}
    names = list(split_keys.keys())
    for i, a in enumerate(names):
        for b in names[i + 1:]:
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
            'train': all_keys[:train_end],
            'eval': all_keys[train_end:eval_end],
            'test': all_keys[eval_end:],
        }, {}

    target_counts = {
        'eval': max(1, int(total_seqs * eval_split)),
        'test': max(1, int(total_seqs * test_split)),
        'train': total_seqs - int(total_seqs * eval_split) - int(total_seqs * test_split),
    }

    # Count patients per coverage item to order rarity
    item_patient_counts = defaultdict(int)
    for pid, i_set in patient_items.items():
        for item in i_set:
            item_patient_counts[item] += 1

    sorted_items = sorted(item_patient_counts.keys(), key=lambda i: (item_patient_counts[i], i))

    split_patients = {'train': set(), 'eval': set(), 'test': set()}
    split_seq_counts = {'train': 0, 'eval': 0, 'test': 0}
    split_strata_covered = {'train': set(), 'eval': set(), 'test': set()}
    split_items_covered = {'train': set(), 'eval': set(), 'test': set()}
    assigned_patients = set()
    # Test before eval: when an item is held by only 2 patients, the final test set gets the second one
    active_splits = ['train'] + [s for s in ['test', 'eval'] if target_counts[s] > 0]

    # Guaranteed Strata + Severity Coverage
    for item in sorted_items:
        for split_name in active_splits:
            if item in split_items_covered[split_name]:
                continue

            candidates = [p for p in all_patients if p not in assigned_patients and item in patient_items[p]]
            if not candidates:
                continue

            def candidate_score(p):
                new_items_cnt = len(patient_items[p] - split_items_covered[split_name])
                item_seqs = patient_item_counts[p][item]
                budget_penalty = -abs((split_seq_counts[split_name] + len(patient_to_keys[p])) - target_counts[split_name])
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
        deficits = {s: target_counts[s] - split_seq_counts[s] for s in ['eval', 'test']}
        # Only assign if it brings the split closer to its target (avoids overshooting by a whole patient)
        eligible = [s for s in ['eval', 'test'] if deficits[s] > 0 and deficits[s] * 2 >= p_seqs]

        if eligible:
            best_split = max(eligible, key=lambda s: deficits[s])
            split_patients[best_split].add(p)
            split_seq_counts[best_split] += p_seqs
            split_strata_covered[best_split].update(patient_strata[p])
        else:
            split_patients['train'].add(p)
            split_seq_counts['train'] += p_seqs
            split_strata_covered['train'].update(patient_strata[p])

        assigned_patients.add(p)

    split_keys = {
        'train': [k for p in sorted(split_patients['train']) for k in sorted(patient_to_keys[p])],
        'eval': [k for p in sorted(split_patients['eval']) for k in sorted(patient_to_keys[p])],
        'test': [k for p in sorted(split_patients['test']) for k in sorted(patient_to_keys[p])],
    }

    verify_no_patient_leakage(split_keys, expected_keys=all_keys)

    n_shared = 0
    if eval_shared_severities:
        split_keys = share_severity_sequences_with_eval(split_keys, key_to_severity, tuple(eval_shared_severities))
        n_shared = len(set(split_keys['eval']) & set(split_keys['test']))

    split_sevs = {
        s: sorted({key_to_severity.get(normalize_clip_key(k), 0) for k in split_keys[s]})
        for s in ['train', 'eval', 'test']
    }
    # Patients that are in eval only through shared test sequences (their other sequences stay in test)
    split_strata = {
        s: sorted({key_to_stratum.get(normalize_clip_key(k), "Steady_Mobile") for k in split_keys[s]})
        for s in ['train', 'eval', 'test']
    }
    shared_pids = sorted({extract_patient_id(k) for k in split_keys['eval']} - split_patients['eval'])
    stats = {
        split_name: {
            "patients": sorted(split_patients[split_name]),
            "shared_patients": shared_pids if split_name == 'eval' else [],
            "num_seqs": len(split_keys[split_name]),
            "strata_covered": split_strata[split_name],
            "severities_covered": split_sevs[split_name],
        }
        for split_name in ['train', 'eval', 'test']
    }

    # High-level overview table
    print("\n" + "=" * 104)
    print(f"ZERO-LEAKAGE SUBJECT-EXCLUSIVE DATASET SPLIT (Patients: {len(all_patients)} | Sequences: {total_seqs:,})")
    print("=" * 104)
    print(f"{'Split':<6} | {'Patients':<9} | {'Sequences (Pct)':<17} | {'Strata (of 6)':<14} | {'Sev Classes':<13} | {'Patient IDs'}")
    print("-" * 104)
    for s_name in ['train', 'eval', 'test']:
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
        print(f"{s_name.upper():<6} | {p_cnt:<9} | {s_cnt:>5} ({pct:>5.1f}%)   | {strata_cnt:<2} / {len(STRATA)} present  | {sev_str:<13} | {p_str}")
    print("=" * 104)
    if n_shared:
        print(f"  * Patient leakage check passed: train is disjoint from eval/test. '*' marks test patients whose "
              f"{n_shared} severity-{list(eval_shared_severities)} sequences are also in eval (monitoring only, not used "
              f"for checkpoint selection); their other sequences are test-only.\n")
    else:
        print("  * Patient leakage check passed: train / eval / test patient sets are disjoint.\n")

    return split_keys, stats


class BaseSMPLDataset(Dataset):
    """Shared base dataset managing data loading, metadata resolution, and subject-exclusive splitting."""
    def __init__(self, cfg: dict, mode: str = 'train', normalizer: MotionNormalizer | None = None):
        super().__init__()
        self.mode = mode
        self.cfg = cfg

        self.max_sequence_len = self.cfg['windowing']['max_sequence_len']
        self.window_size = self.cfg['windowing']['total_window_size']
        self.window_length = self.window_size   # frames of one training sample (FullSequenceSMPLDataset: max_len)
        self.prefix_length = self.cfg['windowing']['prefix_length']
        self.step_size = self.cfg['windowing']['step_size']
        self.min_z_travel = self.cfg['windowing'].get('min_z_travel', 0.5)
        self.filter_z_travel = self.cfg['windowing'].get('filter_z_travel', False)
        self.strata_oversampling = self.cfg['training'].get('strata_oversampling', True)
        # Copies per Strictly_Stationary training window (only used when strata_oversampling is on)
        self.stationary_oversample_factor = int(self.cfg['training'].get('stationary_oversample_factor', 5))

        self.root_representation = self.cfg['data'].get('root_representation', 'absolute')
        default_norm = self.cfg['data'].get('normalize', False)
        self.normalize_pose = self.cfg['data'].get('normalize_pose', default_norm)
        self.normalize_trans = self.cfg['data'].get('normalize_trans', default_norm)
        self.normalize = self.normalize_pose or self.normalize_trans
        self.normalizer = normalizer

        eval_split = self.cfg['training'].get('eval_split', 0.1)
        test_split = self.cfg['training'].get('test_split', 0.2)
        split_seed = self.cfg['training'].get('split_seed', 42)
        eval_shared_severities = tuple(self.cfg['training'].get('eval_shared_test_severities', []))

        smpl_path = self.cfg['data']['smpl_path']
        raw_data = load_cached_raw_data(smpl_path)

        self.pose_data = {}
        self.trans_data = {}
        for key, tensor in raw_data.items():
            if not key.endswith('_trans'):
                self.pose_data[key] = tensor
                trans_key = f"{key}_trans"
                if trans_key in raw_data:
                    self.trans_data[key] = raw_data[trans_key]
                else:
                    raise KeyError(f"Missing paired translation data for pose sequence: '{key}'")

        self.trans_feature_data = {}
        for key, trans in self.trans_data.items():
            if self.root_representation == 'velocity':
                vel = np.zeros_like(trans)
                vel[1:] = trans[1:] - trans[:-1]
                self.trans_feature_data[key] = vel
            else:
                self.trans_feature_data[key] = trans

        patient_prefix = self.cfg['data'].get('patient_prefix')
        if not patient_prefix or str(patient_prefix).lower() == 'all':
            all_keys = list(self.pose_data.keys())
        else:
            search_str = f"{patient_prefix}__"
            all_keys = [k for k in self.pose_data.keys() if k.startswith(search_str)]

        if not all_keys:
            raise ValueError(f"No sequences found for prefix: {patient_prefix}")

        with open(self.cfg['data']['severity_labels_path'], "r") as f:
            metadata = json.load(f)
            self.key_to_severity = metadata.get("key_to_severity", metadata)

        # Walking strata of the evaluated window (first 200 frames) of every recording, from thesis.src.walking_strata.
        # Used for the split (all modes), eval and test. Training windows get their own label (window_stratum).
        strata_labels_path = walking_strata_label_path(self.cfg)
        self.strata_labels_path = str(strata_labels_path)
        with open(strata_labels_path, "r") as f:
            self.key_to_stratum = json.load(f)
        if str(strata_labels_path) not in _CHECKED_LABEL_FILES:   # the file must match the rule (once per process)
            check_label_file(self.key_to_stratum, {normalize_clip_key(k): v for k, v in self.trans_data.items()},
                             self.min_z_travel)
            _CHECKED_LABEL_FILES.add(str(strata_labels_path))
        split_strata_path = strata_labels_path
        split_key_to_stratum = self.key_to_stratum
        self._window_strata = {}

        valid_pool_keys, self.discarded_keys, self.discarded_no_travel = self._filter_valid_sequences(all_keys)

        cache_key = (str(smpl_path), str(split_strata_path), eval_split, test_split, split_seed,
                     eval_shared_severities, tuple(sorted(valid_pool_keys)))
        if cache_key not in _SPLIT_CACHE:
            _SPLIT_CACHE[cache_key] = compute_patient_stratified_splits(
                all_keys=valid_pool_keys,
                key_to_stratum=split_key_to_stratum,
                key_to_severity=self.key_to_severity,
                eval_split=eval_split,
                test_split=test_split,
                seed=split_seed,
                eval_shared_severities=eval_shared_severities,
            )

        splits_dict, self.split_stats = _SPLIT_CACHE[cache_key]
        if mode == 'all':
            self.valid_keys = valid_pool_keys
        else:
            self.valid_keys = splits_dict[mode]

        normalize_needed = (self.normalize_pose or self.normalize_trans)
        if normalize_needed and self.normalizer is None:
            train_keys = splits_dict['train']
            self.normalizer = MotionNormalizer.from_sequences(
                [self.pose_data[k] for k in train_keys],
                [self.trans_feature_data[k] for k in train_keys],
            )

    def _filter_valid_sequences(self, all_keys: list[str]) -> tuple[list[str], list[str], list[str]]:
        """Pre-filters candidate pool to sequences yielding valid motion canvases."""
        valid_seq_keys, discarded_short, discarded_no_travel = [], [], []
        for key in all_keys:
            num_frames = self.pose_data[key].shape[0]
            if num_frames < self.window_size:
                discarded_short.append(key)
                continue

            if self.filter_z_travel:
                start_z = self.trans_data[key][0, 2]
                end_z = self.trans_data[key][-1, 2]
                if abs(end_z - start_z) < self.min_z_travel:
                    discarded_no_travel.append(key)
                    continue

            valid_seq_keys.append(key)
        return valid_seq_keys, discarded_short, discarded_no_travel

    def window_stratum(self, key: str, start_idx: int, length: int) -> str:
        """Stratum of a training window on exactly its own frames; eval/test use the label of the evaluated window."""
        if self.mode != 'train':
            return self.key_to_stratum[normalize_clip_key(key)]
        length = min(length, self.trans_data[key].shape[0] - start_idx)
        item = (key, start_idx, length)
        if item not in self._window_strata:
            self._window_strata[item] = classify_training_window(
                self.trans_data[key][start_idx:start_idx + length], self.min_z_travel)
        return self._window_strata[item]

    def get_severity(self, idx: int) -> int:
        key = self.window_indices[idx][0]
        base_key = normalize_clip_key(key)
        return self.key_to_severity.get(base_key, 0)

    def _print_split_summary(self, chunk_counts: dict[int, int], total_chunks: int, total_inspected: int):
        pids = sorted({extract_patient_id(k) for k in self.valid_keys})
        sev_seq_counts = defaultdict(int)
        strata_seq_counts = defaultdict(int)

        for k in self.valid_keys:
            base_k = normalize_clip_key(k)
            sev = self.key_to_severity.get(base_k, 0)
            stratum = self.key_to_stratum.get(base_k, "Steady_Mobile")
            sev_seq_counts[sev] += 1
            strata_seq_counts[stratum] += 1

        dataset_type = "Windowed Chunks" if isinstance(self, SMPLDataset) else "Full Sequences / Padded"
        strata_file_name = Path(getattr(self, 'strata_labels_path', 'default')).name
        total_unique_seqs = max(len(self.valid_keys), 1)

        # Track final oversampled counts per severity and per stratum
        sample_strata_counts = defaultdict(int)
        sample_sev_counts = defaultdict(int)
        if hasattr(self, 'window_indices') and self.window_indices:
            for item in self.window_indices:
                base_k = normalize_clip_key(item[0])
                st = self.window_stratum(item[0], item[1], self.window_length)
                sev = self.key_to_severity.get(base_k, 0)
                sample_strata_counts[st] += 1
                sample_sev_counts[sev] += 1

        has_oversampling = (self.mode == 'train' and total_chunks != total_unique_seqs)

        print("\n" + "=" * 80)
        print(f"{self.mode.upper()} SET ({dataset_type})")
        print(f" Patients: {len(pids):<3} | Unique Seqs: {total_unique_seqs:<5} | Samples/Epoch: {total_chunks:<5} | Metadata: {strata_file_name}")
        print(f" Representation: {self.root_representation.upper()} | Normalized Pose: {self.normalize_pose} | Normalized Trans: {self.normalize_trans}")
        print("=" * 80)

        # severity classes
        print(" SEVERITY CLASSES:")
        if has_oversampling:
            print(f" {'Severity':<10} | {'Raw Sequences':<20} | {'Training Samples/Epoch':<24} | {'Factor'}")
            print(" " + "-" * 72)
            for sev in [0, 1, 2, 3]:
                raw_c = sev_seq_counts.get(sev, 0)
                raw_pct = (raw_c / total_unique_seqs) * 100
                smp_c = sample_sev_counts.get(sev, 0)
                smp_pct = (smp_c / max(total_chunks, 1)) * 100
                mult = (smp_c / raw_c) if raw_c > 0 else 0.0
                print(f"  Class {sev:<4} | {raw_c:>5} seqs ({raw_pct:>5.1f}%)   | {smp_c:>6} samples ({smp_pct:>5.1f}%)    |  {mult:>4.1f}x")
        else:
            print(f" {'Severity':<10} | {'Unique Sequences':<24}")
            print(" " + "-" * 42)
            for sev in [0, 1, 2, 3]:
                raw_c = sev_seq_counts.get(sev, 0)
                raw_pct = (raw_c / total_unique_seqs) * 100
                print(f"  Class {sev:<4} | {raw_c:>5} seqs ({raw_pct:>5.1f}%)")

        print("-" * 80)

        # walking strata (raw: evaluated window of each recording; samples: each training window on its own frames)
        all_strata = STRATA

        print(" WALKING STRATA:")
        if has_oversampling:
            print(f" {'Walking Stratum':<22} | {'Recordings (first 200f)':<20} | {'Training windows/Epoch':<24} | {'Ratio'}")
            print(" " + "-" * 78)
            for s_name in all_strata:
                raw_c = strata_seq_counts.get(s_name, 0)
                raw_pct = (raw_c / total_unique_seqs) * 100
                smp_c = sample_strata_counts.get(s_name, 0)
                smp_pct = (smp_c / max(total_chunks, 1)) * 100
                mult = (smp_c / raw_c) if raw_c > 0 else 0.0
                print(f"  * {s_name:<20}: {raw_c:>4} seqs ({raw_pct:>5.1f}%)   | {smp_c:>5} samples ({smp_pct:>5.1f}%)     |  {mult:>4.1f}x")
        else:
            print(f" {'Walking Stratum':<22} | {'Unique Sequences':<24}")
            print(" " + "-" * 50)
            for s_name in all_strata:
                raw_c = strata_seq_counts.get(s_name, 0)
                raw_pct = (raw_c / total_unique_seqs) * 100
                print(f"  * {s_name:<20}: {raw_c:>4} seqs ({raw_pct:>5.1f}%)")

        print("-" * 80)
        if self.discarded_no_travel:
            print(f"  * Excluded {len(self.discarded_no_travel)} sequence(s) from pool (Z-travel < {self.min_z_travel}m).")
        if self.discarded_keys:
            print(f"  * Discarded {len(self.discarded_keys)} short sequence(s) (< {self.window_size} frames).\n")
        else:
            print()


class SMPLDataset(BaseSMPLDataset):
    """Dataset for Autoregressive Windowed Flow (AR-WG) with sliding windows."""
    def __init__(self, cfg: dict, mode: str = 'train', normalizer: MotionNormalizer | None = None):
        super().__init__(cfg, mode=mode, normalizer=normalizer)

        self.window_indices = []
        total_chunks_inspected = 0
        chunk_counts = defaultdict(int)

        for key in self.valid_keys:
            num_frames = self.pose_data[key].shape[0]
            base_key = normalize_clip_key(key)
            sev = self.key_to_severity.get(base_key, 0)

            for start_idx in range(0, num_frames - self.window_size + 1, self.step_size):
                total_chunks_inspected += 1
                end_idx = start_idx + self.window_size

                start_z = self.trans_data[key][start_idx, 2]
                end_z = self.trans_data[key][end_idx - 1, 2]
                z_travel = abs(end_z - start_z)

                if not self.filter_z_travel or z_travel >= self.min_z_travel:
                    self.window_indices.append((key, start_idx))
                    chunk_counts[sev] += 1

        # Stratified oversampling during training to boost rare walking strata presence
        if self.mode == 'train' and self.strata_oversampling:
            STRATA_OVERSAMPLE_WEIGHTS_60F = {
                "Strictly_Stationary": self.stationary_oversample_factor,
                "Sustained_Shuffling": 4,
                "Mixed_Oscillation":   1,
                "Gait_Initiation":     1,
                "Steady_Mobile":       1,
            }

            expanded_indices = []
            for item in self.window_indices:
                key = item[0]
                base_k = normalize_clip_key(key)
                stratum = self.window_stratum(key, item[1], self.window_length)
                sev = self.key_to_severity.get(base_k, 0)

                mult = STRATA_OVERSAMPLE_WEIGHTS_60F.get(stratum, 1)

                # Extra gradient boost for scarce high-severity classes within Steady_Mobile
                if stratum == "Steady_Mobile":
                    if sev == 3:
                        mult = max(mult, 5)
                    elif sev == 2:
                        mult = max(mult, 2)

                for _ in range(mult):
                    expanded_indices.append(item)
                
                # Keep summary printout counts accurate
                if mult > 1:
                    chunk_counts[sev] += (mult - 1)
                    total_chunks_inspected += (mult - 1)

            self.window_indices = expanded_indices

        self._print_split_summary(chunk_counts, len(self.window_indices), total_chunks_inspected)

    def __len__(self) -> int:
        return len(self.window_indices)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor | str]:
        key, start_idx = self.window_indices[idx]
        end_idx = start_idx + self.window_size

        pose_window = self.pose_data[key][start_idx:end_idx]
        trans_window = self.trans_feature_data[key][start_idx:end_idx]

        if self.normalize_pose and self.normalizer is not None:
            pose_window = self.normalizer.normalize_pose(pose_window)
        if self.normalize_trans and self.normalizer is not None:
            trans_window = self.normalizer.normalize_trans(trans_window)

        cond_mask = np.zeros(self.window_size, dtype=bool)
        cond_mask[:self.prefix_length] = True
        pad_mask = np.zeros(self.window_size, dtype=bool)
        severity_score = self.get_severity(idx)

        return {
            "pose": torch.tensor(pose_window, dtype=torch.float32),
            "trans": torch.tensor(trans_window, dtype=torch.float32),
            "root_pos_0": torch.tensor(self.trans_data[key][start_idx], dtype=torch.float32),
            "pad_mask": torch.tensor(pad_mask, dtype=torch.bool),
            "cond_mask": torch.tensor(cond_mask, dtype=torch.bool),
            "seq_len": torch.tensor(self.window_size, dtype=torch.long),
            "severity": torch.tensor(severity_score, dtype=torch.long),
            "key": key
        }


class FullSequenceSMPLDataset(BaseSMPLDataset):
    """Dataset for One-Shot Padded Flow (OS-SG) and AR-WG Evaluation."""
    def __init__(self, cfg: dict, mode: str = 'train', normalizer: MotionNormalizer | None = None):
        super().__init__(cfg, mode=mode, normalizer=normalizer)
        self.max_len = cfg['windowing'].get('max_sequence_len', 200)
        self.window_length = self.max_len
        self.stride = cfg['windowing'].get('full_seq_step_size', self.max_len)

        self.window_indices = []
        chunk_counts = defaultdict(int)

        for key in self.valid_keys:
            num_frames = self.pose_data[key].shape[0]
            base_key = normalize_clip_key(key)
            sev = self.key_to_severity.get(base_key, 0)

            if self.mode == 'train' and num_frames > self.max_len:
                starts = list(range(0, num_frames - self.max_len + 1, self.stride))
                last_start = num_frames - self.max_len
                if starts[-1] != last_start:
                    starts.append(last_start)

                for start_idx in starts:
                    self.window_indices.append((key, start_idx))
                    chunk_counts[sev] += 1
            else:
                self.window_indices.append((key, 0))
                chunk_counts[sev] += 1

        if self.mode != 'train':
            self.window_indices.sort(key=lambda item: self.pose_data[item[0]].shape[0])

        # Stratified oversampling during training to boost rare walking strata presence
        if self.mode == 'train' and self.strata_oversampling:
            STRATA_OVERSAMPLE_WEIGHTS_200F = {
                "Strictly_Stationary": self.stationary_oversample_factor,
                "Sustained_Shuffling": 5,
                "Mixed_Oscillation":   1,
                "Gait_Initiation":     1,
                "Steady_Mobile":       1,
            }

            expanded_indices = []
            for item in self.window_indices:
                key = item[0]
                base_k = normalize_clip_key(key)
                stratum = self.window_stratum(key, item[1], self.window_length)
                sev = self.key_to_severity.get(base_k, 0)

                mult = STRATA_OVERSAMPLE_WEIGHTS_200F.get(stratum, 1)

                # Extra gradient boost for scarce high-severity classes within Steady_Mobile
                if stratum == "Steady_Mobile":
                    if sev == 3:
                        mult = max(mult, 5)
                    elif sev == 2:
                        mult = max(mult, 2)

                for _ in range(mult):
                    expanded_indices.append(item)
                
                # Keep summary printout counts accurate
                if mult > 1:
                    chunk_counts[sev] += (mult - 1)

            self.window_indices = expanded_indices

        self._print_split_summary(chunk_counts, len(self.window_indices), len(self.valid_keys))

    def __len__(self) -> int:
        return len(self.window_indices)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor | str]:
        key, start_idx = self.window_indices[idx]
        raw_pose = self.pose_data[key]
        raw_trans = self.trans_feature_data[key]

        pose = raw_pose[start_idx:start_idx + self.max_len]
        trans = raw_trans[start_idx:start_idx + self.max_len]
        T = pose.shape[0]
        pad_len = self.max_len - T

        if self.normalize_pose and self.normalizer is not None:
            pose = self.normalizer.normalize_pose(pose)
        if self.normalize_trans and self.normalizer is not None:
            trans = self.normalizer.normalize_trans(trans)

        if pad_len > 0:
            pose_pad = np.pad(pose, ((0, pad_len), (0, 0), (0, 0)), mode='constant', constant_values=0.0)
            trans_pad = np.pad(trans, ((0, pad_len), (0, 0)), mode='constant', constant_values=0.0)
            pad_mask = np.concatenate([np.zeros(T, dtype=bool), np.ones(pad_len, dtype=bool)])
        else:
            pose_pad = pose
            trans_pad = trans
            pad_mask = np.zeros(self.max_len, dtype=bool)

        cond_mask = np.zeros(self.max_len, dtype=bool)
        cond_frames = min(T, self.prefix_length)
        cond_mask[:cond_frames] = True

        severity = self.get_severity(idx)

        return {
            "pose": torch.tensor(pose_pad, dtype=torch.float32),
            "trans": torch.tensor(trans_pad, dtype=torch.float32),
            "root_pos_0": torch.tensor(self.trans_data[key][start_idx], dtype=torch.float32),
            "pad_mask": torch.tensor(pad_mask, dtype=torch.bool),
            "cond_mask": torch.tensor(cond_mask, dtype=torch.bool),
            "seq_len": torch.tensor(T, dtype=torch.long),
            "severity": torch.tensor(severity, dtype=torch.long),
            "key": key
        }


class OverfitWrapper(Dataset):
    """Locks training and evaluation to N chained windows of an arbitrary walk."""
    _SHARED_LOCKED_KEY = None
    _SHARED_MAX_FRAMES = None

    def __init__(self, dataset: Dataset, cfg: dict):
        super().__init__()
        self.dataset = dataset
        self.mode = getattr(dataset, 'mode', 'train')
        self.normalizer = getattr(dataset, 'normalizer', None)
        self.gen_mode = cfg['model'].get('generation_mode', 'ar_rollout')
        target_sev = cfg['training'].get('overfit_severity_class', 0)
        seed = cfg['training'].get('overfit_seed', 42)
        rng = random.Random(seed)

        req_max_len = cfg['windowing'].get('max_sequence_len', 200)
        window_size = cfg['windowing']['total_window_size']
        step_size = cfg['windowing']['step_size']
        prefix_len = cfg['windowing']['prefix_length']

        # Invalidate cache if target severity or sequence pool changed
        locked_k = OverfitWrapper._SHARED_LOCKED_KEY
        is_invalid = (
            locked_k is None
            or locked_k not in dataset.valid_keys
            or dataset.key_to_severity.get(normalize_clip_key(locked_k), -1) != target_sev
        )

        if is_invalid:
            # Strictly select candidate keys from valid_keys present in this dataset
            candidate_keys = [
                k for k in dataset.valid_keys
                if dataset.key_to_severity.get(normalize_clip_key(k), 0) == target_sev
                and dataset.pose_data[k].shape[0] >= (window_size if self.gen_mode != 'one_shot' else prefix_len)
            ]
            if not candidate_keys:
                print(f"[Overfit Notice] No valid sequences of Class {target_sev}; falling back to available valid keys.")
                candidate_keys = sorted(dataset.valid_keys)
            else:
                candidate_keys.sort()

            OverfitWrapper._SHARED_LOCKED_KEY = rng.choice(candidate_keys)

        self.locked_key = OverfitWrapper._SHARED_LOCKED_KEY
        raw_seq_len = dataset.pose_data[self.locked_key].shape[0]

        if self.gen_mode == 'one_shot':
            max_trained_frames = req_max_len
        else:
            usable_len = min(raw_seq_len, req_max_len)
            if usable_len < window_size:
                max_trained_frames = window_size
            else:
                n_windows = (usable_len - window_size) // step_size + 1
                max_trained_frames = prefix_len + n_windows * step_size

        OverfitWrapper._SHARED_MAX_FRAMES = max_trained_frames

        if hasattr(dataset, 'window_indices') and isinstance(dataset, SMPLDataset):
            self.valid_indices = [
                i for i, item in enumerate(dataset.window_indices)
                if item[0] == self.locked_key and (item[1] + window_size) <= max_trained_frames
            ]
            if not self.valid_indices:
                fallback = [i for i, item in enumerate(dataset.window_indices) if item[0] == self.locked_key]
                self.valid_indices = [fallback[0]] if fallback else [0]

            print(f"\n[OVERFIT MODE] Train locked to sequence: '{self.locked_key}' ({raw_seq_len} raw frames)")
            print(f"  -> Extracted {len(self.valid_indices)} chained window(s) (Coverage: [000 -> {max_trained_frames:03d}]):")
            for v_idx in self.valid_indices:
                w_start = dataset.window_indices[v_idx][1]
                w_end = w_start + dataset.window_size
                print(f"     * Window: frames [{w_start:03d} -> {w_end:03d}] (Length: {window_size})")
        else:
            matching = [
                i for i, item in enumerate(dataset.window_indices)
                if item[0] == self.locked_key and item[1] == 0
            ]
            self.valid_indices = [matching[0]] if matching else [0]
            print(f"\n[OVERFIT MODE] Mode: {self.gen_mode.upper()} locked to sequence: '{self.locked_key}'")
            print(f"  -> Evaluation span: [000 -> {max_trained_frames:03d}] frames")

        # BUG 3 FIX: Only expand epoch size for training. Keep validation fast and non-bloated.
        batch_size = cfg['training'].get('batch_size', 32)
        self.epoch_size = (batch_size * 10) if self.mode == 'train' else max(1, len(self.valid_indices))

    def __getattr__(self, name: str):
        return getattr(self.dataset, name)

    def __len__(self) -> int:
        return self.epoch_size

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor | str]:
        actual_idx = self.valid_indices[idx % len(self.valid_indices)]
        sample = self.dataset[actual_idx]

        if self.gen_mode != 'one_shot' and OverfitWrapper._SHARED_MAX_FRAMES is not None and not isinstance(self.dataset, SMPLDataset):
            max_f = OverfitWrapper._SHARED_MAX_FRAMES
            if sample['pose'].shape[0] > max_f:
                sample['pose'] = sample['pose'][:max_f]
                sample['trans'] = sample['trans'][:max_f]
                sample['cond_mask'] = sample['cond_mask'][:max_f]
                sample['pad_mask'] = sample['pad_mask'][:max_f]
                sample['seq_len'] = torch.tensor(max_f, dtype=torch.long)

        return sample


def get_dataloader(cfg: dict, mode: str = 'train', normalizer: MotionNormalizer | None = None) -> DataLoader:
    """Entry point factory creating train, eval, and test DataLoaders."""
    normalize_enabled = (
        cfg['data'].get('normalize', False) or 
        cfg['data'].get('normalize_pose', False) or 
        cfg['data'].get('normalize_trans', False)
    )
    if normalize_enabled and mode != 'train' and normalizer is None:
        raise ValueError(
            f"Cannot initialize dataloader in '{mode}' mode with normalization enabled without an existing normalizer. "
            "Pass `normalizer=train_loader.dataset.normalizer`."
        )

    gen_mode = cfg['model'].get('generation_mode', 'ar_rollout')
    is_train = mode == 'train'
    is_overfit = cfg['training'].get('overfit_severity_class', -1) >= 0

    dataset_mode = 'train' if is_overfit else mode
    dataset_cls = FullSequenceSMPLDataset if (gen_mode == 'one_shot' or not is_train) else SMPLDataset

    dataset = dataset_cls(cfg, mode=dataset_mode, normalizer=normalizer)

    if is_overfit:
        dataset = OverfitWrapper(dataset, cfg)

    return DataLoader(
        dataset,
        batch_size=cfg['training']['batch_size'],
        shuffle=cfg['training']['shuffle'] if is_train and not is_overfit else False,
        num_workers=cfg['training'].get('num_workers', 4),
        pin_memory=torch.cuda.is_available(),
        persistent_workers=(cfg['training'].get('num_workers', 4) > 0),
        drop_last=is_train and not is_overfit,
    )