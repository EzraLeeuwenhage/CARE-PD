"""Distances between generated and real gait features, which select the best checkpoint during training."""

import contextlib
import io

import numpy as np
import torch
from smplx.body_models import SMPL

from thesis.src.evaluate_distributions import DistributionComparator
from thesis.src.evaluate_h36m import H36MEvaluator
from thesis.src.evaluate_smpl import SMPLEvaluator
from thesis.src.paths import H36M_REGRESSOR_PATH, SMPL_MODEL_PATH
from thesis.src.utils.geometry_utils import batched_forward_to_h36m

# H36M gait features per sequence (see H36MEvaluator.metric_keys)
H36M_FEATURES = (
    "mean_step_length",
    "mean_global_walking_speed",
    "mean_active_walking_speed",
    "mean_emos",
    "mean_cadence",
    "max_ankle_clearance",
)
# SMPL clinical features per sequence (see SMPLEvaluator.compute_clinical_metrics)
SMPL_FEATURES = (
    "ankle_bradykinesia",
    "spine_rigidity",
    "wrist_smoothness_auc",
)
FEATURES = H36M_FEATURES + SMPL_FEATURES
# Features that are defined for stationary sequences (same four as the stationary evaluation track)
STATIONARY_FEATURES = ("mean_global_walking_speed", "mean_cadence", "ankle_bradykinesia", "wrist_smoothness_auc")
STATIONARY_IDX = [FEATURES.index(f) for f in STATIONARY_FEATURES]

# Penalty (in GT standard deviations) when the model fails to produce a class / feature that GT has
MISSING_PENALTY = 10.0


class SelectionMetricTracker:
    """Distribution distance between generated and ground-truth gait features (H36M + SMPL clinical).

    - Checkpoint selection metric (`norm_w1_macro`): standardized 1-Wasserstein (W1 / GT std) averaged over all
      features, then macro-averaged over `w1_classes` (default 0, 1, 2) on mobile sequences only.
    - Class-3 monitor (not used for selection): normalized energy distance (scipy energy distance / GT std,
      averaged over the stationary features) on all class-3 sequences, plus a noise floor = normalized energy
      distance between random halves of the GT class-3 sequences. A generated score near the floor means
      "indistinguishable at this sample size".

    GT sequences are binned by the GT label, generated sequences by the generated label. GT features are cached
    by sequence key, so only generated sequences pay for the SMPL -> H36M forward pass in later epochs.
    """

    def __init__(
        self,
        min_travel=0.5,
        fps=30,
        w1_classes=(0, 1, 2),
        energy_class=3,
        min_samples=5,
        noise_floor_splits=500,
        seed=0,
    ):
        self.min_travel = min_travel
        self.w1_classes = tuple(w1_classes)
        self.energy_class = energy_class
        self.min_samples = min_samples
        self.noise_floor_splits = noise_floor_splits
        self.seed = seed

        self.smpl_eval = SMPLEvaluator(fps=fps, num_workers=1)
        self.h36m_eval = H36MEvaluator(fps=fps, min_z_travel=0.0, num_workers=1)
        self.comparator = DistributionComparator()
        self._smpl = None
        self._regressor = None
        self._gt_cache = {}
        self.reset()

    def reset(self):
        """Clears the collected sequences."""
        # Per source: list of (feature vector, planar displacement, severity label)
        self.rows = {"gt": [], "gen": []}

    # Feature extraction
    def _ensure_smpl(self, device):
        if self._smpl is None:
            with contextlib.redirect_stdout(io.StringIO()):
                self._smpl = SMPL(model_path=SMPL_MODEL_PATH, num_betas=10).eval()
            self._regressor = torch.tensor(np.load(H36M_REGRESSOR_PATH), dtype=torch.float32)
        self._smpl = self._smpl.to(device)
        self._regressor = self._regressor.to(device)

    @staticmethod
    def _planar_displacement(trans):
        return float(np.linalg.norm(trans[-1, [0, 2]] - trans[0, [0, 2]]))

    def _features(self, h36m_seq, pose):
        with contextlib.redirect_stdout(io.StringIO()):  # heel-strike warnings are noisy for stationary sequences
            h = self.h36m_eval._extract_sequence_metrics(h36m_seq)
        c = self.smpl_eval.compute_clinical_metrics(pose)
        vals = [float(h.get(k, np.nan)) for k in H36M_FEATURES] + [float(c[k]) for k in SMPL_FEATURES]
        return np.array(vals, dtype=float)

    def extract_features(self, poses, transs, device):
        """Per-sequence (feature vector, planar displacement) for physical-space pose (T, 24, D) / trans (T, 3)."""
        poses = [torch.as_tensor(p).detach().float().cpu() for p in poses]
        transs = [torch.as_tensor(t).detach().float().cpu() for t in transs]
        if not poses:
            return []
        self._ensure_smpl(device)
        h36m = batched_forward_to_h36m(poses, transs, self._smpl, self._regressor, device)
        return [
            (self._features(h, p.numpy()), self._planar_displacement(t.numpy())) for h, p, t in zip(h36m, poses, transs)
        ]

    def add_rows(self, source, feats_disps, sevs):
        """Adds precomputed (feature vector, displacement) rows to the 'gt' or 'gen' side."""
        for (f, d), s in zip(feats_disps, sevs):
            self.rows[source].append((f, d, int(s)))

    def _add_sequences(self, gt_pose, gen_pose, gt_trans, gen_trans, gt_sev, gen_sev, keys, device):
        """Lists of per-sequence tensors in physical space: pose (T, 24, D), trans (T, 3)."""
        need_gt = [i for i in range(len(gen_pose)) if keys[i] is None or keys[i] not in self._gt_cache]
        new_gt = dict(
            zip(need_gt, self.extract_features([gt_pose[i] for i in need_gt], [gt_trans[i] for i in need_gt], device))
        )
        for i, fd in new_gt.items():
            if keys[i] is not None:
                self._gt_cache[keys[i]] = fd

        gt_fd = [new_gt[i] if i in new_gt else self._gt_cache[keys[i]] for i in range(len(gen_pose))]
        self.add_rows("gt", gt_fd, gt_sev)
        self.add_rows("gen", self.extract_features(gen_pose, gen_trans, device), gen_sev)

    def add_batch(self, gt_pose, gen_pose, gt_trans, gen_trans, seq_len, gt_sev, gen_sev, keys=None):
        """Padded tensors in physical space: pose (B, T, 24, D), trans (B, T, 3), seq_len/sev (B,)."""
        n = gt_pose.shape[0]
        lens = [int(seq_len[i]) for i in range(n)]
        keys = list(keys) if isinstance(keys, (list, tuple)) else [None] * n
        self._add_sequences(
            [gt_pose[i, :n] for i, n in enumerate(lens)],
            [gen_pose[i, :n] for i, n in enumerate(lens)],
            [gt_trans[i, :n] for i, n in enumerate(lens)],
            [gen_trans[i, :n] for i, n in enumerate(lens)],
            [int(s) for s in gt_sev],
            [int(s) for s in gen_sev],
            keys,
            gen_pose.device,
        )

    def add_data_dict(self, data_dict, is_joint_model):
        """Adds all sequences of a generate_trajectories() output."""
        gen_sevs = data_dict["gen_severities"] if is_joint_model else data_dict["severities"]
        raw_keys = data_dict.get("keys") or [None] * len(data_dict["severities"])
        keys = [k[0] if isinstance(k, (list, tuple)) else k for k in raw_keys]
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._add_sequences(
            [p[0] for p in data_dict["gt"]["pose"]],
            [p[0] for p in data_dict["gen"]["pose"]],
            [t[0] for t in data_dict["gt"]["trans"]],
            [t[0] for t in data_dict["gen"]["trans"]],
            data_dict["severities"],
            gen_sevs,
            keys,
            device,
        )

    # Metrics
    def _collect(self, source, sev_class, mobile_only):
        rows = [f for f, d, s in self.rows[source] if s == sev_class and (not mobile_only or d >= self.min_travel)]
        return np.array(rows, dtype=float).reshape(-1, len(FEATURES))

    def _class_w1(self, gt, gen):
        """Mean standardized W1 over features; a feature GT has but the model never produces costs the penalty."""
        vals = []
        for j in range(gt.shape[1]):
            if np.isnan(gt[:, j]).all():
                continue
            if np.isnan(gen[:, j]).all():
                vals.append(MISSING_PENALTY)
            else:
                vals.append(self.comparator.compute_standardized_wasserstein(gt[:, j], gen[:, j]))
        return float(np.nanmean(vals)) if vals else MISSING_PENALTY

    def compute(self, prefix="val_dist"):
        """Computes the distances from the collected sequences.

        Returns:
            Dict with, under the name prefix `prefix`: the standardised W1 per class and its macro average over
            `w1_classes` (mobile sequences), and for the class-3 monitor the normalised energy distance, its noise
            floor, the share of generated class-3 walks that walk away, and the sample counts.
        """
        out = {}

        # Macro-averaged standardized W1 over mobile sequences of w1_classes
        per_class = []
        for c in self.w1_classes:
            gt, gen = self._collect("gt", c, True), self._collect("gen", c, True)
            if len(gt) < self.min_samples:
                continue  # GT reference too small for this class
            dist = MISSING_PENALTY if len(gen) == 0 else self._class_w1(gt, gen)
            out[f"{prefix}/norm_w1_class{c}"] = dist
            per_class.append(dist)

        out[f"{prefix}/norm_w1_macro"] = float(np.mean(per_class)) if per_class else MISSING_PENALTY

        # Class-3 normalized energy distance + noise floor on all (mostly stationary) sequences
        c = self.energy_class
        gt = self._collect("gt", c, False)[:, STATIONARY_IDX]
        gen = self._collect("gen", c, False)[:, STATIONARY_IDX]
        out[f"{prefix}/n_gt_class{c}"] = len(gt)
        out[f"{prefix}/n_gen_class{c}"] = len(gen)
        # Share of generated class-c sequences that walk away (mobile), the direct measure of standstill failure
        gen_disps = [d for _, d, s in self.rows["gen"] if s == c]
        if gen_disps:
            out[f"{prefix}/walkaway_class{c}"] = float(np.mean([d >= self.min_travel for d in gen_disps]))
        if len(gt) >= 4 and len(gen) >= 1:
            n_feat = gt.shape[1]
            energies = [self.comparator.compute_standardized_energy(gt[:, j], gen[:, j]) for j in range(n_feat)]
            floors = [
                self.comparator.compute_energy_noise_floor(gt[:, j], self.noise_floor_splits, self.seed)
                for j in range(n_feat)
            ]
            out[f"{prefix}/norm_energy_class{c}"] = float(np.nanmean(energies))
            out[f"{prefix}/norm_energy_class{c}_noise_floor"] = float(np.nanmean(floors))

        return out
