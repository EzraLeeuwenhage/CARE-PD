"""Shared helpers for the experiment scripts (run locally on CPU or on Colab).

Folder layout:
  baselines/  GT noise floor, prior-only baselines, clinical validity of the metrics (no training)
  ablations/  run, aggregate and plot the conditional-model ablations
  analysis/   post-hoc diagnostics on trained runs (class 3, counterfactual labels, strata / dispersion)

Run every script from the repository root (CARE-PD/, on Colab /content/drive/MyDrive/CARE-PD), as
`python -m thesis.experiments.<folder>.<script>`: the dataset and SMPL paths in the config are relative to it.
Output, results and checkpoint folders are resolved against REPO_ROOT, so they are found from anywhere.
"""

import contextlib
import copy
import io
import json
from pathlib import Path

import numpy as np
import torch

from thesis.src.dataloader import FullSequenceSMPLDataset, extract_patient_id, normalize_clip_key
from thesis.src.utils.selection_metrics import SelectionMetricTracker

REPO_ROOT = Path(__file__).resolve().parents[2]  # CARE-PD/ (this file: CARE-PD/thesis/experiments/common.py)
DEFAULT_CONFIG = "thesis/configs/spatiotemporal_3d.yaml"
RESULTS_DIR = REPO_ROOT / "thesis" / "results"

# Reference configuration of the 0a/0b experiments: conditional, one-shot, spatiotemporal model.
# Applied on top of the YAML by every experiment script, so dev edits of the YAML cannot leak in.
FIXED_PROTOCOL = {
    # Model
    "model.is_joint_model": False,
    "model.generation_mode": "one_shot",
    "model.backbone_type": "spatiotemporal",
    "model.hidden_dim": 256,
    "model.use_prefix_conditioning": True,
    # Data / evaluation protocol
    "windowing.min_z_travel": 0.65,
    "training.eval_split": 0.1,
    "training.test_split": 0.2,
    "training.eval_shared_test_severities": [3],
    "sampling.num_steps": 20,
    # Optimisation (identical budget for every run)
    "training.epochs": 350,
    "training.learning_rate": 0.0003,
    "training.warmup_epochs": 30,
    "training.eta_min": 0.00005,
    "training.batch_size": 32,
    "training.gradient_clip_val": 2.0,
    "training.alpha_trans": 0.5,
    "training.pose_loss_scale": 1.0,
    "training.mag_loss_weight": 0.0,
    "training.prefix_cond_dropout": 0.0,
    "training.seed": 0,
    # Method choices that individual ablations switch off
    "training.prior_type": "standard",
    "training.prior_noise_scale": 1.0,
    "training.use_cumsum_prior": True,
    "training.strata_oversampling": True,
    "training.stationary_oversample_factor": 5,
    "training.kinematic_pose_weights": True,
    # Bookkeeping: validation every 10 epochs drives checkpoint selection; the heavy W&B evaluation
    # callback (full distribution plots + GIFs) only runs at the untrained baseline and the last epoch
    "training.val_interval": 10,
    "training.wandb_val_interval": 350,
    "training.log_interval": 25,
    "training.eval_batches": -1,
    "training.overfit_severity_class": -1,
    "training.limit_train_batches": None,
    "training.limit_val_batches": None,
    "training.resume_checkpoint": None,
    "training.resume_trainer_state": False,
    "training.resume_wandb_id": None,
}


def apply_overrides(cfg, overrides):
    """Applies {'section.key': value} overrides to a nested config dict in place."""
    for dotted, value in overrides.items():
        node = cfg
        *parents, leaf = dotted.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = value


def load_protocol_config(config_path=DEFAULT_CONFIG):
    """Base YAML with FIXED_PROTOCOL applied."""
    from thesis.src.utils.pipeline_utils import load_config
    cfg = load_config(config_path)
    apply_overrides(cfg, FIXED_PROTOCOL)
    return cfg


def repo_path(path):
    """Relative paths (as in the config) resolved against the repository root."""
    path = Path(path)
    return path if path.is_absolute() else REPO_ROOT / path


def saved_run_dirs(config=DEFAULT_CONFIG, include_priors=True):
    """{run name: output folder} of every ablation run (+ prior-only baseline) with saved test generations.

    Ablation runs live in thesis/data/processed/Ablation-Cond-OneShot-<name>/ (see ablations/run_ablation.py).
    """
    from thesis.experiments.ablations.run_ablation import ALL_RUNS, build_cfg
    from thesis.src.utils.pipeline_utils import load_config
    base = load_config(config)
    dirs = {name: Path(build_cfg(base, name)['paths']['output_dir']) for name in ALL_RUNS}
    if include_priors:
        dirs.update({p.name: p for p in sorted((RESULTS_DIR / "prior_baseline").glob("prior_only_*"))})
    return {name: d for name, d in dirs.items() if any(d.glob("*_SMPL/ground_truth_*.npz"))}


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def results_dir(name):
    out = RESULTS_DIR / name
    out.mkdir(parents=True, exist_ok=True)
    return out


def save_json(obj, path):
    with open(path, 'w') as f:
        json.dump(obj, f, indent=2, sort_keys=True)
    print(f"Saved: {path}")


def load_gt_sequences(cfg, mode):
    """Physical-space GT sequences exactly as the eval/test pipeline sees them (first max_sequence_len frames).

    mode: 'train' | 'eval' | 'test' | 'all' (all valid sequences, ignoring the split).
    """
    cfg = copy.deepcopy(cfg)
    cfg['data']['normalize'] = cfg['data']['normalize_pose'] = cfg['data']['normalize_trans'] = False
    cfg['model']['generation_mode'] = 'one_shot'  # full-sequence dataset, no AR windowing
    with contextlib.redirect_stdout(io.StringIO()):
        ds = FullSequenceSMPLDataset(cfg, mode=mode)

    max_len = cfg['windowing']['max_sequence_len']
    seqs = []
    for key in ds.valid_keys:
        base = normalize_clip_key(key)
        seqs.append({
            "key": key,
            "patient": extract_patient_id(key),
            "pose": np.asarray(ds.pose_data[key][:max_len], dtype=np.float32),
            "trans": np.asarray(ds.trans_data[key][:max_len], dtype=np.float32),  # absolute root positions
            "sev": int(ds.key_to_severity.get(base, 0)),
            "stratum": ds.key_to_stratum.get(base, "Steady_Mobile"),
        })
    return seqs


def load_saved_test_generations(run_dir):
    """GT + generated test sequences that run_test_evaluation saved under <run_dir> (format_and_convert).

    Returns a list of {"gt_pose", "gt_trans", "gen_pose", "gen_trans", "sev"} in physical space, in test-set order.
    """
    run_dir = Path(run_dir)
    gt_path = next(iter(sorted(run_dir.glob("*_SMPL/ground_truth_*.npz"))), None)
    if gt_path is None:
        raise FileNotFoundError(f"No saved test generations under {run_dir} (expected *_SMPL/ground_truth_*.npz)")
    gen_path = gt_path.with_name(gt_path.name.replace("ground_truth_", "generated_"))
    with open(run_dir / "h36m" / "gt_labels.json") as f:
        sevs = json.load(f)["key_to_severity"]

    gt, gen = np.load(gt_path), np.load(gen_path)
    return [{
        "gt_pose": gt[k], "gt_trans": gt[f"{k}_trans"], "gen_pose": gen[k], "gen_trans": gen[f"{k}_trans"],
        "sev": int(sevs[k]),
    } for k in sorted(sevs)]


def match_test_metadata(saved, cfg, tol=1e-2):
    """Key, patient and walking stratum per saved test sequence.

    The saved files name sequences seq_000, seq_001, ...; each is matched to the rebuilt test set by its GT root
    trajectory (identical up to float error from the velocity integration).
    """
    by_len = {}
    for r in load_gt_sequences(cfg, "test"):
        by_len.setdefault(len(r["trans"]), []).append(r)
    matched = []
    for i, s in enumerate(saved):
        cands = by_len.get(len(s["gt_trans"]), [])
        errs = [float(np.abs(c["trans"] - s["gt_trans"]).max()) for c in cands]
        if not errs or min(errs) > tol:
            raise ValueError(f"Saved sequence {i} has no match in the test set (closest: {min(errs, default=None)} m)")
        matched.append(cands[int(np.argmin(errs))])
    return [{"key": m["key"], "patient": m["patient"], "stratum": m["stratum"]} for m in matched]


def extract_features(seqs, min_travel, batch_size=64):
    """Selection-metric features (H36M + SMPL clinical) and planar displacement per sequence.

    Returns (features (N, F), displacements (N,), tracker) so callers can reuse the tracker's comparator.
    """
    tracker = SelectionMetricTracker(min_travel=min_travel)
    device = get_device()
    out = []
    for i in range(0, len(seqs), batch_size):
        chunk = seqs[i:i + batch_size]
        out += tracker.extract_features([s["pose"] for s in chunk], [s["trans"] for s in chunk], device)
    feats = np.stack([f for f, _ in out])
    disps = np.array([d for _, d in out])
    return feats, disps, tracker
