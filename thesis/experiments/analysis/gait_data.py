"""Data helpers shared by the analysis scripts: real-gait feature table, sequence selection and simple signals."""

import numpy as np
import pandas as pd
from scipy.stats import kruskal

from thesis.experiments.analysis.dataset_overview import DISPLAY
from thesis.experiments.common import extract_features, load_gt_sequences, results_dir
from thesis.src import walking_strata
from thesis.src.utils.selection_metrics import FEATURES

FPS = 30
PREFIX = 15  # observed frames
RQ1_DIR = "rq1_evaluation_motivation"


SEV_FEATURES = ["mean_step_length", "mean_global_walking_speed", "ankle_bradykinesia", "spine_rigidity"]


VARIABLE_REASONS = ["in place", "freeze", "irregular speed", "detour", "turn"]  # rule order of variable gait


STRATUM_PREFERENCE = {"steady walking": 0, "variable gait": 1, "gait initiation": 2}


def stratum_200(trans, return_stats=False):
    """Report name of the walking stratum of the evaluated window (first 200 frames) of one sequence."""
    label, stats = walking_strata.classify(np.asarray(trans, dtype=np.float64)[: walking_strata.EVAL_LEN])
    return (DISPLAY[label], stats) if return_stats else DISPLAY[label]


def variable_reason(st):
    """First condition of the variable-gait rules that holds (Section 6.1, rules 2 and 6)."""
    if st["net_disp"] < 0.50:
        return "in place"
    for name, hit in (
        ("freeze", st["mid_freeze_run"] >= 15),
        ("irregular speed", st["cv_v"] >= 0.25),
        ("detour", st["tortuosity"] >= 1.12),
        ("turn", st["heading_dev_deg"] >= 25.0),
    ):
        if hit:
            return name
    return "none"


def load(cfg):
    """One row per valid sequence: features, displacement, patient, recording, class and 200-frame stratum."""
    seqs = load_gt_sequences(cfg, "all")
    keys = np.array([s["key"] for s in seqs])
    cache = results_dir(f"{RQ1_DIR}/1_foundation") / "features_all.npz"
    if cache.exists() and np.array_equal(np.load(cache)["keys"], keys):
        f = np.load(cache)
        feats, disps = f["feats"], f["disps"]
    else:
        feats, disps, _ = extract_features(seqs, cfg["windowing"]["min_z_travel"])
        np.savez(cache, keys=keys, feats=feats, disps=disps)
    df = pd.DataFrame(feats, columns=list(FEATURES))
    df.insert(0, "key", keys)
    df["recording"] = [k.split("_wid")[0] for k in keys]
    df["patient"] = [s["patient"] for s in seqs]
    df["sev"] = [s["sev"] for s in seqs]
    strata = [stratum_200(s["trans"], return_stats=True) for s in seqs]
    df["stratum"] = [lab for lab, _ in strata]
    df["variable_reason"] = [variable_reason(st) if lab == "variable gait" else "" for lab, st in strata]
    df["disp_m"] = disps
    return df, seqs


def epsilon_sq(x, groups):
    g = [x[groups == s] for s in np.unique(groups) if (groups == s).sum() >= 5]
    if len(g) < 2:
        return np.nan
    n = sum(len(v) for v in g)
    return kruskal(*g)[0] * (n + 1) / (n**2 - 1)


def smoothed_speed(trans):
    v = np.linalg.norm(np.diff(trans[:, [0, 2]], axis=0), axis=1) * FPS
    return np.convolve(v, np.ones(15) / 15, mode="same")


def smpl_joints(pose, trans):
    """(T, 24, 3) world joints of one SMPL sequence (neutral shape)."""
    import torch
    from smplx.body_models import SMPL

    from thesis.src.utils.selection_metrics import SMPL_MODEL_PATH

    p = torch.as_tensor(pose, dtype=torch.float32).reshape(len(pose), 72)
    with torch.no_grad():
        out = SMPL(model_path=SMPL_MODEL_PATH, num_betas=10).eval()(
            betas=torch.zeros(len(p), 10), body_pose=p[:, 3:], global_orient=p[:, :3]
        )
    return out.joints[:, :24].numpy() + np.asarray(trans)[:, None, :]


def aligned_path(trans):
    """Planar root path from the start, rotated so that the first 0.3 m of walking point up."""
    p = np.asarray(trans)[:, [0, 2]] - np.asarray(trans)[0, [0, 2]]
    k = next((i for i in range(len(p)) if np.linalg.norm(p[i]) > 0.3), len(p) - 1)
    a = np.arctan2(p[k, 0], p[k, 1])
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return p @ rot.T


def pick_typical(seq, df, min_travel):
    """Classes 0-2: steady walking closest to the class median of the severity index. Class 3 (not in the severity
    index, one mobile recording): its mobile window with the median walking speed."""
    centers = seq.groupby("sev").sev_index.median()
    rows = []
    for c in range(3):
        d = seq[(seq.sev == c) & (seq.stratum == "steady walking")]
        rows.append(d.iloc[(d.sev_index - centers[c]).abs().argmin()])
    d = df[(df.sev == 3) & (df.disp_m >= min_travel)]
    rows.append(d.iloc[(d.mean_global_walking_speed - d.mean_global_walking_speed.median()).abs().argmin()])
    return rows


def pick_crossings(seq, n=4):
    d = seq[(seq.sev == 2) & (seq.looks_like == 0)].copy()
    d["pref"] = d.stratum.map(STRATUM_PREFERENCE).fillna(3)
    d = d.sort_values(["pref", "sev_index"]).drop_duplicates("patient")
    return [r for _, r in d.head(n).sort_values("sev_index").iterrows()]


def selected_sequences(cfg, index_dir="2_label_hides_gait"):
    """The two presentation scenarios {"typical_by_class.gif": rows, "class2_like_class0.gif": rows} and the GT
    sequences {key: sequence} they need. index_dir: output folder of label_hides_motion (severity-index variant)."""
    seq = pd.read_csv(results_dir(f"{RQ1_DIR}/{index_dir}") / "sequences.csv")
    df, all_seqs = load(cfg)
    scenarios = {
        "typical_by_class.gif": pick_typical(seq, df, cfg["windowing"]["min_z_travel"]),
        "class2_like_class0.gif": pick_crossings(seq),
    }
    keys = {r.key for rows in scenarios.values() for r in rows}
    return scenarios, {s["key"]: s for s in all_seqs if s["key"] in keys}
