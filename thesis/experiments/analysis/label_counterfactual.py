"""Counterfactual labels: does the class label make the conditional model drift on stationary sequences?

Takes the best checkpoint of a trained run and regenerates the stationary test sequences (GT planar displacement
below min_z_travel; this contains all class-3 test sequences) once per label 0..3. The prior sample x0 is drawn
once per batch and shared by all labels, so the label is the only thing that differs between the paired
generations.

If the generated displacement barely changes with the label, the label is not what drives the drift.

Output: thesis/results/label_counterfactual/<run>/{per_sequence.csv, summary.csv, label_counterfactual.png}
Usage: python -m thesis.experiments.analysis.label_counterfactual [--run ref_s0] [--ckpt PATH]
    [--subset stationary|class3|all]
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytorch_lightning as pl
import torch

from thesis.experiments.analysis.plot_style import BLUE, GRID, INK2, MUTED, SURFACE
from thesis.experiments.common import DEFAULT_CONFIG, get_device, results_dir
from thesis.src.utils.selection_metrics import STATIONARY_FEATURES, STATIONARY_IDX, SelectionMetricTracker

LABELS = (0, 1, 2, 3)


def find_checkpoint(cfg):
    """Returns the `best-*.ckpt` checkpoint in the output folder of the run. Raises an error if there is none."""
    ckpts = sorted((Path(cfg["paths"]["output_dir"]) / "checkpoints").glob("best-*.ckpt"))
    if not ckpts:
        raise FileNotFoundError(f"No best-*.ckpt in {cfg['paths']['output_dir']}/checkpoints; pass --ckpt")
    return ckpts[-1]


def to_physical(model, batch, pose, trans):
    """Normalized model-space pose / root velocities -> physical pose and absolute root positions."""
    if model.normalize_pose and model.normalizer is not None:
        pose = model.normalizer.denormalize_pose(pose)
    if model.normalize_trans and model.normalizer is not None:
        trans = model.normalizer.denormalize_trans(trans)
    if model.root_representation == "velocity":
        trans = torch.cumsum(trans, dim=1) + batch["root_pos_0"].unsqueeze(1)
    return pose, trans


def select(batch, keep):
    """Keeps the elements of the batch where the boolean mask `keep` is True (tensors and lists)."""
    return {
        k: (v[keep] if torch.is_tensor(v) else [x for x, m in zip(v, keep.tolist()) if m]) for k, v in batch.items()
    }


def planar_disp(trans):
    """Planar (x, z) distance in metres between the first and the last root position."""
    return float(np.linalg.norm(trans[-1, [0, 2]] - trans[0, [0, 2]]))


@torch.no_grad()
def run_counterfactual(model, test_loader, cfg, device, subset="stationary", labels=LABELS, seed=0):
    """Returns (per-sequence dataframe, {label: generated feature matrix}, GT feature matrix)."""
    from thesis.src.model_backbones import generate_x0

    model.eval()
    min_travel = cfg["windowing"]["min_z_travel"]
    num_steps = cfg["sampling"]["num_steps"]
    tracker = SelectionMetricTracker(min_travel=min_travel)
    rng = torch.Generator(device=device).manual_seed(seed)

    rows, gt_feats, gen_feats = [], [], {lab: [] for lab in labels}
    n_seen = 0
    for batch in test_loader:
        batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
        lens = batch["seq_len"].tolist()
        gt_pose, gt_trans = to_physical(model, batch, batch["pose"], batch["trans"])
        gt_disp = torch.tensor([planar_disp(gt_trans[i, :n].cpu().numpy()) for i, n in enumerate(lens)])
        keep = {
            "stationary": gt_disp < min_travel,
            "class3": batch["severity"].cpu() == 3,
            "all": torch.ones_like(gt_disp, dtype=torch.bool),
        }[subset]
        if not keep.any():
            continue
        keep_dev = keep.to(device)
        batch, gt_pose, gt_trans = select(batch, keep_dev), gt_pose[keep_dev], gt_trans[keep_dev]
        lens = batch["seq_len"].tolist()
        keys = batch.get("key", [None] * len(lens))

        gt_fd = tracker.extract_features(
            [gt_pose[i, :n] for i, n in enumerate(lens)], [gt_trans[i, :n] for i, n in enumerate(lens)], device
        )
        gt_feats += [f for f, _ in gt_fd]

        x_0 = generate_x0(
            {"pose": batch["pose"], "trans": batch["trans"]},
            model.prefix_len,
            model.prior_noise_scale,
            generator=rng,
            use_cumsum=model.use_cumsum_prior,
            normalize_pose=model.normalize_pose,
            normalize_trans=model.normalize_trans,
            root_representation=model.root_representation,
            prior_type=model.prior_type,
        )
        for lab in labels:
            b = dict(batch, severity=torch.full_like(batch["severity"], lab))
            gen_pose, gen_trans = model._run_oneshot_inference(b, num_steps, x_0=x_0)
            gen_fd = tracker.extract_features(
                [gen_pose[i, :n] for i, n in enumerate(lens)], [gen_trans[i, :n] for i, n in enumerate(lens)], device
            )
            gen_feats[lab] += [f for f, _ in gen_fd]
            speed_j = STATIONARY_FEATURES.index("mean_global_walking_speed")
            for i, ((f, d), (gf, gd)) in enumerate(zip(gen_fd, gt_fd)):
                rows.append(
                    {
                        "seq_id": n_seen + i,
                        "key": keys[i][0] if isinstance(keys[i], (list, tuple)) else keys[i],
                        "gt_class": int(batch["severity"][i]),
                        "label": lab,
                        "gt_disp_m": gd,
                        "gen_disp_m": d,
                        "gen_mobile": d >= min_travel,
                        "gt_speed": gf[STATIONARY_IDX[speed_j]],
                        "gen_speed": f[STATIONARY_IDX[speed_j]],
                    }
                )
        n_seen += len(lens)
    return pd.DataFrame(rows), {k: np.stack(v) for k, v in gen_feats.items()}, np.stack(gt_feats)


def summarize(df, gen_feats, gt_feats, comparator):
    """One summary row per label.

    It holds the displacement of the generated walks, the share that walks away, and the normalised energy
    distance of the stationary features to the ground truth.
    """
    out = []
    for lab, g in gen_feats.items():
        d = df[df.label == lab]
        row = {
            "label": lab,
            "n": len(d),
            "median_gen_disp_m": d.gen_disp_m.median(),
            "mean_gen_disp_m": d.gen_disp_m.mean(),
            "frac_mobile": d.gen_mobile.mean(),
            "median_gt_disp_m": d.gt_disp_m.median(),
        }
        for name, j in zip(STATIONARY_FEATURES, STATIONARY_IDX):
            row[f"norm_energy_{name}"] = comparator.compute_standardized_energy(gt_feats[:, j], g[:, j])
        row["norm_energy_mean"] = float(np.nanmean([row[f"norm_energy_{n}"] for n in STATIONARY_FEATURES]))
        out.append(row)
    return pd.DataFrame(out)


def plot(df, summary, min_travel, title, out_path):
    """Draws the displacement per label (one line per sequence) and the energy distance per label."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    wide = df.pivot_table(index="seq_id", columns="label", values="gen_disp_m")
    for _, r in wide.iterrows():  # one line per sequence: same x0, only the label differs
        ax.plot(wide.columns, r.values, color=GRID, lw=0.8, zorder=1)
    for lab in wide.columns:
        ax.scatter(np.full(len(wide), lab), wide[lab], s=14, color=BLUE, alpha=0.7, zorder=2)
    ax.plot(summary.label, summary.median_gen_disp_m, color=INK2, lw=2, marker="o", zorder=3, label="median")
    ax.axhline(df.gt_disp_m.median(), color=MUTED, ls=":", lw=1.2, label="GT median")
    ax.axhline(min_travel, color=MUTED, ls="--", lw=1.2, label=f"mobile threshold ({min_travel} m)")
    ax.set_xticks(list(wide.columns))
    ax.set_xlabel("class label given to the model")
    ax.set_ylabel("root planar displacement (m)")
    ax.set_title("Displacement per label (lines = same sequence)", loc="left", fontweight="bold")
    ax.legend(fontsize=8)

    ax = axes[1]
    ax.plot(summary.label, summary.norm_energy_mean, color=BLUE, lw=2, marker="o")
    ax.set_xticks(list(summary.label))
    ax.set_xlabel("class label given to the model")
    ax.set_ylabel("normalized energy distance")
    # GT noise floor of the stationary track (eval_stationary/Norm_Energy_Noise_Floor of the test pipeline)
    ax.axhline(1.025, color=MUTED, ls="--", lw=1.2)
    ax.annotate(
        "GT noise floor 1.03",
        (1.0, 1.025),
        xycoords=("axes fraction", "data"),
        xytext=(-3, 2),
        textcoords="offset points",
        ha="right",
        va="bottom",
        fontsize=8,
        color=INK2,
    )
    ax.set_ylim(0, summary.norm_energy_mean.max() * 1.15)
    ax.set_title("Distance to GT per label (lower = better)", loc="left", fontweight="bold")
    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
        a.grid(color=GRID, lw=0.6)
    if title:
        fig.suptitle(title, x=0.01, ha="left", fontweight="bold", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def main():
    """Generates the counterfactual walks (`--replot` redraws the figure from saved tables) and writes the results."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--run", default="ref_s0", help="Ablation run whose config + checkpoint to use")
    parser.add_argument("--ckpt", default=None, help="Checkpoint path (default: best-*.ckpt of the run)")
    parser.add_argument("--subset", default="stationary", choices=["stationary", "class3", "all"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--replot", action="store_true", help="Redraw the figure from the saved CSVs (no model)")
    args = parser.parse_args()

    out_dir = results_dir("label_counterfactual") / f"{args.run}_{args.subset}"
    if args.replot:
        from thesis.experiments.common import load_protocol_config

        plot(
            pd.read_csv(out_dir / "per_sequence.csv"),
            pd.read_csv(out_dir / "summary.csv"),
            load_protocol_config(args.config)["windowing"]["min_z_travel"],
            None,
            out_dir / "label_counterfactual.png",
        )
        print(f"Redrawn: {out_dir}")
        return

    from thesis.experiments.ablations.run_ablation import build_cfg
    from thesis.src.dataloader import get_dataloader
    from thesis.src.model_conditional import ConditionalBaselineModel
    from thesis.src.utils.pipeline_utils import load_config

    cfg = build_cfg(load_config(args.config), args.run)
    ckpt = Path(args.ckpt) if args.ckpt else find_checkpoint(cfg)
    print(f"[Counterfactual] run={args.run} ckpt={ckpt} subset={args.subset}")

    pl.seed_everything(args.seed, workers=True)
    train_loader = get_dataloader(cfg, mode="train")  # only for the training normalizer
    cfg["normalizer"] = train_loader.dataset.normalizer
    test_loader = get_dataloader(cfg, mode="test", normalizer=cfg["normalizer"])

    device = get_device()
    model = ConditionalBaselineModel.load_from_checkpoint(str(ckpt), cfg=cfg, weights_only=False).to(device)
    df, gen_feats, gt_feats = run_counterfactual(model, test_loader, cfg, device, args.subset, seed=args.seed)
    summary = summarize(df, gen_feats, gt_feats, SelectionMetricTracker(cfg["windowing"]["min_z_travel"]).comparator)

    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "per_sequence.csv", index=False)
    summary.to_csv(out_dir / "summary.csv", index=False)
    print(summary.round(3).to_string(index=False))
    plot(df, summary, cfg["windowing"]["min_z_travel"], None, out_dir / "label_counterfactual.png")
    print(f"Saved: {out_dir}")


if __name__ == "__main__":
    main()
