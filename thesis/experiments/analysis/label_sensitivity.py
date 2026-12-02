"""
Label sensitivity over flow time: how much does the predicted velocity field depend on the severity label?

Hypothesis (from joint_label_dynamics: with the label fixed to 3 the joint model still walks away, and the start
label y_0 does not change the motion): the joint model's motion branch barely uses the label, because in training
the label input is the true label only with probability tau (otherwise uniform), so it is informative only late in
the flow, when x_tau already shows the motion. The conditional model always sees the true label.

Test: for every test sequence, the GT straight path x_tau = (1 - tau) x_0 + tau x_1 (prefix and padding kept, as in
training) at tau in {0, 0.05, ..., 0.95}. The network gets the same x_tau (same x_0 for both models) with each label
0..3. Sensitivity = mean over label pairs of ||v(y=a) - v(y=b)|| / mean_y ||v(y)|| on the generated frames, for pose
and root separately; plus the root-speed change v(y=3) vs v(y=0) (negative = label 3 slows the root down).
Subsets: all test sequences and the 13 class-3 test sequences (still prefixes, where the label decides standstill).

The figure adds, as panel (a), how reliable the label input is during training: the probability that it equals the
true label, and the probability that a label-3 input belongs to a class-3 window (class-3 share of the oversampled
one-shot training windows).

Output: thesis/results/label_sensitivity/{per_sequence.csv, summary.csv, label_sensitivity.png}
Usage (GPU, ~minutes): python -m thesis.experiments.analysis.label_sensitivity [--joint_ckpt P] [--cond_ckpt P] [--tag T]
       redraw only (no model): ... --replot
"""

import argparse
import itertools
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytorch_lightning as pl
import torch

from thesis.experiments.common import DEFAULT_CONFIG, get_device, results_dir

LABELS = (0, 1, 2, 3)
TAUS = np.round(np.arange(0.0, 1.0, 0.05), 2)
INK2, MUTED, GRID, BLUE, ORANGE, SURFACE = "#52514e", "#898781", "#e1e0d9", "#2a78d6", "#e8692f", "#fcfcfb"


def best_ckpt(cfg):
    ckpts = sorted((Path(cfg['paths']['output_dir']) / "checkpoints").glob("best-*.ckpt"))
    if len(ckpts) != 1:
        raise FileNotFoundError(f"Expected one best-*.ckpt in {cfg['paths']['output_dir']}/checkpoints; pass the path")
    return ckpts[0]


def velocity(model, is_joint, x_tau, tau, labels, batch):
    out = model(x_tau, tau, labels, cond_mask=batch['cond_mask'], pad_mask=batch['pad_mask'])
    return out[0] if is_joint else out


@torch.no_grad()
def sensitivity(models, loader, device, seed=0):
    from thesis.src.model_backbones import add, generate_x0, mask, mul
    rng = torch.Generator(device=device).manual_seed(seed)
    ref = next(iter(models.values()))[0]
    rows, n_seen = [], 0
    for batch in loader:
        batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
        x_1 = {'pose': batch['pose'], 'trans': batch['trans']}
        B = x_1['pose'].shape[0]
        M_static = batch['cond_mask'] | batch['pad_mask']
        M_targ = ~M_static
        x_0 = generate_x0(x_1, ref.prefix_len, ref.prior_noise_scale, generator=rng, use_cumsum=ref.use_cumsum_prior,
                          normalize_pose=ref.normalize_pose, normalize_trans=ref.normalize_trans,
                          root_representation=ref.root_representation, prior_type=ref.prior_type)
        m_pose = M_targ[:, :, None, None].float()
        m_trans = M_targ[:, :, None].float()
        for tau_val in TAUS:
            tau = torch.full((B, 1), float(tau_val), device=device)
            x_tau = add(mask(x_1, M_static), mask(add(mul(x_0, 1 - tau), mul(x_1, tau)), M_targ))
            for name, (model, is_joint) in models.items():
                v = {y: velocity(model, is_joint, x_tau, tau, torch.full((B,), y, device=device, dtype=torch.long), batch)
                     for y in LABELS}
                pose = {y: (v[y]['pose'].float() * m_pose).reshape(B, -1) for y in LABELS}
                trans = {y: (v[y]['trans'].float() * m_trans).reshape(B, -1) for y in LABELS}
                scale_p = torch.stack([pose[y].norm(dim=1) for y in LABELS]).mean(0).clamp(min=1e-8)
                scale_t = torch.stack([trans[y].norm(dim=1) for y in LABELS]).mean(0).clamp(min=1e-8)
                pairs = list(itertools.combinations(LABELS, 2))
                sens_p = torch.stack([(pose[a] - pose[b]).norm(dim=1) for a, b in pairs]).mean(0) / scale_p
                sens_t = torch.stack([(trans[a] - trans[b]).norm(dim=1) for a, b in pairs]).mean(0) / scale_t
                # Root speed per frame (normalized units), averaged over generated frames: label 3 vs label 0
                n_targ = M_targ.float().sum(1).clamp(min=1)
                speed = {y: (v[y]['trans'].float().norm(dim=-1) * M_targ.float()).sum(1) / n_targ for y in (0, 3)}
                for i in range(B):
                    rows.append({"seq_id": n_seen + i, "gt_class": int(batch['severity'][i]), "model": name,
                                 "tau": float(tau_val), "sens_pose": float(sens_p[i]), "sens_trans": float(sens_t[i]),
                                 "root_speed_change_3_vs_0": float((speed[3][i] - speed[0][i]) / speed[0][i].clamp(min=1e-8))})
        n_seen += B
    return pd.DataFrame(rows)


def training_class3_share(cfg):
    """Share of class-3 windows in the oversampled one-shot training data (what a label-3 input is weighed against)."""
    import contextlib, io
    from thesis.src.data_splits import normalize_clip_key
    from thesis.src.dataloader import FullSequenceSMPLDataset
    with contextlib.redirect_stdout(io.StringIO()):
        ds = FullSequenceSMPLDataset(cfg, mode="train", normalizer=None)
    sev = [ds.key_to_severity.get(normalize_clip_key(k), 0) for k, _ in ds.window_indices]
    return float(np.mean(np.array(sev) == 3))


def plot(summary, pi3, out_path):
    """(a) reliability of the label input in training, (b, c) label sensitivity of pose and root velocity, (d) root
    speed with label 3 against label 0, over flow time. No figure title (caption)."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    ax = axes[0, 0]
    tau = np.linspace(0, 1, 101)
    correct = tau + (1 - tau) / len(LABELS)            # y_tau = target with prob. tau, else uniform
    hit3 = pi3 * correct / (pi3 * correct + (1 - pi3) * (1 - tau) / len(LABELS))
    ax.plot(tau, np.ones_like(tau), color=BLUE, lw=2, label="conditional: label always true")
    ax.plot(tau, correct, color=ORANGE, lw=2, label="joint: P(label input = true label)")
    ax.plot(tau, hit3, color=ORANGE, lw=2, ls="--", label="joint: P(class 3 | label input 3)")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("reliability of the label input")
    ax.legend(frameon=False, fontsize=8, loc="center right")
    panels = [(axes[0, 1], "sens_pose", "pose velocity change (label swapped)"),
              (axes[1, 0], "sens_trans", "root velocity change (label swapped)"),
              (axes[1, 1], "root_speed_change_3_vs_0", "root speed, label 3 vs label 0")]
    for ax, col, ylab in panels:
        for name, color in zip(summary.model.unique(), [BLUE, ORANGE]):
            for subset, ls in (("all", "-"), ("class 3", "--")):
                d = summary[(summary.model == name) & (summary.subset == subset)]
                ax.plot(d.tau, d[col], color=color, ls=ls, lw=2, label=f"{name.lower()}, {subset} sequences")
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_ylabel(ylab)
    axes[0, 1].legend(frameon=False, fontsize=8)
    for ax, letter in zip(axes.flat, "abcd"):
        ax.set_xlabel(r"flow time $\tau$")
        ax.text(-0.15, 1.03, f"({letter})", transform=ax.transAxes, fontsize=10, fontweight="bold")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(color=GRID, lw=0.6)
        ax.set_facecolor(SURFACE)
    fig.patch.set_facecolor(SURFACE)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--joint_ckpt", default=None)
    parser.add_argument("--cond_ckpt", default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tag", default=None, help="Output to results/label_sensitivity_<tag>/ (e.g. alpha_0.15)")
    parser.add_argument("--replot", action="store_true", help="Redraw the figure from summary.csv (no model)")
    args = parser.parse_args()

    from thesis.experiments.main_runs.run_main import build_main_cfg
    from thesis.src.dataloader import get_dataloader
    from thesis.src.model_conditional import ConditionalBaselineModel
    from thesis.src.model_joint import JointBaselineModel
    from thesis.src.utils.pipeline_utils import load_config

    base = load_config(args.config)
    cfg_cond, cfg_joint = build_main_cfg(base, "cond_oneshot"), build_main_cfg(base, "joint_oneshot")
    out_dir = results_dir("label_sensitivity" + (f"_{args.tag}" if args.tag else ""))
    pi3 = training_class3_share(cfg_joint)
    if args.replot:
        plot(pd.read_csv(out_dir / "summary.csv"), pi3, out_dir / "label_sensitivity.png")
        print(f"Class-3 share of training windows: {pi3:.3f}. Saved: {out_dir / 'label_sensitivity.png'}")
        return
    pl.seed_everything(args.seed, workers=True)
    cfg_cond['normalizer'] = cfg_joint['normalizer'] = get_dataloader(cfg_cond, mode='train').dataset.normalizer
    loader = get_dataloader(cfg_cond, mode='test', normalizer=cfg_cond['normalizer'])
    device = get_device()

    models = {}
    for name, cfg, cls, ckpt, is_joint in [("Conditional", cfg_cond, ConditionalBaselineModel, args.cond_ckpt, False),
                                           ("Joint", cfg_joint, JointBaselineModel, args.joint_ckpt, True)]:
        ckpt = Path(ckpt) if ckpt else best_ckpt(cfg)
        print(f"[Label sensitivity] {name}: {ckpt}")
        models[name] = (cls.load_from_checkpoint(str(ckpt), cfg=cfg, weights_only=False).to(device).eval(), is_joint)

    df = sensitivity(models, loader, device, args.seed)
    cols = ["sens_pose", "sens_trans", "root_speed_change_3_vs_0"]
    summary = pd.concat([
        df.groupby(["model", "tau"])[cols].mean().reset_index().assign(subset="all"),
        df[df.gt_class == 3].groupby(["model", "tau"])[cols].mean().reset_index().assign(subset="class 3"),
    ])
    df.to_csv(out_dir / "per_sequence.csv", index=False)
    summary.to_csv(out_dir / "summary.csv", index=False)
    plot(summary, pi3, out_dir / "label_sensitivity.png")
    pd.set_option("display.width", 200)
    print(summary[summary.tau.isin([0.0, 0.25, 0.5, 0.75, 0.95])].round(4).to_string(index=False))
    print(f"Saved: {out_dir}")


if __name__ == "__main__":
    main()
