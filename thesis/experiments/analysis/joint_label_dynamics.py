"""
Hypothesis test: is the joint model's class-3 error larger than the ambiguity of a still prefix explains?

A still prefix (mean planar prefix speed < 0.131 m/s) starts both gait initiation and standstill. A model that has to
infer the severity from the prefix cannot do better than P(class 3 | still prefix). The "vicious cycle" claims more:
the label state at small tau is nearly random, so the motion starts moving forward, which makes the label leave
class 3, which pushes the motion further forward, so class 3 is generated LESS often than this posterior.

On the still-prefix test sequences (and separately the class-3 ones), with N noise samples per sequence:
  a  data posterior          P(class 3 | still prefix) over the training windows, raw and with oversampling
  b  model posterior, tau=0  jump-head softmax p_1|0(3 | prefix) at the first ODE step, before any motion exists
  c  free generation         final class-3 rate (label generated together with the motion)
  d  initial-label test      y_0 fixed to 0..3 with the same x_0: final class-3 rate and displacement per y_0
  e  fixed GT label          walk-away share and displacement with the true label fixed for the whole generation
  f  over tau                mean p(3), share of y_tau == 3 and root displacement per ODE step, by final label
  g  motion on GT path       final class-3 rate when the motion follows the training interpolant to the GT motion
                             (joint model as classifier, same x_0 / y_0 as c): no feedback from generated motion

Ambiguity only:  c ~ g ~ b ~ a, weak dependence on y_0 in d.
Vicious cycle:   c clearly below g (the feedback costs class 3) and below b and a, p(3) falls while displacement
                 grows (f), strong dependence on y_0 (d), and fixing the label (e) restores standstill.

The ODE loop is a recording copy of JointBaselineModel.solve_ODE (model code unchanged).
Output: thesis/results/joint_label_dynamics/{summary.json, per_sample.csv, tau_trajectory.csv, label_dynamics.png}
Usage: python -m thesis.experiments.analysis.joint_label_dynamics [--ckpt PATH] [--samples 10] [--smoke]
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from thesis.experiments.analysis.label_counterfactual import find_checkpoint, select
from thesis.experiments.common import DEFAULT_CONFIG, get_device, load_protocol_config, results_dir
from thesis.experiments.main_runs.run_main import build_main_cfg

FPS = 30
V_STILL = 0.131  # m/s, prefix speed below which a prefix counts as still (same boundary as the strata labels)
INK2, MUTED, GRID, BLUE, ORANGE, SURFACE = "#52514e", "#898781", "#e1e0d9", "#2a78d6", "#eb6834", "#fcfcfb"


def prefix_speed(abs_trans, prefix_len):
    """Mean planar root speed (m/s) over the prefix of an absolute (T, 3) trajectory."""
    d = np.diff(abs_trans[:prefix_len, [0, 2]], axis=0)
    return float(np.linalg.norm(d, axis=1).mean() * FPS)


def data_posterior(train_ds, prefix_len):
    """P(class 3 | still prefix) over the training windows, raw (unique windows) and as seen in training (oversampled)."""
    from thesis.src.data_splits import normalize_clip_key
    mult = Counter(train_ds.window_indices)
    still = {"raw": [0, 0], "oversampled": [0, 0]}  # [n still, n still and class 3]
    for (key, start), m in mult.items():
        if prefix_speed(np.asarray(train_ds.trans_data[key][start:start + prefix_len]), prefix_len) >= V_STILL:
            continue
        is3 = int(train_ds.key_to_severity.get(normalize_clip_key(key), 0) == 3)
        for name, w in (("raw", 1), ("oversampled", m)):
            still[name][0] += w
            still[name][1] += w * is3
    return {f"p3_given_still_{k}": v[1] / max(v[0], 1) for k, v in still.items()} | \
           {f"n_still_windows_{k}": v[0] for k, v in still.items()}


def physical_trans(model, trans, root_pos_0):
    """Normalized root velocities (B, T, 3) -> absolute positions."""
    if model.normalize_trans and model.normalizer is not None:
        trans = model.normalizer.denormalize_trans(trans)
    return torch.cumsum(trans, dim=1) + root_pos_0.unsqueeze(1)


def planar_disp(abs_trans, lens):
    return torch.stack([torch.linalg.norm(abs_trans[i, l - 1, [0, 2]] - abs_trans[i, 0, [0, 2]]) for i, l in enumerate(lens)])


@torch.no_grad()
def recorded_generation(model, batch, x_0, y_0, num_steps, sample_labels):
    """JointBaselineModel.solve_ODE for a one-shot batch, recording p(label) / y_tau / displacement at every step."""
    from thesis.src.model_backbones import add, mask, mul
    from thesis.src.model_joint import ctmc_jump_step

    true_dict = {'pose': batch['pose'], 'trans': batch['trans']}
    M_cond, M_pad = batch['cond_mask'], batch['pad_mask']
    M_targ = ~(M_cond | M_pad)
    x_tau = add(mask(true_dict, M_cond | M_pad), mask(x_0, M_targ))
    y_tau = y_0.clone()
    lens = batch['seq_len'].tolist()
    B, dt = y_tau.shape[0], 1.0 / num_steps
    probs, ys, disps = [], [], []
    for step in range(num_steps):
        tau = step * dt
        u, Q = model(x_tau, torch.full((B, 1), tau, device=model.device), y_tau, cond_mask=M_cond, pad_mask=M_pad)
        x_tau = add(x_tau, mul(mask(u, M_targ), torch.tensor([dt], device=model.device)))
        probs.append(F.softmax(Q.float().view(B, model.num_classes), dim=-1).cpu())
        ys.append(y_tau.cpu())
        disps.append(planar_disp(physical_trans(model, x_tau['trans'], batch['root_pos_0']), lens).cpu())
        if sample_labels:
            y_tau = ctmc_jump_step(y_tau, Q, tau, dt, model.num_classes)
    return {"probs": torch.stack(probs, 1), "y": torch.stack(ys, 1), "disp": torch.stack(disps, 1), "y_final": y_tau.cpu()}


def run(model, test_loader, cfg, device, n_samples, seed):
    from thesis.src.model_backbones import generate_x0
    P, num_steps = cfg['windowing']['prefix_length'], cfg['sampling']['num_steps']
    rows, traj = [], []
    seq_offset = 0
    for batch in test_loader:
        batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
        gt_abs = physical_trans(model, batch['trans'], batch['root_pos_0']).cpu().numpy()
        speeds = np.array([prefix_speed(gt_abs[i], P) for i in range(len(gt_abs))])
        keep = torch.as_tensor(speeds < V_STILL, device=device)
        if not keep.any():
            continue
        batch = select(batch, keep)
        lens = batch['seq_len'].tolist()
        gt_disp = planar_disp(physical_trans(model, batch['trans'], batch['root_pos_0']), lens).cpu().numpy()
        gt_sev = batch['severity'].cpu().numpy()
        B = len(lens)
        for s in range(n_samples):
            g = torch.Generator(device=device).manual_seed(seed + 1000 * s + seq_offset)
            x_0 = generate_x0({'pose': batch['pose'], 'trans': batch['trans']}, model.prefix_len, model.prior_noise_scale,
                              generator=g, use_cumsum=model.use_cumsum_prior, normalize_pose=model.normalize_pose,
                              normalize_trans=model.normalize_trans, root_representation=model.root_representation,
                              prior_type=model.prior_type)
            y_rand = torch.randint(0, model.num_classes, (B,), device=device, generator=g)
            conditions = [("free", y_rand, True)] + [(f"y0={c}", torch.full_like(y_rand, c), True) for c in range(4)] \
                + [("fixed_gt", batch['severity'].clone(), False)]
            torch.manual_seed(seed + 1000 * s + seq_offset)
            y_oracle, _ = model._run_oracle_label_inference(batch, num_steps, x_0=x_0, y_0=y_rand)
            rows += [{"seq_id": seq_offset + i, "sample": s, "condition": "oracle", "gt_class": int(gt_sev[i]),
                      "gt_disp_m": float(gt_disp[i]), "y0": int(y_rand[i]), "p3_tau0": np.nan,
                      "final_label": int(y_oracle[i]), "gen_disp_m": float(gt_disp[i])} for i in range(B)]
            for cond, y_0, sample_labels in conditions:
                torch.manual_seed(seed + 1000 * s + seq_offset)  # CTMC jumps use the global RNG
                out = recorded_generation(model, batch, x_0, y_0, num_steps, sample_labels)
                for i in range(B):
                    rows.append({
                        "seq_id": seq_offset + i, "sample": s, "condition": cond, "gt_class": int(gt_sev[i]),
                        "gt_disp_m": float(gt_disp[i]), "y0": int(y_0[i]), "p3_tau0": float(out["probs"][i, 0, 3]),
                        "final_label": int(out["y_final"][i]), "gen_disp_m": float(out["disp"][i, -1]),
                    })
                if cond == "free":
                    for i in range(B):
                        for k in range(num_steps):
                            traj.append({"seq_id": seq_offset + i, "sample": s, "step": k, "tau": k / num_steps,
                                         "gt_class": int(gt_sev[i]), "final_label": int(out["y_final"][i]),
                                         "p3": float(out["probs"][i, k, 3]), "y_is3": int(out["y"][i, k] == 3),
                                         "disp_m": float(out["disp"][i, k])})
        seq_offset += B
    return pd.DataFrame(rows), pd.DataFrame(traj)


def summarize(df, post, min_travel):
    out = dict(post)
    for subset, d in (("still", df), ("still_class3", df[df.gt_class == 3])):
        if d.empty:
            continue
        free, fixed = d[d.condition == "free"], d[d.condition == "fixed_gt"]
        out[f"{subset}/n_sequences"] = int(d.seq_id.nunique())
        out[f"{subset}/p3_tau0_model"] = float(free.p3_tau0.mean())                  # b
        out[f"{subset}/final_class3_rate_free"] = float((free.final_label == 3).mean())  # c
        out[f"{subset}/final_class3_rate_oracle"] = float((d[d.condition == "oracle"].final_label == 3).mean())  # g
        for c in range(4):                                                            # d
            dc = d[d.condition == f"y0={c}"]
            out[f"{subset}/final_class3_rate_y0={c}"] = float((dc.final_label == 3).mean())
            out[f"{subset}/median_disp_y0={c}"] = float(dc.gen_disp_m.median())
        out[f"{subset}/walkaway_free"] = float((free.gen_disp_m >= min_travel).mean())   # e
        out[f"{subset}/walkaway_fixed_gt"] = float((fixed.gen_disp_m >= min_travel).mean())
        out[f"{subset}/median_disp_free"] = float(free.gen_disp_m.median())
        out[f"{subset}/median_disp_fixed_gt"] = float(fixed.gen_disp_m.median())
        out[f"{subset}/median_disp_gt"] = float(free.gt_disp_m.median())
    return out


def plot(df, traj, summary, min_travel, out_path):
    """(a) share of samples ending with label 3 per condition, against the class-3 share of the training data,
    (b) p(class 3) and (c) root displacement of x_tau over flow time for class-3 still-prefix sequences split by the
    label they end with, (d) final root displacement of GT and of the joint model, free and with the true label
    fixed. No figure title (caption)."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    subsets = (("still", BLUE, "all still starts (49)"), ("still_class3", ORANGE, "class-3 still starts (13)"))

    ax = axes[0, 0]
    first = traj[traj.step == 1]
    rows = [("label head after first step", {"still": first.p3.mean(), "still_class3": first[first.gt_class == 3].p3.mean()}),
            ("free generation", {s: summary[f"{s}/final_class3_rate_free"] for s, *_ in subsets}),
            ("motion fixed to real path", {s: summary[f"{s}/final_class3_rate_oracle"] for s, *_ in subsets})]
    rows += [(f"start label $y_0 = {c}$", {s: summary[f"{s}/final_class3_rate_y0={c}"] for s, *_ in subsets})
             for c in range(4)]
    y = np.arange(len(rows))[::-1]
    for subset, color, lab in subsets:
        ax.plot([r[1][subset] for r in rows], y, "o", ms=8, color=color, label=lab, zorder=3)
    ax.axvline(summary["p3_given_still_raw"], color=INK2, ls=":", lw=1.2, label="training data, raw")
    ax.axvline(summary["p3_given_still_oversampled"], color=INK2, ls="--", lw=1.2, label="training data, oversampled")
    ax.set_yticks(y, [r[0] for r in rows])
    ax.set_xlim(0, 0.5)
    ax.set_xlabel("share of class 3 (label head: mean p(3))")

    t3 = traj[traj.gt_class == 3]
    for ax, col, ylab in ((axes[0, 1], "p3", "label head: p(class 3)"),
                          (axes[1, 0], "disp_m", r"root displacement of $x_\tau$ (m)")):
        for final_is3, color in ((True, ORANGE), (False, BLUE)):
            g = t3[(t3.final_label == 3) == final_is3].groupby("tau")[col].mean()
            if len(g):
                ax.plot(g.index, g.values, "o-", ms=3, color=color, lw=2,
                        label=f"ends with label {'3' if final_is3 else '0-2'}")
        ax.set_xlabel(r"flow time $\tau$")
        ax.set_ylabel(ylab)
    axes[0, 1].set_ylim(0, 1)
    axes[1, 0].axhline(min_travel, color=INK2, ls=":", lw=1.2, label=f"stationary limit ({min_travel} m)")
    axes[1, 0].axhline(summary["still_class3/median_disp_gt"], color=MUTED, ls="--", lw=1.2, label="GT (median)")

    ax = axes[1, 1]
    rng = np.random.default_rng(0)
    for i, (subset, color, lab) in enumerate(subsets):
        d = df if subset == "still" else df[df.gt_class == 3]
        free = d[d.condition == "free"]
        groups = (free.drop_duplicates("seq_id").gt_disp_m, free.gen_disp_m, d[d.condition == "fixed_gt"].gen_disp_m)
        for j, vals in enumerate(groups):
            x = j + (i - 0.5) * 0.36
            ax.scatter(x + rng.uniform(-0.12, 0.12, len(vals)), vals, s=8, color=color, alpha=0.35, lw=0,
                       label=lab if j == 0 else None)
            ax.plot([x - 0.15, x + 0.15], [np.median(vals)] * 2, color=INK2, lw=2)
    ax.axhline(min_travel, color=INK2, ls=":", lw=1.2, label=f"stationary limit ({min_travel} m)")
    ax.set_yscale("log")
    ax.set_xticks(range(3), ["GT", "joint, free", "joint, true label fixed"])
    ax.set_ylabel("root displacement of the sequence (m)")

    for a_, letter in zip(axes.flat, "abcd"):
        a_.legend(fontsize=8, frameon=False)
        a_.text(-0.45 if letter == "a" else -0.14, 1.04, f"({letter})", transform=a_.transAxes, fontsize=10,
                fontweight="bold")
        a_.grid(color=GRID, lw=0.6)
        a_.set_axisbelow(True)
        a_.spines[["top", "right"]].set_visible(False)
    axes[0, 0].legend(fontsize=8, frameon=False, loc="center right")
    axes[1, 1].legend(fontsize=8, frameon=False, loc="center right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--ckpt", default=None, help="Checkpoint (default: best-*.ckpt of Main-joint_oneshot)")
    parser.add_argument("--samples", type=int, default=10, help="Noise samples per sequence")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--smoke", action="store_true", help="Use the smoke run of joint_oneshot")
    parser.add_argument("--replot", action="store_true", help="Redraw the figure from the saved outputs (no model)")
    args = parser.parse_args()
    out_dir = results_dir("joint_label_dynamics" + ("_smoke" if args.smoke else ""))
    if args.replot:
        cfg = load_protocol_config(args.config)
        plot(pd.read_csv(out_dir / "per_sample.csv"), pd.read_csv(out_dir / "tau_trajectory.csv"), json.loads((out_dir / "summary.json").read_text()),
             cfg['windowing']['min_z_travel'], out_dir / "label_dynamics.png")
        print(f"Saved: {out_dir / 'label_dynamics.png'}")
        return

    import pytorch_lightning as pl
    from thesis.src.dataloader import get_dataloader
    from thesis.src.model_joint import JointBaselineModel
    from thesis.src.utils.pipeline_utils import load_config

    cfg = build_main_cfg(load_config(args.config), "joint_oneshot", smoke=args.smoke)
    ckpt = Path(args.ckpt) if args.ckpt else find_checkpoint(cfg)
    print(f"[Label dynamics] ckpt={ckpt}, {args.samples} samples per sequence")

    pl.seed_everything(args.seed, workers=True)
    train_loader = get_dataloader(cfg, mode='train')
    cfg['normalizer'] = train_loader.dataset.normalizer
    test_loader = get_dataloader(cfg, mode='test', normalizer=cfg['normalizer'])
    post = data_posterior(train_loader.dataset, cfg['windowing']['prefix_length'])
    print("[Label dynamics] data posterior:", post)

    device = get_device()
    model = JointBaselineModel.load_from_checkpoint(str(ckpt), cfg=cfg, weights_only=False).to(device).eval()
    df, traj = run(model, test_loader, cfg, device, args.samples, args.seed)
    summary = summarize(df, post, cfg['windowing']['min_z_travel'])

    df.to_csv(out_dir / "per_sample.csv", index=False)
    traj.to_csv(out_dir / "tau_trajectory.csv", index=False)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    for k, v in summary.items():
        print(f"  {k}: {v:.3f}" if isinstance(v, float) else f"  {k}: {v}")
    plot(df, traj, summary, cfg['windowing']['min_z_travel'], out_dir / "label_dynamics.png")
    print(f"Saved: {out_dir}")


if __name__ == "__main__":
    main()
