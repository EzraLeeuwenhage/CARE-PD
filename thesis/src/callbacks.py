"""Training callbacks: console progress and the periodic evaluation that logs plots and example walks to W&B."""

import json
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import wandb
from pytorch_lightning.callbacks import Callback
from smplx.body_models import SMPL

from thesis.src.dataloader import walking_strata_label_path
from thesis.src.evaluate_smpl import SMPLEvaluator
from thesis.src.generate_prior import generate_label_prior
from thesis.src.model_backbones import generate_x0
from thesis.src.paths import H36M_REGRESSOR_PATH, SMPL_MODEL_PATH
from thesis.src.sample import generate_trajectories
from thesis.src.utils.anchor_rendering import render_anchor_gifs
from thesis.src.utils.evaluation_tracks import evaluate_and_plot_distributions, format_and_convert
from thesis.src.utils.label_metrics import without_per_class_label_metrics
from thesis.src.utils.selection_metrics import SelectionMetricTracker
from thesis.src.utils.visualization_utils import plot_physical_realism_tracking, plot_stationary_norm_energy_tracking

# Canonical anchor presets for cross-run deterministic evaluation comparisons
FIXED_ANCHOR_PRESETS = {
    0: {"key": "008__008-13-006320_wid00_1", "seed": 746},
    1: {"key": "008__008-14-004930_wid00_0", "seed": 66},
    2: {"key": "008__008-13-006310_wid00_1", "seed": 593},
    3: {"key": "019__019-14-005778_wid00_1", "seed": 810},
    "Strictly_Stationary": {"key": "019__019-14-005795_wid01_5", "seed": 110},
    "Sustained_Shuffling": {"key": "057__057-15-000940_wid00_1", "seed": 338},
    "Gait_Initiation": {"key": "008__008-13-006310_wid00_0", "seed": 207},
    "Mixed_Oscillation": {"key": "008__008-14-005931_wid00_3", "seed": 564},
}


class EpochAndValPrintCallback(Callback):
    """Custom callback to print train and val metrics at specified epoch intervals."""

    def __init__(self, train_interval, val_interval):
        super().__init__()
        self.train_interval = train_interval
        self.val_interval = val_interval

    def on_train_epoch_end(self, trainer, pl_module):
        """Prints the training loss and learning rate every `train_interval` epochs."""
        epoch = trainer.current_epoch + 1
        if epoch % self.train_interval == 0:
            loss = trainer.callback_metrics.get("train/loss_total")
            loss_val = f"{loss.item():.4f}" if loss is not None else "N/A"

            # Fetch current learning rate from optimizer
            current_lr = trainer.optimizers[0].param_groups[0]["lr"]
            print(f"Epoch {epoch:03d} | Train Loss: {loss_val} | LR: {current_lr:.2e}")

    def on_validation_end(self, trainer, pl_module):
        """Prints the validation metrics every `val_interval` epochs.

        These are the joint angle error, the translation error, the W1 distance on classes 0-2 and, for the joint model,
        the label accuracy. It runs on `on_validation_end` and not `on_validation_epoch_end`, because the model logs
        `val_dist/*` in its own epoch-end hook, which runs after the hooks of the callbacks.
        """
        # on_validation_end (not on_validation_epoch_end): the model logs val_dist/* in its own
        # on_validation_epoch_end hook, which runs after the callbacks' hook of the same name
        epoch = trainer.current_epoch + 1
        if epoch % self.val_interval == 0:
            mpjae = trainer.callback_metrics.get("val/mpjae_deg")
            mpjae_val = f"{mpjae.item():.2f}" if mpjae is not None else "N/A"
            trans_mse = trainer.callback_metrics.get("val/trans_mse")
            trans_mse_val = f"{trans_mse.item():.4f}" if trans_mse is not None else "N/A"

            w1_macro = trainer.callback_metrics.get("val_dist/norm_w1_macro")
            w1_str = f" | Val W1 (cls 0-2): {w1_macro.item():.3f}" if w1_macro is not None else ""

            # Extract label accuracy for Joint Model
            label_acc = trainer.callback_metrics.get("val/label_accuracy")
            if label_acc is not None:
                acc_val = f"{label_acc.item() * 100.0:.2f}%"
                print(
                    f"Epoch {epoch:03d} | Val MPJAE: {mpjae_val} deg{w1_str} | Val Trans MSE: {trans_mse_val} | "
                    f"Val Label Acc: {acc_val}"
                )
            else:
                print(f"Epoch {epoch:03d} | Val MPJAE: {mpjae_val} deg{w1_str} | Val Trans MSE: {trans_mse_val}")


class WandBEvaluationCallback(Callback):
    """Evaluates generated distributions and renders visualizations/ example sequence GIFs."""

    def __init__(self, cfg, eval_interval=50, eval_epochs=None):
        super().__init__()
        self.cfg = cfg
        self.eval_interval = eval_interval
        self.eval_epochs = set(eval_epochs) if eval_epochs is not None else None  # explicit epochs win over interval
        self.paper_figures = cfg["training"].get("paper_figures", False)
        self.is_joint_model = cfg["model"].get("is_joint_model", False)
        self.gen_mode = cfg["model"].get("generation_mode", "ar_rollout")
        self.max_sequence_len = self.cfg["windowing"]["max_sequence_len"]
        self.anchors = {}
        self.min_z = cfg["windowing"].get("min_z_travel", 0.5)
        self.num_workers = cfg["training"].get("num_workers", 4)

        self.val_epochs = []
        self.floating_gen_hist = []
        self.floating_gt_hist = []
        self.foot_disp_gen_hist = []
        self.foot_disp_gt_hist = []

        # Stationary normalized energy distance history (tracked against its noise floor)
        self.stat_epochs = []
        self.stat_energy_hist = []
        self.stat_floor_hist = []

        self.cache_dir = Path(cfg["paths"]["output_dir"]) / "wandb_eval_cache"
        self.vis_dir = self.cache_dir / "visualizations"
        self.vis_dir.mkdir(parents=True, exist_ok=True)

        self.smpl_model = SMPL(model_path=SMPL_MODEL_PATH, num_betas=10).eval()
        self.h36m_regressor = torch.tensor(np.load(H36M_REGRESSOR_PATH), dtype=torch.float32)
        self.smpl_evaluator = SMPLEvaluator(fps=30, num_workers=self.num_workers)
        self.selection_tracker = SelectionMetricTracker(min_travel=self.min_z)

        # Load walking strata mapping for full-sequence evaluation (always 200f)
        # Strata of the evaluated windows (same file as the dataloader; fails loudly when missing)
        with open(walking_strata_label_path(self.cfg)) as f:
            self.strata_map = json.load(f)

    def _normalize_key(self, key_str):
        """Normalizes clip key strings for consistent metadata matching."""
        k = str(key_str)
        base = k.split("_down")[0] if "_down" in k else k
        base = base.replace("generated_walk_", "").replace("_trans", "")
        return base

    def _sample_anchors(self, trainer, pl_module):
        """Samples and caches stratified anchors (single anchor in overfit mode, up to 9 in standard mode)."""
        val_loader = trainer.val_dataloaders
        if isinstance(val_loader, list):
            val_loader = val_loader[0]

        is_overfit = self.cfg["training"].get("overfit_severity_class", -1) >= 0
        target_overfit_sev = self.cfg["training"].get("overfit_severity_class", 0)

        if is_overfit:
            print(f"\n[W&B Callback] Sampling Overfit Anchor Sequence (Class {target_overfit_sev})...")
        else:
            print(
                "\n[W&B Callback] Sampling 9 Stratified Anchor Sequences (4 Steady Mobile Classes, 5 Walking Strata)..."
            )

        candidates_by_class = defaultdict(list)
        mobile_candidates = defaultdict(list)
        stationary_candidates = []
        all_candidates = []
        candidates_by_stratum = defaultdict(list)
        steady_mobile_by_class = defaultdict(list)

        for batch in val_loader:
            batch_size = batch["severity"].shape[0]
            for batch_idx in range(batch_size):
                sev_val = int(batch["severity"][batch_idx].item())

                single_sequence = {
                    k: (
                        v[batch_idx : batch_idx + 1].cpu()
                        if torch.is_tensor(v)
                        else (v[batch_idx] if isinstance(v, list) else v)
                    )
                    for k, v in batch.items()
                }
                length = single_sequence["seq_len"][0].item()
                raw_trans_seq = single_sequence["trans"][0, :length]

                # Map to physical coordinates before calculating travel displacement
                norm_trans_enabled = getattr(pl_module, "normalize_trans", getattr(pl_module, "normalize", False))
                if norm_trans_enabled and pl_module.normalizer is not None:
                    phys_trans = pl_module.normalizer.denormalize_trans(raw_trans_seq)
                else:
                    phys_trans = raw_trans_seq

                # Compute true net physical displacement
                if getattr(pl_module, "root_representation", "absolute") == "velocity":
                    displacement = torch.sum(phys_trans, dim=0)
                else:
                    displacement = phys_trans[-1] - phys_trans[0]
                displacement = float(torch.norm(displacement).item())

                single_sequence["displacement"] = displacement
                all_candidates.append(single_sequence)
                candidates_by_class[sev_val].append(single_sequence)

                if displacement >= self.min_z:
                    mobile_candidates[sev_val].append(single_sequence)
                else:
                    stationary_candidates.append(single_sequence)

                # Strata classification mapping
                raw_key = single_sequence.get("key", single_sequence.get("seq_key", ""))
                norm_key = self._normalize_key(raw_key)
                stratum = self.strata_map.get(norm_key, "Unclassified")
                single_sequence["stratum"] = stratum
                candidates_by_stratum[stratum].append(single_sequence)
                if stratum == "Steady_Mobile":
                    steady_mobile_by_class[sev_val].append(single_sequence)

        targets = {}
        used_keys = set()

        def get_seq_key(seq_dict):
            k = seq_dict.get("key", seq_dict.get("seq_key", None))
            if isinstance(k, list):
                return k[0]
            return str(k)

        use_fixed_anchors = self.cfg["training"].get("use_fixed_anchors", True)

        if is_overfit:
            # Overfit mode: lock anchor to available sequence of target class
            avail_mobile = [s for s in mobile_candidates[target_overfit_sev] if get_seq_key(s) not in used_keys]
            avail_class = [s for s in candidates_by_class[target_overfit_sev] if get_seq_key(s) not in used_keys]

            if avail_mobile:
                chosen = random.choice(avail_mobile)
            elif avail_class:
                chosen = random.choice(avail_class)
            elif all_candidates:
                chosen = random.choice(all_candidates)
            else:
                chosen = None
                print(f"  [Warning] No sequence found in val_loader for overfit class {target_overfit_sev}.")

            if chosen is not None:
                targets[target_overfit_sev] = chosen
                used_keys.add(get_seq_key(chosen))
        else:
            # Lock canonical preset anchors across runs when enabled
            if use_fixed_anchors:
                candidates_by_key = {get_seq_key(s): s for s in all_candidates}
                for target_k, preset in FIXED_ANCHOR_PRESETS.items():
                    preset_k = preset["key"]
                    if preset_k in candidates_by_key:
                        targets[target_k] = candidates_by_key[preset_k]
                        used_keys.add(preset_k)
                    else:
                        print(
                            f"  [Warning] Fixed anchor key '{preset_k}' for target '{target_k}' not found in "
                            f"validation set; falling back to random sampling."
                        )

            # Sample 4 severity classes (0, 1, 2, 3) from Steady_Mobile stratum (if not already filled)
            for c in [0, 1, 2, 3]:
                if c in targets:
                    continue
                avail_steady = [s for s in steady_mobile_by_class[c] if get_seq_key(s) not in used_keys]
                avail_mobile = [s for s in mobile_candidates[c] if get_seq_key(s) not in used_keys]
                avail_class = [s for s in candidates_by_class[c] if get_seq_key(s) not in used_keys]

                if avail_steady:
                    chosen = random.choice(avail_steady)
                elif avail_mobile:
                    print(
                        f"  [Notice] Class {c} has no unused Steady_Mobile sequence; \
                          falling back to mobile candidate (disp >= {self.min_z}m)."
                    )
                    chosen = random.choice(avail_mobile)
                elif avail_class:
                    print(
                        f"  [Warning] No mobile sequence for Class {c}; \
                          falling back to low-disp sample from Class {c}."
                    )
                    chosen = random.choice(avail_class)
                else:
                    avail_any = [s for s in all_candidates if get_seq_key(s) not in used_keys]
                    if avail_any:
                        print(
                            f"  [Warning] No sequence found for Class {c}; falling back to available unused sequence."
                        )
                        chosen = random.choice(avail_any)
                    else:
                        print(f"  [Warning] Exhausted sequences; reusing candidate for Class {c}.")
                        chosen = random.choice(all_candidates) if all_candidates else None

                if chosen is not None:
                    targets[c] = chosen
                    used_keys.add(get_seq_key(chosen))

            # Sample 5 walking strata anchors (guarded against scarce/missing classes) (if not already filled)
            SCARCE_STRATA = ["Strictly_Stationary", "Sustained_Shuffling", "Gait_Initiation", "Mixed_Oscillation"]

            for stratum_name in SCARCE_STRATA:
                if stratum_name in targets:
                    continue
                avail_stratum = [s for s in candidates_by_stratum[stratum_name] if get_seq_key(s) not in used_keys]

                if avail_stratum:
                    chosen = random.choice(avail_stratum)
                    targets[stratum_name] = chosen
                    used_keys.add(get_seq_key(chosen))
                else:
                    candidates_in_stratum = candidates_by_stratum[stratum_name]
                    if candidates_in_stratum:
                        print(
                            f"  [Warning] All sequences for stratum '{stratum_name}' were already assigned. \
                              Reusing one to preserve stratum anchor."
                        )
                        chosen = random.choice(candidates_in_stratum)
                        targets[stratum_name] = chosen
                    else:
                        # Guard: Stratum is completely missing in val_loader
                        print(
                            f"  [Strata Guard Warning] Stratum '{stratum_name}' has 0 sequences in validation set! \
                              Skipping anchor."
                        )
                        # Fallback for Strictly_Stationary if missing from metadata classification
                        if stratum_name == "Strictly_Stationary" and stationary_candidates:
                            avail_stat = [s for s in stationary_candidates if get_seq_key(s) not in used_keys]
                            chosen = (
                                min(avail_stat, key=lambda s: s.get("displacement", float("inf")))
                                if avail_stat
                                else random.choice(stationary_candidates)
                            )
                            targets["Strictly_Stationary"] = chosen
                            used_keys.add(get_seq_key(chosen))
                            print(
                                f"  [Notice] Fallback: Assigned lowest-disp candidate ({chosen['displacement']:.2f}m) \
                                   to Strictly_Stationary."
                            )

        for sev_key, cand in targets.items():
            disp_val = cand.get("displacement", 0.0)
            single_sequence = {
                k: v.to(pl_module.device) if torch.is_tensor(v) else v
                for k, v in cand.items()
                if k not in ("displacement", "stratum")
            }

            # Determine seed: use fixed anchor seed if enabled and defined, else random
            if use_fixed_anchors and sev_key in FIXED_ANCHOR_PRESETS:
                seed = FIXED_ANCHOR_PRESETS[sev_key]["seed"]
                anchor_type_str = "Fixed Anchor"
            else:
                seed = random.randint(0, 1024)
                anchor_type_str = "Random Anchor"

            gen = torch.Generator(device=pl_module.device).manual_seed(seed)

            # Pre-compute x_0 for one-shot, keep None for AR rollout
            x_0 = None
            if self.gen_mode == "one_shot":
                x_0 = generate_x0(
                    single_sequence,
                    pl_module.prefix_len,
                    pl_module.prior_noise_scale,
                    generator=gen,
                    use_cumsum=getattr(pl_module, "use_cumsum_prior", False),
                    normalize_pose=getattr(pl_module, "normalize_pose", getattr(pl_module, "normalize", False)),
                    normalize_trans=getattr(pl_module, "normalize_trans", getattr(pl_module, "normalize", False)),
                    root_representation=getattr(pl_module, "root_representation", "velocity"),
                    prior_type=getattr(pl_module, "prior_type", "standard"),
                )

            y_0 = generate_label_prior(1, self.cfg["model"].get("num_classes", 4), pl_module.device, generator=gen)

            is_stratum = not isinstance(sev_key, (int, np.integer))
            self.anchors[sev_key] = {
                "batch": single_sequence,
                "seed": seed,
                "x_0": x_0,
                "y_0": y_0,
                "is_stratum": is_stratum,
            }
            label_name = f"Stratum {sev_key}" if is_stratum else f"Severity Class {sev_key} (Steady Mobile)"
            print(f"  -> Locked {anchor_type_str} (Seed {seed}) for {label_name}")
            print(
                f"  ----> Key: {single_sequence['key']} - #Frames: {single_sequence['seq_len']} - Net Disp: "
                f"{disp_val:.2f}m"
            )

    def on_validation_epoch_end(self, trainer, pl_module):
        """Evaluates and visualises generated walks at the scheduled epochs.

        Runs once before training (the untrained model) and at the epochs in `eval_epochs` (or every `eval_interval`
        epochs). It samples the anchor sequences on the first call, evaluates the generated distributions and logs
        plots and example GIFs to W&B.
        """
        if trainer.sanity_checking:
            return

        epoch = trainer.current_epoch + 1
        is_baseline = trainer.global_step == 0

        scheduled = epoch in self.eval_epochs if self.eval_epochs is not None else epoch % self.eval_interval == 0
        if not is_baseline and not scheduled:
            return

        val_start_time = time.time()

        if not self.anchors:
            self._sample_anchors(trainer, pl_module)

        display_epoch = 0 if is_baseline else epoch
        print(f"\n--- [W&B Callback] Running Validation (Epoch {display_epoch}) ---")

        val_loader = (
            trainer.val_dataloaders[0] if isinstance(trainer.val_dataloaders, list) else trainer.val_dataloaders
        )

        gen_start = time.time()
        data_dict = generate_trajectories(
            model=pl_module,
            dataloader=val_loader,
            num_steps=self.cfg["sampling"]["num_steps"],
            device=pl_module.device,
            max_batches=self.cfg["training"].get("eval_batches", -1),
            desc=f"W&B Eval Ep {display_epoch}",
            is_joint_model=self.is_joint_model,
        )
        print(f"  [Time] Trajectory Generation: {time.time() - gen_start:.2f}s")

        is_overfit = self.cfg["training"].get("overfit_severity_class", -1) >= 0

        # Compute MPJAE and Translation MSE on generated target frames
        prefix_len = self.cfg["windowing"]["prefix_length"]
        target_gt_pose = [p[:, prefix_len:] for p in data_dict["gt"]["pose"]]
        target_gen_pose = [p[:, prefix_len:] for p in data_dict["gen"]["pose"]]
        target_gt_trans = [t[:, prefix_len:] for t in data_dict["gt"]["trans"]]
        target_gen_trans = [t[:, prefix_len:] for t in data_dict["gen"]["trans"]]

        flat_gt_pose = torch.cat(target_gt_pose, dim=1)
        flat_gen_pose = torch.cat(target_gen_pose, dim=1)
        flat_gt_trans = torch.cat(target_gt_trans, dim=1)
        flat_gen_trans = torch.cat(target_gen_trans, dim=1)

        mpjae_rad = self.smpl_evaluator.compute_mpjae(flat_gt_pose, flat_gen_pose)
        mpjae_deg = mpjae_rad * (180.0 / np.pi)
        overall_trans_mse = F.mse_loss(flat_gen_trans, flat_gt_trans).item()

        wandb_logs = {
            "epoch": display_epoch,
            "eval_metrics_mpjae/Overall_MPJAE_deg": mpjae_deg,
            "eval_metrics_trans/Overall_Trans_MSE": overall_trans_mse,
        }

        # Per walking stratum / severity class MPJAE and trans MSE computation
        strata_subsets = defaultdict(lambda: {"gt_pose": [], "gen_pose": [], "gt_trans": [], "gen_trans": []})
        seq_keys = data_dict.get("keys", [])

        for idx, raw_k in enumerate(seq_keys):
            k_val = raw_k[0] if isinstance(raw_k, (list, tuple)) else raw_k
            norm_k = self._normalize_key(k_val)
            stratum = self.strata_map.get(norm_k, "Steady_Mobile")
            sev = int(data_dict["severities"][idx])

            gt_p = target_gt_pose[idx]
            gen_p = target_gen_pose[idx]
            gt_t = target_gt_trans[idx]
            gen_t = target_gen_trans[idx]

            # Dividde main Steady_Mobile stratum by severity class
            if stratum == "Steady_Mobile":
                sub_key = f"Steady_Mobile_sev_{sev}"
                strata_subsets[sub_key]["gt_pose"].append(gt_p)
                strata_subsets[sub_key]["gen_pose"].append(gen_p)
                strata_subsets[sub_key]["gt_trans"].append(gt_t)
                strata_subsets[sub_key]["gen_trans"].append(gen_t)
            else:
                # Smaller strata
                strata_subsets[stratum]["gt_pose"].append(gt_p)
                strata_subsets[stratum]["gen_pose"].append(gen_p)
                strata_subsets[stratum]["gt_trans"].append(gt_t)
                strata_subsets[stratum]["gen_trans"].append(gen_t)

        for group_name, tensors in sorted(strata_subsets.items()):
            s_gt_p = torch.cat(tensors["gt_pose"], dim=1)
            s_gen_p = torch.cat(tensors["gen_pose"], dim=1)
            s_gt_t = torch.cat(tensors["gt_trans"], dim=1)
            s_gen_t = torch.cat(tensors["gen_trans"], dim=1)

            s_mpjae_rad = self.smpl_evaluator.compute_mpjae(s_gt_p, s_gen_p)
            s_mpjae_deg = s_mpjae_rad * (180.0 / np.pi)
            s_trans_mse = F.mse_loss(s_gen_t, s_gt_t).item()

            # Log pure scalars to W&B
            wandb_logs[f"eval_strata/{group_name}_mpjae"] = s_mpjae_deg
            wandb_logs[f"eval_strata/{group_name}_trans"] = s_trans_mse

        # Evaluate MPJAE and Trans MSE per sequence window
        step_size = self.cfg["windowing"].get("step_size", 45)

        # Window 0 (frames [prefix_len : prefix_len + step_size])
        w0_gt = torch.cat(
            [
                p[:, prefix_len : prefix_len + step_size]
                for p in data_dict["gt"]["pose"]
                if p.shape[1] >= prefix_len + step_size
            ],
            dim=1,
        )
        w0_gen = torch.cat(
            [
                p[:, prefix_len : prefix_len + step_size]
                for p in data_dict["gen"]["pose"]
                if p.shape[1] >= prefix_len + step_size
            ],
            dim=1,
        )
        w0_gt_trans = torch.cat(
            [
                t[:, prefix_len : prefix_len + step_size]
                for t in data_dict["gt"]["trans"]
                if t.shape[1] >= prefix_len + step_size
            ],
            dim=1,
        )
        w0_gen_trans = torch.cat(
            [
                t[:, prefix_len : prefix_len + step_size]
                for t in data_dict["gen"]["trans"]
                if t.shape[1] >= prefix_len + step_size
            ],
            dim=1,
        )

        # Window 1 (frames [prefix_len + step_size : prefix_len + 2 * step_size])
        w1_gt_list = [
            p[:, prefix_len + step_size : prefix_len + 2 * step_size]
            for p in data_dict["gt"]["pose"]
            if p.shape[1] >= prefix_len + 2 * step_size
        ]
        w1_gen_list = [
            p[:, prefix_len + step_size : prefix_len + 2 * step_size]
            for p in data_dict["gen"]["pose"]
            if p.shape[1] >= prefix_len + 2 * step_size
        ]
        w1_gt_trans_list = [
            t[:, prefix_len + step_size : prefix_len + 2 * step_size]
            for t in data_dict["gt"]["trans"]
            if t.shape[1] >= prefix_len + 2 * step_size
        ]
        w1_gen_trans_list = [
            t[:, prefix_len + step_size : prefix_len + 2 * step_size]
            for t in data_dict["gen"]["trans"]
            if t.shape[1] >= prefix_len + 2 * step_size
        ]

        # Last Window (terminal window per sequence for sequences with >= 2 windows)
        w_last_gt_list, w_last_gen_list = [], []
        w_last_gt_trans_list, w_last_gen_trans_list = [], []
        for p_gt, p_gen, t_gt, t_gen in zip(
            data_dict["gt"]["pose"], data_dict["gen"]["pose"], data_dict["gt"]["trans"], data_dict["gen"]["trans"]
        ):
            n_wins = (p_gt.shape[1] - prefix_len) // step_size
            if n_wins >= 2:
                w_start = prefix_len + (n_wins - 1) * step_size
                w_end = w_start + step_size
                w_last_gt_list.append(p_gt[:, w_start:w_end])
                w_last_gen_list.append(p_gen[:, w_start:w_end])
                w_last_gt_trans_list.append(t_gt[:, w_start:w_end])
                w_last_gen_trans_list.append(t_gen[:, w_start:w_end])

        if w0_gt.shape[1] > 0 and len(w1_gt_list) > 0:
            w0_err = self.smpl_evaluator.compute_mpjae(w0_gt, w0_gen) * (180.0 / np.pi)
            w1_err = self.smpl_evaluator.compute_mpjae(torch.cat(w1_gt_list, dim=1), torch.cat(w1_gen_list, dim=1)) * (
                180.0 / np.pi
            )
            wandb_logs["eval_metrics_mpjae/MPJAE_win0_deg"] = w0_err
            wandb_logs["eval_metrics_mpjae/MPJAE_win1_deg"] = w1_err
            wandb_logs["eval_metrics_trans/Trans_MSE_win0"] = F.mse_loss(w0_gen_trans, w0_gt_trans).item()
            wandb_logs["eval_metrics_trans/Trans_MSE_win1"] = F.mse_loss(
                torch.cat(w1_gen_trans_list, dim=1), torch.cat(w1_gt_trans_list, dim=1)
            ).item()

            if len(w_last_gt_list) > 0:
                w_last_gt = torch.cat(w_last_gt_list, dim=1)
                w_last_gen = torch.cat(w_last_gen_list, dim=1)
                w_last_err = self.smpl_evaluator.compute_mpjae(w_last_gt, w_last_gen) * (180.0 / np.pi)
                wandb_logs["eval_metrics_mpjae/MPJAE_last_win_deg"] = w_last_err

                w_last_gt_trans = torch.cat(w_last_gt_trans_list, dim=1)
                w_last_gen_trans = torch.cat(w_last_gen_trans_list, dim=1)
                wandb_logs["eval_metrics_trans/Trans_MSE_last_win"] = F.mse_loss(
                    w_last_gen_trans, w_last_gt_trans
                ).item()

        # Evaluate distributions
        if not is_overfit:
            conv_start = time.time()
            memory_data = format_and_convert(data_dict, self.cfg, self.is_joint_model, save_to_disk=False)
            print(f"  [Time] SMPL to H36M Batch Conversion: {time.time() - conv_start:.2f}s")

            metric_start = time.time()
            memory_data["out_dir"] = self.cache_dir

            dist_metrics, vis_dir = evaluate_and_plot_distributions(
                memory_data,
                self.min_z,
                self.is_joint_model,
                step_name=f"Epoch {display_epoch}",
                num_workers=self.num_workers,
            )
            print(f"  [Time] Metric Extraction & Plots: {time.time() - metric_start:.2f}s")

            self.val_epochs.append(display_epoch)
            self.floating_gt_hist.append(dist_metrics["physical_realism/mean_floating_gt"])
            self.floating_gen_hist.append(dist_metrics["physical_realism/mean_floating_gen"])
            self.foot_disp_gt_hist.append(dist_metrics["physical_realism/mean_foot_disp_gt"])
            self.foot_disp_gen_hist.append(dist_metrics["physical_realism/mean_foot_disp_gen"])

            tracking_path = plot_physical_realism_tracking(
                self.val_epochs,
                self.floating_gt_hist,
                self.floating_gen_hist,
                self.foot_disp_gt_hist,
                self.foot_disp_gen_hist,
                self.vis_dir,
            )

            # Same macro W1 (classes 0-2) + class-3 normalized energy distance as the checkpoint selection metric
            self.selection_tracker.reset()
            self.selection_tracker.add_data_dict(data_dict, self.is_joint_model)
            dist_metrics.update(self.selection_tracker.compute(prefix="eval_dist"))

            # Keep tracking plot in memory while removing raw scalar physical_realism uploads
            dist_metrics_filtered = {
                k: v
                for k, v in without_per_class_label_metrics(dist_metrics).items()
                if not k.startswith("physical_realism/")
            }
            wandb_logs.update(dist_metrics_filtered)

            # No stationary generated data at the untrained baseline -> nothing to track yet
            stat_tracking_path = None
            if "eval_stationary/Mean_Norm_Energy_Distance" in dist_metrics:
                self.stat_epochs.append(display_epoch)
                self.stat_energy_hist.append(dist_metrics["eval_stationary/Mean_Norm_Energy_Distance"])
                self.stat_floor_hist.append(dist_metrics["eval_stationary/Norm_Energy_Noise_Floor"])
                stat_tracking_path = plot_stationary_norm_energy_tracking(
                    self.stat_epochs, self.stat_energy_hist, self.stat_floor_hist, self.vis_dir
                )

            if wandb.run is not None:
                wandb_logs["eval_physical_realism/physical_realism_tracking"] = wandb.Image(str(tracking_path))
                if stat_tracking_path is not None:
                    wandb_logs["eval_stationary/norm_energy_distance_tracking"] = wandb.Image(str(stat_tracking_path))
                for img_path in vis_dir.glob("*.png"):
                    stem = img_path.stem
                    if "stationary" in stem:
                        wandb_logs[f"eval_stationary/{stem}"] = wandb.Image(str(img_path))
                    elif "sequence_length" in stem:
                        wandb_logs[f"eval_sequence_length/{stem}"] = wandb.Image(str(img_path))
                    elif "smpl" in stem:
                        wandb_logs[f"eval_smpl/{stem}"] = wandb.Image(str(img_path))
                    elif "h36m" in stem:
                        wandb_logs[f"eval_h36m/{stem}"] = wandb.Image(str(img_path))
                    else:
                        wandb_logs[f"eval_visuals/{stem}"] = wandb.Image(str(img_path))

        # Render Anchor GIFs & 1D Kinematic Plots
        gif_start = time.time()
        self.smpl_model = self.smpl_model.to(pl_module.device)
        self.h36m_regressor = self.h36m_regressor.to(pl_module.device)

        gif_paths, kin_paths = render_anchor_gifs(
            anchors=self.anchors,
            pl_module=pl_module,
            is_joint_model=self.is_joint_model,
            vis_dir=self.vis_dir,
            smpl_model=self.smpl_model,
            h36m_regressor=self.h36m_regressor,
            display_epoch=display_epoch,
            paper=self.paper_figures,
        )

        print(f"  [Time] Anchor Video & 1D Kinematic Rendering: {time.time() - gif_start:.2f}s")

        # Log visualizations to W&B
        for p, sev in zip(gif_paths, self.anchors.keys()):
            is_stratum = self.anchors[sev].get("is_stratum", not isinstance(sev, (int, np.integer)))
            caption_str = (
                f"Stratum {sev} (Epoch {display_epoch})"
                if is_stratum
                else f"Severity Class {sev} (Epoch {display_epoch})"
            )
            wandb_logs[f"eval_visuals/anchor_class_{sev}"] = wandb.Image(str(p.resolve()), caption=caption_str)

        # Log 1D kinematic signal plots
        for p, sev in zip(kin_paths, self.anchors.keys()):
            is_stratum = self.anchors[sev].get("is_stratum", not isinstance(sev, (int, np.integer)))
            caption_str = (
                f"1D Kinematics Stratum {sev} (Epoch {display_epoch})"
                if is_stratum
                else f"1D Kinematics Class {sev} (Epoch {display_epoch})"
            )
            wandb_logs[f"eval_visuals/anchor_class_{sev}_kinematics"] = wandb.Image(
                str(p.resolve()), caption=caption_str
            )

        trainer.logger.experiment.log(wandb_logs, step=trainer.global_step)

        print(f"  [Time] TOTAL Validation Routine: {time.time() - val_start_time:.2f}s\n")
