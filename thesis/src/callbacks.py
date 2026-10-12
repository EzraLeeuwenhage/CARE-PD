import numpy as np
from pathlib import Path
from collections import defaultdict
import random
import time

import torch
import torch.nn.functional as F
import wandb
import pytorch_lightning as pl
from pytorch_lightning.callbacks import Callback
from smplx.body_models import SMPL

from thesis.src.model_backbones import generate_x0
from thesis.src.generate_prior import generate_label_prior
from thesis.src.sample import generate_trajectories
from thesis.src.evaluate_smpl import SMPLEvaluator
from thesis.src.utils.pipeline_utils import (
    format_and_convert, 
    evaluate_and_plot_distributions, 
    render_anchor_gifs,
)
from thesis.src.utils.visualization_utils import plot_physical_realism_tracking


class EpochAndValPrintCallback(Callback):
    """Custom callback to print train and val metrics at specified epoch intervals."""
    def __init__(self, train_interval, val_interval):
        super().__init__()
        self.train_interval = train_interval
        self.val_interval = val_interval

    def on_train_epoch_end(self, trainer, pl_module):
        epoch = trainer.current_epoch + 1
        if epoch % self.train_interval == 0:
            loss = trainer.callback_metrics.get("train/loss_total")
            loss_val = f"{loss.item():.4f}" if loss is not None else "N/A"
            
            # Fetch current learning rate from optimizer
            current_lr = trainer.optimizers[0].param_groups[0]['lr']
            print(f"Epoch {epoch:03d} | Train Loss: {loss_val} | LR: {current_lr:.2e}")

    def on_validation_epoch_end(self, trainer, pl_module):
        epoch = trainer.current_epoch + 1
        if epoch % self.val_interval == 0:
            mpjae = trainer.callback_metrics.get("val/mpjae_deg")
            mpjae_val = f"{mpjae.item():.2f}" if mpjae is not None else "N/A"
            trans_mse = trainer.callback_metrics.get("val/trans_mse")
            trans_mse_val = f"{trans_mse.item():.4f}" if trans_mse is not None else "N/A"
            print(f"Epoch {epoch:03d} | Val MPJAE: {mpjae_val} deg | Val Trans MSE: {trans_mse_val}")


class WandBEvaluationCallback(Callback):
    """Evaluates generated distributions and renders visualizations/ example sequence GIFs."""
    def __init__(self, cfg, eval_interval=50):
        super().__init__()
        self.cfg = cfg
        self.eval_interval = eval_interval
        self.is_joint_model = cfg['model'].get('is_joint_model', False)
        self.gen_mode = cfg['model'].get('generation_mode', 'ar_rollout')
        self.anchors = {}
        self.min_z = cfg['windowing'].get('min_z_travel', 0.5)
        self.num_workers = cfg['training'].get('num_workers', 4)
        
        self.val_epochs = []
        self.floating_gen_hist = []
        self.floating_gt_hist = []
        self.foot_disp_gen_hist = []
        self.foot_disp_gt_hist = []
        
        self.cache_dir = Path(cfg['paths']['output_dir']) / "wandb_eval_cache"
        self.vis_dir = self.cache_dir / "visualizations"
        self.vis_dir.mkdir(parents=True, exist_ok=True)
        
        self.smpl_model = SMPL(model_path='thesis/data/care_pd_preprocessing/SMPL_NEUTRAL.pkl', num_betas=10).eval()
        self.h36m_regressor = torch.tensor(np.load('thesis/data/care_pd_preprocessing/J_regressor_h36m_correct.npy'), dtype=torch.float32)
        self.smpl_evaluator = SMPLEvaluator(fps=30, num_workers=self.num_workers)

    def _sample_anchors(self, trainer, pl_module):
        """Samples and caches stratified anchors (single anchor in overfit mode, up to 5 in standard mode)."""
        val_loader = trainer.val_dataloaders
        if isinstance(val_loader, list): 
            val_loader = val_loader[0]

        is_overfit = self.cfg['training'].get('overfit_severity_class', -1) >= 0
        target_overfit_sev = self.cfg['training'].get('overfit_severity_class', 0)

        if is_overfit:
            print(f"\n[W&B Callback] Sampling Overfit Anchor Sequence (Class {target_overfit_sev})...")
        else:
            print("\n[W&B Callback] Sampling 5 Stratified Anchor Sequences (4 Mobile, 1 Stationary)...")

        candidates_by_class = defaultdict(list)
        mobile_candidates = defaultdict(list)
        stationary_candidates = []
        all_candidates = []

        for batch in val_loader:
            batch_size = batch['severity'].shape[0]
            for batch_idx in range(batch_size):
                sev_val = int(batch['severity'][batch_idx].item())
               
                single_sequence = {
                    k: (v[batch_idx:batch_idx+1].cpu() if torch.is_tensor(v) 
                        else (v[batch_idx] if isinstance(v, list) else v))
                    for k, v in batch.items()
                }
                l = single_sequence['seq_len'][0].item()
                raw_trans_seq = single_sequence['trans'][0, :l]

                # Map to physical coordinates before calculating travel displacement
                if getattr(pl_module, 'normalize', False) and pl_module.normalizer is not None:
                    phys_trans = pl_module.normalizer.denormalize_trans(raw_trans_seq)
                else:
                    phys_trans = raw_trans_seq

                # Compute true net physical displacement
                if getattr(pl_module, 'root_representation', 'absolute') == 'velocity':
                    displacement = torch.sum(phys_trans, dim=0)
                else:
                    displacement = phys_trans[-1] - phys_trans[0]
                displacement = float(torch.norm(displacement).item())

                single_sequence['displacement'] = displacement
                all_candidates.append(single_sequence)
                candidates_by_class[sev_val].append(single_sequence)

                if displacement >= self.min_z:
                    mobile_candidates[sev_val].append(single_sequence)
                else:
                    stationary_candidates.append(single_sequence)
                
        targets = {}
        used_keys = set()

        def get_seq_key(seq_dict):
            k = seq_dict.get('key', seq_dict.get('seq_key', None))
            if isinstance(k, list):
                return k[0]
            return str(k)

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
            # Standard mode: sample classes 0-3 with class-preserving fallback
            for c in [0, 1, 2, 3]:
                avail_mobile = [s for s in mobile_candidates[c] if get_seq_key(s) not in used_keys]
                avail_class = [s for s in candidates_by_class[c] if get_seq_key(s) not in used_keys]

                if avail_mobile:
                    chosen = random.choice(avail_mobile)
                elif avail_class:
                    print(f"  [Warning] No mobile sequence with disp >= {self.min_z}m for Class {c}; using low-disp sample from Class {c}.")
                    chosen = random.choice(avail_class)
                else:
                    # Fallback to any remaining unused sequence
                    avail_any = [s for s in all_candidates if get_seq_key(s) not in used_keys]
                    if avail_any:
                        print(f"  [Warning] No sequence found for Class {c}; falling back to available unused sequence.")
                        chosen = random.choice(avail_any)
                    else:
                        print(f"  [Warning] Exhausted sequences; reusing candidate for Class {c}.")
                        chosen = random.choice(all_candidates) if all_candidates else None

                if chosen is not None:
                    targets[c] = chosen
                    used_keys.add(get_seq_key(chosen))

            # Sample stationary anchor guaranteeing key exclusion
            available_stationary_sequences = [s for s in stationary_candidates if get_seq_key(s) not in used_keys]
            if available_stationary_sequences:
                chosen_stationary = random.choice(available_stationary_sequences)
            else:
                # If all strictly stationary sequences are already used, pick the candidate with the lowest displacement
                avail_remaining = [s for s in all_candidates if get_seq_key(s) not in used_keys]
                if avail_remaining:
                    chosen_stationary = min(avail_remaining, key=lambda s: s.get('displacement', float('inf')))
                    print(f"  [Notice] All strictly stationary sequences were assigned; selecting lowest-displacement unused candidate ({chosen_stationary['displacement']:.2f}m) for Stationary.")
                elif stationary_candidates:
                    print("  [Warning] Dataset exhausted; reusing stationary sequence.")
                    chosen_stationary = random.choice(stationary_candidates)
                else:
                    chosen_stationary = None
                    print("  [Warning] No stationary sequence found in val_loader.")

            if chosen_stationary is not None:
                targets["stationary"] = chosen_stationary
                used_keys.add(get_seq_key(chosen_stationary))

        for sev_key, cand in targets.items():
            disp_val = cand.get('displacement', 0.0)
            single_sequence = {
                k: v.to(pl_module.device) if torch.is_tensor(v) else v 
                for k, v in cand.items() if k != 'displacement'
            }
            
            # Generate and store a fixed random seed
            seed = random.randint(0, 1024)
            gen = torch.Generator(device=pl_module.device).manual_seed(seed)
            
            # Pre-compute x_0 for one-shot, keep None for AR rollout
            x_0 = None
            if self.gen_mode == 'one_shot':
                x_0 = generate_x0(
                    single_sequence, pl_module.prefix_len, pl_module.prior_noise_scale, 
                    generator=gen, use_cumsum=getattr(pl_module, 'use_cumsum_prior', False),
                    normalize=getattr(pl_module, 'normalize', False)
                )
                
            y_0 = generate_label_prior(1, self.cfg['model'].get('num_classes', 4), pl_module.device, generator=gen)

            self.anchors[sev_key] = {
                "batch": single_sequence,
                "seed": seed,
                "x_0": x_0,
                "y_0": y_0
            }
            label_name = f"Severity Class {sev_key}" if isinstance(sev_key, int) else "Stationary"
            print(f"  -> Locked Random Anchor (Seed {seed}) for {label_name}")
            print(f"  ----> Key: {single_sequence['key']} - #Frames: {single_sequence['seq_len']} - Net Disp: {disp_val:.2f}m")

    def on_validation_epoch_end(self, trainer, pl_module):
        if trainer.sanity_checking: return
        
        epoch = trainer.current_epoch + 1
        is_baseline = (trainer.global_step == 0)
        
        if not is_baseline and epoch % self.eval_interval != 0:
            return
        
        val_start_time = time.time()
        
        if not self.anchors:
            self._sample_anchors(trainer, pl_module)
        
        display_epoch = 0 if is_baseline else epoch
        print(f"\n--- [W&B Callback] Running Validation (Epoch {display_epoch}) ---")

        val_loader = trainer.val_dataloaders[0] if isinstance(trainer.val_dataloaders, list) else trainer.val_dataloaders
        
        gen_start = time.time()
        data_dict = generate_trajectories(
            model=pl_module, dataloader=val_loader, 
            num_steps=self.cfg['sampling']['num_steps'], device=pl_module.device, 
            max_batches=self.cfg['training'].get('eval_batches', -1),
            desc=f"W&B Eval Ep {display_epoch}", is_joint_model=self.is_joint_model,
        )
        print(f"  [Time] Trajectory Generation: {time.time() - gen_start:.2f}s")

        is_overfit = self.cfg['training'].get('overfit_severity_class', -1) >= 0

        # Compute MPJAE and Translation MSE on generated target frames
        prefix_len = self.cfg['windowing']['prefix_length']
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

        if self.gen_mode == 'ar_rollout':
            step_size = self.cfg['windowing'].get('step_size', 45)

            # Window 0 (frames [prefix_len : prefix_len + step_size])
            w0_gt = torch.cat([p[:, prefix_len:prefix_len + step_size] for p in data_dict["gt"]["pose"] if p.shape[1] >= prefix_len + step_size], dim=1)
            w0_gen = torch.cat([p[:, prefix_len:prefix_len + step_size] for p in data_dict["gen"]["pose"] if p.shape[1] >= prefix_len + step_size], dim=1)
            w0_gt_trans = torch.cat([t[:, prefix_len:prefix_len + step_size] for t in data_dict["gt"]["trans"] if t.shape[1] >= prefix_len + step_size], dim=1)
            w0_gen_trans = torch.cat([t[:, prefix_len:prefix_len + step_size] for t in data_dict["gen"]["trans"] if t.shape[1] >= prefix_len + step_size], dim=1)

            # Window 1 (frames [prefix_len + step_size : prefix_len + 2 * step_size])
            w1_gt_list = [p[:, prefix_len + step_size:prefix_len + 2 * step_size] for p in data_dict["gt"]["pose"] if p.shape[1] >= prefix_len + 2 * step_size]
            w1_gen_list = [p[:, prefix_len + step_size:prefix_len + 2 * step_size] for p in data_dict["gen"]["pose"] if p.shape[1] >= prefix_len + 2 * step_size]
            w1_gt_trans_list = [t[:, prefix_len + step_size:prefix_len + 2 * step_size] for t in data_dict["gt"]["trans"] if t.shape[1] >= prefix_len + 2 * step_size]
            w1_gen_trans_list = [t[:, prefix_len + step_size:prefix_len + 2 * step_size] for t in data_dict["gen"]["trans"] if t.shape[1] >= prefix_len + 2 * step_size]

            # Last Window (terminal window per sequence for sequences with >= 2 windows)
            w_last_gt_list, w_last_gen_list = [], []
            w_last_gt_trans_list, w_last_gen_trans_list = [], []
            for p_gt, p_gen, t_gt, t_gen in zip(data_dict["gt"]["pose"], data_dict["gen"]["pose"], data_dict["gt"]["trans"], data_dict["gen"]["trans"]):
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
                w1_err = self.smpl_evaluator.compute_mpjae(torch.cat(w1_gt_list, dim=1), torch.cat(w1_gen_list, dim=1)) * (180.0 / np.pi)
                wandb_logs["eval_metrics_mpjae/MPJAE_win0_deg"] = w0_err
                wandb_logs["eval_metrics_mpjae/MPJAE_win1_deg"] = w1_err
                wandb_logs["eval_metrics_trans/Trans_MSE_win0"] = F.mse_loss(w0_gen_trans, w0_gt_trans).item()
                wandb_logs["eval_metrics_trans/Trans_MSE_win1"] = F.mse_loss(torch.cat(w1_gen_trans_list, dim=1), torch.cat(w1_gt_trans_list, dim=1)).item()

                if len(w_last_gt_list) > 0:
                    w_last_gt = torch.cat(w_last_gt_list, dim=1)
                    w_last_gen = torch.cat(w_last_gen_list, dim=1)
                    w_last_err = self.smpl_evaluator.compute_mpjae(w_last_gt, w_last_gen) * (180.0 / np.pi)
                    wandb_logs["eval_metrics_mpjae/MPJAE_last_win_deg"] = w_last_err

                    w_last_gt_trans = torch.cat(w_last_gt_trans_list, dim=1)
                    w_last_gen_trans = torch.cat(w_last_gen_trans_list, dim=1)
                    wandb_logs["eval_metrics_trans/Trans_MSE_last_win"] = F.mse_loss(w_last_gen_trans, w_last_gt_trans).item()

        # Evaluate distributions
        if not is_overfit:
            conv_start = time.time()
            memory_data = format_and_convert(data_dict, self.cfg, self.is_joint_model, save_to_disk=False)
            print(f"  [Time] SMPL to H36M Batch Conversion: {time.time() - conv_start:.2f}s")

            metric_start = time.time()
            memory_data["out_dir"] = self.cache_dir
            
            dist_metrics, vis_dir = evaluate_and_plot_distributions(
                memory_data, self.min_z, self.is_joint_model, step_name=f"Epoch {display_epoch}", num_workers=self.num_workers
            )
            print(f"  [Time] Metric Extraction & Plots: {time.time() - metric_start:.2f}s")

            self.val_epochs.append(display_epoch)
            self.floating_gt_hist.append(dist_metrics["physical_realism/mean_floating_gt"])
            self.floating_gen_hist.append(dist_metrics["physical_realism/mean_floating_gen"])
            self.foot_disp_gt_hist.append(dist_metrics["physical_realism/mean_foot_disp_gt"])
            self.foot_disp_gen_hist.append(dist_metrics["physical_realism/mean_foot_disp_gen"])

            tracking_path = plot_physical_realism_tracking(
                self.val_epochs, self.floating_gt_hist, self.floating_gen_hist,
                self.foot_disp_gt_hist, self.foot_disp_gen_hist, self.vis_dir
            )

            # Keep tracking plot in memory while removing raw scalar physical_realism uploads
            dist_metrics_filtered = {k: v for k, v in dist_metrics.items() if not k.startswith("physical_realism/")}
            wandb_logs.update(dist_metrics_filtered)

            if wandb.run is not None:
                wandb_logs["eval_physical_realism/physical_realism_tracking"] = wandb.Image(str(tracking_path))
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
            display_epoch=display_epoch
        )

        print(f"  [Time] Anchor Video & 1D Kinematic Rendering: {time.time() - gif_start:.2f}s")

        # Log visualizations to W&B 
        for p, sev in zip(gif_paths, self.anchors.keys()):
            wandb_logs[f"eval_visuals/anchor_class_{sev}"] = wandb.Image(
                str(p.resolve()),
                caption=f"Severity Class {sev} (Epoch {display_epoch})"
            )

        # Log 1D kinematic signal plots
        for p, sev in zip(kin_paths, self.anchors.keys()):
            wandb_logs[f"eval_visuals/anchor_class_{sev}_kinematics"] = wandb.Image(
                str(p.resolve()),
                caption=f"1D Kinematics Class {sev} (Epoch {display_epoch})"
            )

        trainer.logger.experiment.log(wandb_logs, step=trainer.global_step)

        print(f"  [Time] TOTAL Validation Routine: {time.time() - val_start_time:.2f}s\n")