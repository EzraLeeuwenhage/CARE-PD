import pickle
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.stats import energy_distance, ks_2samp, wasserstein_distance
import seaborn as sns
from matplotlib.colors import ListedColormap, BoundaryNorm


class DistributionComparator:
    def __init__(self, metrics_to_compare=None):
        """
        Args:
            metrics_to_compare (list): List of string metric names to compare. 
                                       If None, computes for all available metrics.
        """
        self.metrics = metrics_to_compare

    def _format_results_to_dataframe(self, results):
        rows = []
        keys = ["overall"] + sorted([k for k in results.keys() if k != "overall"])
        for sev in keys:
            for metric, distances in results[sev].items():
                rows.append({
                    "Severity": "Overall" if sev == "overall" else f"Class {sev}",
                    "Metric": metric,
                    "KS_Stat": distances["KS_Stat"],
                    "Wasserstein": distances["Wasserstein"],
                    "Norm_Wasserstein": distances["Norm_Wasserstein"]
                })
        return pd.DataFrame(rows)

    def compute_wasserstein(self, p_samples, q_samples):
        """Computes the 1-Wasserstein distance."""
        p_samples = p_samples[~np.isnan(p_samples)]
        q_samples = q_samples[~np.isnan(q_samples)]

        if len(p_samples) == 0 or len(q_samples) == 0:
            return np.nan

        return float(wasserstein_distance(p_samples, q_samples))

    def compute_standardized_wasserstein(self, p_samples, q_samples):
        """Computes 1-Wasserstein normalized by ground-truth standard deviation (z-score distance)."""
        p_clean = p_samples[~np.isnan(p_samples)]
        q_clean = q_samples[~np.isnan(q_samples)]

        if len(p_clean) == 0 or len(q_clean) == 0:
            return np.nan

        w_dist = float(wasserstein_distance(p_clean, q_clean))
        std_gt = float(np.std(p_clean))
        return w_dist / (std_gt + 1e-6) if std_gt > 1e-6 else 0.0

    def compute_standardized_energy(self, p_samples, q_samples, scale=None):
        """Computes the normalized energy distance: energy distance divided by the GT standard deviation (p = GT).

        In 1-D this is sqrt(2) times the Cramer distance (integrated squared CDF gap).
        """
        p_clean = p_samples[~np.isnan(p_samples)]
        q_clean = q_samples[~np.isnan(q_samples)]

        if len(p_clean) == 0 or len(q_clean) == 0:
            return np.nan

        scale = float(np.std(p_clean)) if scale is None else scale
        if scale <= 1e-6:
            return np.nan
        return float(energy_distance(p_clean, q_clean)) / scale

    def compute_energy_noise_floor(self, p_samples, n_splits=500, seed=0):
        """Energy distance between random halves of the GT samples, normalized by the full-GT std.

        Reference for how small the distance can get at this sample size: a generated sample that is
        indistinguishable from GT scores about this value. Samples are sorted first so the (seeded)
        Monte-Carlo estimate does not depend on the order the sequences arrive in.
        """
        p_clean = np.sort(p_samples[~np.isnan(p_samples)])
        if len(p_clean) < 4:
            return np.nan

        scale = float(np.std(p_clean))
        rng = np.random.default_rng(seed)
        half = len(p_clean) // 2
        floors = []
        for _ in range(n_splits):
            perm = rng.permutation(len(p_clean))
            floors.append(self.compute_standardized_energy(p_clean[perm[:half]], p_clean[perm[half:]], scale=scale))
        return float(np.nanmean(floors)) if not np.isnan(floors).all() else np.nan

    def compute_ks(self, p_samples, q_samples):
        """Computes the Kolmogorov-Smirnov statistic."""
        p_samples = p_samples[~np.isnan(p_samples)]
        q_samples = q_samples[~np.isnan(q_samples)]
        
        if len(p_samples) == 0 or len(q_samples) == 0:
            return np.nan
            
        stat, _ = ks_2samp(p_samples, q_samples)
        return stat

    def compare(self, gt_data, gen_data):
        """Runs full comparison between ground truth and generated data dicts."""
        from joblib import Parallel, delayed
        
        # Take the union of severities across both datasets
        all_severities = set(gt_data.keys()) | set(gen_data.keys())
        
        if self.metrics:
            eval_metrics = self.metrics
        else:
            all_m = set()
            for d in [gt_data, gen_data]:
                for s_dict in d.values():
                    all_m.update(s_dict.keys())
            eval_metrics = list(all_m)
        
        def _eval_metric(sev, metric):
            gt_samples = gt_data.get(sev, {}).get(metric, np.array([]))
            gen_samples = gen_data.get(sev, {}).get(metric, np.array([]))
            
            # compute_ks and compute_wasserstein already return np.nan if either sample is empty
            return sev, metric, {
                "KS_Stat": self.compute_ks(gt_samples, gen_samples),
                "Wasserstein": self.compute_wasserstein(gt_samples, gen_samples),
                "Norm_Wasserstein": self.compute_standardized_wasserstein(gt_samples, gen_samples)
            }

        tasks = [(sev, metric) for sev in all_severities for metric in eval_metrics]
                 
        outcomes = Parallel(n_jobs=-1, backend="threading")(
            delayed(_eval_metric)(sev, metric) for sev, metric in tasks
        )

        results = {sev: {} for sev in all_severities}
        for res in outcomes:
            if res is not None:
                sev, metric, metrics_dict = res
                results[sev][metric] = metrics_dict
                
        return results

    # ----------------------------------------
    # VISUALIZATIONS OF COMPUTATIONS
    # ----------------------------------------
    def plot_ks_ecdf(self, p_samples, q_samples, metric_name, sev_class, save_dir=None):
        """Visualizes the Empirical CDFs and the maximum vertical gap (KS Statistic)."""
        p_samples = p_samples[~np.isnan(p_samples)]
        q_samples = q_samples[~np.isnan(q_samples)]

        # Compute empirical CDF values
        x_p, y_p = np.sort(p_samples), np.arange(1, len(p_samples) + 1) / len(p_samples)
        x_q, y_q = np.sort(q_samples), np.arange(1, len(q_samples) + 1) / len(q_samples)

        # Evaluate both ECDFs across all unique points to find the max gap
        x_all = np.sort(np.concatenate([x_p, x_q]))
        cdf_p = np.searchsorted(x_p, x_all, side='right') / len(x_p)
        cdf_q = np.searchsorted(x_q, x_all, side='right') / len(x_q)
        
        gaps = np.abs(cdf_p - cdf_q)
        max_idx = np.argmax(gaps)
        ks_stat = gaps[max_idx]
        ks_x = x_all[max_idx]

        plt.figure(figsize=(8, 5))
        plt.step(x_p, y_p, label='Ground Truth (GT)', where='post', color='cornflowerblue', linewidth=2)
        plt.step(x_q, y_q, label='Generated (Gen)', where='post', color='salmon', linewidth=2)
        
        # get maximum gap
        plt.plot([ks_x, ks_x], [cdf_p[max_idx], cdf_q[max_idx]], color='red', linestyle='--', linewidth=2, 
                 label=f'KS Statistic (Max Gap): {ks_stat:.4f}')

        # Visually show the tail limitation if severe 
        max_gt = np.max(x_p)
        if np.max(x_q) > max_gt * 1.5:
            plt.axvspan(max_gt, np.max(x_q), color='grey', alpha=0.15, label='Tail Blindspot (Ignored by KS)')

        plt.title(f'KS Statistic (ECDF Max Gap): {metric_name}\nClass: {sev_class}', fontweight='bold')
        plt.xlabel(metric_name)
        plt.ylabel('Cumulative Probability')
        plt.legend(loc="lower right")
        plt.grid(alpha=0.3)
        plt.tight_layout()

        if save_dir:
            out_path = Path(save_dir) / "KS_ECDF"
            out_path.mkdir(parents=True, exist_ok=True)
            plt.savefig(out_path / f"ks_{metric_name}_cls_{sev_class}.png", dpi=300)
        else:
            plt.show()
        plt.close()

    def plot_wasserstein_transport(self, p_samples, q_samples, metric_name, sev_class, save_dir=None):
        """Visualizes the 1-Wasserstein distance as the integrated area between empirical CDFs."""
        p_samples = p_samples[~np.isnan(p_samples)]
        q_samples = q_samples[~np.isnan(q_samples)]

        if len(p_samples) == 0 or len(q_samples) == 0:
            return

        x_p = np.sort(p_samples)
        x_q = np.sort(q_samples)

        x_all = np.sort(np.unique(np.concatenate([x_p, x_q])))
        cdf_p = np.searchsorted(x_p, x_all, side='right') / len(x_p)
        cdf_q = np.searchsorted(x_q, x_all, side='right') / len(x_q)

        w_dist = float(wasserstein_distance(p_samples, q_samples))

        plt.figure(figsize=(8, 5))
        plt.step(x_all, cdf_p, label='Ground Truth (GT)', where='post', color='cornflowerblue', linewidth=2)
        plt.step(x_all, cdf_q, label='Generated (Gen)', where='post', color='salmon', linewidth=2)

        plt.fill_between(x_all, cdf_p, cdf_q, step='post', color='mediumaquamarine', alpha=0.4,
                         label=f'Transport Work Area (W1={w_dist:.4f})')

        plt.title(f'1-Wasserstein Optimal Transport Area: {metric_name}\nClass: {sev_class}', fontweight='bold')
        plt.xlabel(metric_name)
        plt.ylabel('Cumulative Probability')
        plt.legend(loc="lower right")
        plt.grid(alpha=0.3)
        plt.tight_layout()

        if save_dir:
            out_path = Path(save_dir) / "Wasserstein_Transport"
            out_path.mkdir(parents=True, exist_ok=True)
            plt.savefig(out_path / f"wasserstein_{metric_name}_cls_{sev_class}.png", dpi=300)
        else:
            plt.show()
        plt.close()