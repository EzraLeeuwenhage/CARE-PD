"""Prior-only baseline: the informed prior through the exact test pipeline, without a network.

`PriorOnlyModel` skips the ODE, so each "generated" sequence is the GT prefix followed by the prior sample x0,
mapped to physical space by the model's own inference code (denormalisation and velocity integration).
The labels are the GT labels (conditional path), so this is a motion-only baseline. `--prior_type` selects
the standard or the adaptive prior.

Output: thesis/results/prior_baseline/<name>/test_metrics.json (and the usual test plots).

Usage: python -m thesis.experiments.baselines.prior_baseline [--config PATH] [--prior_type standard|adaptive]
"""

import argparse
from pathlib import Path

import pytorch_lightning as pl

from thesis.experiments.common import DEFAULT_CONFIG, get_device, load_protocol_config, results_dir
from thesis.src.dataloader import get_dataloader
from thesis.src.model_conditional import ConditionalBaselineModel
from thesis.src.run_pipeline import run_test_evaluation, save_scalar_metrics


class PriorOnlyModel(ConditionalBaselineModel):
    """Returns the ODE input unchanged: prefix frames + informed prior x0 for the target frames."""

    def solve_ODE(self, x_tau, *args, **kwargs):
        """Returns the input state unchanged: there is no integration."""
        return x_tau


def main():
    """Evaluates the prior-only baseline on the test set and writes its metrics."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--prior_type", default=None, choices=["standard", "adaptive"])
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    cfg = load_protocol_config(args.config)  # conditional, one-shot reference protocol
    if args.prior_type is not None:
        cfg["training"]["prior_type"] = args.prior_type

    name = f"prior_only_{cfg['training'].get('prior_type', 'standard')}"
    out_dir = results_dir("prior_baseline") / name
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg["paths"]["output_dir"] = str(out_dir)
    print(f"[Prior Baseline] {name} -> {out_dir}")

    pl.seed_everything(args.seed, workers=True)
    train_loader = get_dataloader(cfg, mode="train")
    normalizer = train_loader.dataset.normalizer
    test_loader = get_dataloader(cfg, mode="test", normalizer=normalizer)
    cfg["normalizer"] = normalizer

    device = get_device()
    model = PriorOnlyModel(cfg).to(device).eval()
    metrics, _ = run_test_evaluation(
        model, test_loader, cfg, is_joint_model=False, device=device, desc=f"Prior-only test set ({name})"
    )
    save_scalar_metrics(metrics, Path(out_dir) / "test_metrics.json")


if __name__ == "__main__":
    main()
