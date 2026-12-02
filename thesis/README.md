# Generative modelling of Parkinsonian gait

> The documentation of this repository, including this README, was written with the help of AI (Claude).
> Only the main logic is included: the models, the training and evaluation code and the code that runs the
> experiments. The scripts that analyse the run outputs and make the figures and tables of the thesis are left out,
> apart from a few key analyses.

Code of a master's thesis on generating walks of Parkinson's disease patients with flow matching, and on evaluating
them. It has three parts:

- a **class-conditional gait model** that continues a walk from its first 15 frames, given the UPDRS gait class
  (0-3), either in one shot or by autoregressive (AR) rollout;
- a **joint gait-severity model** that generates the class together with the motion;
- an **evaluation framework** with nine gait features, distribution distances, walking strata and reference levels.

All data come from PD-GaM, one of the cohorts of [CARE-PD](https://github.com/TaatiTeam/CARE-PD). The data are not
part of this repository; see [data/README.md](data/README.md) for how to get and prepare them.

## Names in the report and in the code

The code keeps some identifiers from earlier stages of the project. This is how they map to the names in the report.

**Gait features** (`thesis/src/utils/selection_metrics.py`)

| Code | Report |
|---|---|
| `mean_step_length` | step length |
| `mean_active_walking_speed` | walking speed |
| `mean_global_walking_speed` | mean root speed |
| `max_ankle_clearance` | foot lifting |
| `mean_cadence` | cadence |
| `mean_emos` | eMoS |
| `ankle_bradykinesia` | ankle bradykinesia |
| `spine_rigidity` | axial bradykinesia |
| `wrist_smoothness_auc` | wrist tremor |

**Walking strata** (`thesis/src/walking_strata.py`; label files and CSVs use the code names)

| Code | Report |
|---|---|
| `Steady_Mobile` | steady walking |
| `Gait_Initiation` | gait initiation |
| `Mixed_Oscillation` | variable gait |
| `Sustained_Shuffling` | shuffling |
| `Strictly_Stationary` | stationary (the stationary track) |

**Models, settings and priors**

| Code | Report |
|---|---|
| `ConditionalBaselineModel` | class-conditional gait model |
| `JointBaselineModel` | joint gait-severity model |
| `generation_mode: one_shot` / `ar_rollout` | one-shot generation / AR rollout |
| `training.alpha_label` | class-loss weight alpha (0.005 in the thesis) |
| `prior_type: standard` | the informed prior p0 that the model starts from |
| `prior_type: adaptive` | an alternative prior, tested in the ablation `adaptive_prior` |
| `representation: 3D` | axis-angle rotations (`6D`: continuous 6D rotations) |

"Baseline" in the class names is historical: both classes are the models of the thesis.

**Experiments** (the setups of the experiment overview table of the thesis)

| Experiment | Command (run from the repository root) |
|---|---|
| Prior p0 (standard prior, no network) | `python -m thesis.experiments.baselines.prior_baseline --prior_type standard` |
| Test-to-test distance | `python -m thesis.experiments.baselines.gt_noise_floor` |
| One-shot against AR rollout | `python -m thesis.experiments.main_runs.run_main --name cond_oneshot` and `--name cond_ar`, then `python -m thesis.experiments.analysis.ar_vs_oneshot` |
| Ablations | `python -m thesis.experiments.ablations.run_ablation --all` |
| Class-loss weight (preliminary runs) | `python -m thesis.experiments.main_runs.run_main --group sweep` |
| Unconditional generation | `python -m thesis.experiments.main_runs.run_main --name joint_oneshot` (its own test phase) |
| Motion with true class, class from real motion | `python -m thesis.experiments.analysis.joint_forced_eval` |
| Does the class decide stationary motion? | `python -m thesis.experiments.analysis.label_counterfactual` |
| Do the features follow the severity class? | `python -m thesis.experiments.baselines.metric_validity` |

The comments in some scripts call the main runs "Exp 1-3" and the sweep "Exp 0". These are the same experiments.

## Repository layout

All paths are relative to the `thesis/` folder.

| Path | Content |
|---|---|
| `src/run_pipeline.py` | Trains one model, picks the best checkpoint and evaluates it on the test set |
| `src/model_conditional.py`, `src/model_joint.py` | The class-conditional and the joint model |
| `src/backbone_spatiotemporal.py` | The transformer used in the thesis |
| `src/model_backbones.py` | MLP baselines, output heads and the prior sample |
| `src/dataloader.py`, `src/data_splits.py` | Datasets and the patient-exclusive split |
| `src/walking_strata.py` | The rule that labels a walk as one of five strata |
| `src/evaluate_h36m.py`, `src/evaluate_smpl.py`, `src/evaluate_distributions.py` | Gait features and distribution distances |
| `src/generate_prior.py`, `src/sample.py`, `src/callbacks.py`, `src/loss.py`, `src/paths.py` | Prior, sampling, training callbacks, loss and file locations |
| `src/utils/` | Evaluation tracks, label metrics, the selection metric, figures and rendering |
| `src/care_pd/` | Preprocessing and viewers that come from CARE-PD (see below) |
| `experiments/protocol.yaml` | The complete configuration of every run; runs only add their own overrides |
| `experiments/main_runs/`, `ablations/`, `baselines/`, `analysis/` | The experiments of the thesis |
| `data_analysis/` | Analyses of the data that shaped the project: veering, ankle threshold, split check |
| `configs/` | Two configs for development (not used by the experiments) |
| `data/` | Small data files and the [data README](data/README.md) |

## Code from CARE-PD

CARE-PD is MIT licensed; its licence text is in `thesis/src/care_pd/LICENSE`. The file headers state the same.

| File | Origin |
|---|---|
| `src/care_pd/conversion_utils.py` | Copied from CARE-PD, except `generate_smpl_in_world` (adapted) and `quat_to_scipy` (own) |
| `src/care_pd/visualize_skel_walk_func.py` | `PauseAnimation` and the joint-path definitions copied, the 3D viewer adapted |
| `src/care_pd/smpl2h36m.py`, `src/care_pd/viz_seqs.py` | Adapted from CARE-PD |
| `src/care_pd/preprocess_datasets.py` | Own code, inspired by the canonicalisation of CARE-PD |
| `data/care_pd_preprocessing/J_regressor_h36m_correct.npy` | Copied from CARE-PD |

Everything else is written for this thesis.

## Setup

Python 3.9.13 and [uv](https://docs.astral.sh/uv/). A CUDA GPU is recommended for training; the code uses it automatically when there is one.

```
uv sync
```

Run every command from the repository root with `uv run python -m ...` (or activate `.venv` first).

Training runs are logged to [Weights & Biases](https://wandb.ai). Either run `wandb login`, or set `WANDB_MODE=offline`
to log to disk only. The W&B files go to the output folder of the run unless `WANDB_DIR` is set.

### Blender (optional)

Blender is not installed by `uv sync`. It is only needed for the SMPL renderer
`src/utils/rendering/render_smpl_with_blender.py`, which is included as an example of how to render the SMPL meshes;
nothing else in the repository uses it. Install Blender separately as an application (on Windows, the installer from
[blender.org](https://www.blender.org/download/) is the easiest way). The renderer starts Blender as a subprocess, so it
needs the path of the executable: either put `blender` on your `PATH`, or pass it with `--blender`, for example:

```
python -m thesis.src.utils.rendering.render_smpl_with_blender --pkl_path thesis/data/raw/PD-GaM/PD-GaM.pkl --sequence_key <patient>__<walk> --frame_idx 15 --blender "<path to blender.exe>"
```

## Data

The data are downloaded and prepared once (details in the [data README](data/README.md)):

1. Download `PD-GaM.pkl` from CARE-PD and put it in `thesis/data/raw/PD-GaM/`.
2. Prepare it:

   ```
   python -m thesis.src.care_pd.preprocess_datasets -o thesis/data/raw/PD-GaM
   ```

3. Check that the walking-strata labels in the repository match the rule:

   ```
   python -m thesis.src.walking_strata --check
   ```

## Running

Check the setup with a tiny end-to-end run (a few minutes) before starting real runs:

```
python -m thesis.experiments.ablations.run_ablation --smoke --name ref_s0
python -m thesis.experiments.main_runs.run_main --smoke --group main
```

The experiments need no other configuration: `thesis/experiments/protocol.yaml` holds the full protocol. A run writes
its checkpoints, `test_metrics.json` (or `val_metrics.json`) and the saved test generations to
`thesis/data/processed/<run name>/`; a run whose metrics file exists is skipped and an interrupted run resumes from its
last checkpoint, so a command can be started again after a crash. The analyses write to `thesis/results/`. Run lengths
in our setup: about 2.5 hours per main run and about 20 minutes per sweep run.

To train a single model with the development config, use
`python -m thesis.src.run_pipeline --config thesis/configs/spatiotemporal_3d.yaml`.

Analyses of the data:

```
python -m thesis.data_analysis.check_data_split
python -m thesis.data_analysis.compute_ankle_height_threshold
python -m thesis.data_analysis.analyze_veering_confounder --npz <H36M version of PD-GaM>
```

The veering analysis needs the H36M version of PD-GaM that CARE-PD provides (see the data README); the others use the
prepared data.

### Checkpoints

Trained checkpoints are not part of this repository. The commands above reproduce them.

## Viewing sequences

```
python -m thesis.src.care_pd.viz_seqs -n <sequences.npz> -f h36m
python -m thesis.src.care_pd.viz_seqs --auto <run name>/h36m -f h36m --use-lbl -k <sequence key>
```

## Checking the code

```
uv run ruff format thesis
uv run ruff check thesis
uv run codespell thesis
```

## Third-party material

- **CARE-PD** code: MIT licence, see above.
- **PD-GaM data:** subject to the terms of CARE-PD and the original dataset; not redistributed here.
- **SMPL body model:** `thesis/data/care_pd_preprocessing/SMPL_NEUTRAL.pkl` is the neutral SMPL model. SMPL has its own
  licence (https://smpl.is.tue.mpg.de); check it before reusing the file.
