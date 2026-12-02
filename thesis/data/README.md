# Data

The thesis uses one dataset, **PD-GaM**, one of the cohorts of [CARE-PD](https://github.com/TaatiTeam/CARE-PD). The
recordings are not part of this repository and have to be downloaded (see "Getting the data"). The small files that the
code needs are included.

## PD-GaM

PD-GaM is a video-based gait dataset of people with Parkinson's disease. The motion was estimated from RGB video and is
stored as SMPL parameters at 30 frames per second.

| | |
|---|---|
| Patients | 30 |
| Walks | 1701 |
| Mean age | 54.1 ± 8.1 years |
| Sex | 56.7 % male |
| Label | UPDRS gait score of each walk |

| UPDRS gait class | Meaning | Walks | Used in the thesis |
|---|---|---|---|
| 0 | normal gait | 783 | 781 |
| 1 | slight gait impairment | 635 | 635 |
| 2 | moderate gait impairment | 248 | 247 |
| 3 | severe gait impairment | 35 | 33 |

One class-3 walk has only 20 frames and is dropped when the data are prepared, so the prepared file holds 1700 walks.
When the datasets are built, walks shorter than 60 frames (one training window) are dropped too. The 1696 walks that
remain, from all 30 patients, are the ones used in the thesis.

## Getting the data

1. Get `PD-GaM.pkl` from CARE-PD, either from their Dataverse or from Hugging Face
   (`huggingface-cli download vida-adl/CARE-PD --repo-type dataset --local-dir ./assets/datasets`). Access is governed
   by the CARE-PD terms.
2. Put it in `thesis/data/raw/PD-GaM/`.
3. Prepare it (from the repository root):

   ```
   python -m thesis.src.care_pd.preprocess_datasets -o thesis/data/raw/PD-GaM
   ```

   This writes `3D_SMPL/PD-GaM_3D_SMPL_rot_trans_canonical.npz` (axis-angle, used by the thesis) and
   `6D_SMPL/PD-GaM_6D_SMPL_rot_trans_canonical.npz` (6D rotations) next to the `.pkl`, and checks them against the source.
   Add `--skip_val` to skip that check.

The veering analysis (`thesis/data_analysis/analyze_veering_confounder.py`) reads the H36M version of PD-GaM that CARE-PD
provides in its `h36m` data. It is not needed for anything else.

## Folder contents

| Path | Content | In the repository |
|---|---|---|
| `care_pd_preprocessing/J_regressor_h36m_correct.npy` | Regressor from SMPL vertices to the 17 H36M joints, copied from CARE-PD | yes |
| `care_pd_preprocessing/SMPL_NEUTRAL.pkl` | The neutral SMPL body model (see its [licence](https://smpl.is.tue.mpg.de)) | yes |
| `care_pd_preprocessing/smpl_faces.npy` | Faces of the SMPL mesh, for rendering | yes |
| `metadata/pd_gam_labels.json` | UPDRS gait class of each walk | yes |
| `metadata/walking_strata_labels_200f.json` | Walking stratum of the first 200 frames of each recording | yes |
| `raw/PD-GaM/` | `PD-GaM.pkl` and the prepared `3D_SMPL/` and `6D_SMPL/` files | no, see above |
| `processed/` | Outputs of the runs: checkpoints, metrics, saved generations | no |

## Format of the prepared data

The `.npz` file holds two arrays per walk:

- `<key>`: the pose, shape `(T, 24, 3)`, float32. These are the axis-angle rotations of the 24 SMPL joints (the root
  orientation is joint 0). In the 6D file the last dimension is 6.
- `<key>_trans`: the root position in metres, shape `(T, 3)`, with the y axis pointing up and the walk on the x-z plane.

The key is `<patient>__<walk>`, for example `007__007-13-000661_wid00_0`; the part before `__` is the patient, which is
what the split is made on. The walks are canonicalised (floor-aligned) by the preprocessing.

## Metadata

- `pd_gam_labels.json` holds `key_to_severity` and `severity_to_keys`. Recreate it from `PD-GaM.pkl` with
  `python -m thesis.data.metadata.load_severity_labels`.
- `walking_strata_labels_200f.json` maps each recording to one of five walking strata, by the rule in
  `thesis/src/walking_strata.py`. Check it with `python -m thesis.src.walking_strata --check`, or recreate it with
  `python -m thesis.src.walking_strata`. The file labels all 1700 recordings; the thesis uses the 1696 of at least 60
  frames:

  | Stratum (code name) | All 1700 recordings | The 1696 used |
  |---|---|---|
  | `Steady_Mobile` | 797 | 794 |
  | `Gait_Initiation` | 500 | 500 |
  | `Mixed_Oscillation` | 329 | 329 |
  | `Sustained_Shuffling` | 43 | 43 |
  | `Strictly_Stationary` | 31 | 30 |

## Split

The data are split by patient, so that no patient is in two sets, and so that every set contains all walking strata and
all classes. The split is made by `compute_patient_stratified_splits` (`thesis/src/data_splits.py`) with seed 42 and
aims at 70 % train, 10 % eval and 20 % test of the sequences:

| Set | Patients | Sequences |
|---|---|---|
| Train | 21 | 1195 |
| Eval | 3 | 168 (plus 13 copied from test, see below) |
| Test | 6 | 333 |

Class 3 is held by only two patients, one in train and one in test. The 13 class-3 test sequences are therefore also
copied into eval, for monitoring only (they are not used to select checkpoints). Print the table and check for leakage with
`python -m thesis.data_analysis.check_data_split`.
