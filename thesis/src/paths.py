"""Locations of the model files and datasets used by the code, relative to the repository root.

Run all scripts from the repository root. The experiment configs (YAML) set their own data paths.
"""

# SMPL body model and the SMPL mesh -> Human3.6M joint regressor
SMPL_MODEL_PATH = "thesis/data/care_pd_preprocessing/SMPL_NEUTRAL.pkl"
H36M_REGRESSOR_PATH = "thesis/data/care_pd_preprocessing/J_regressor_h36m_correct.npy"

# PD-GaM: the downloaded file and the canonicalised files made by thesis.src.care_pd.preprocess_datasets
PD_GAM_PKL_PATH = "thesis/data/raw/PD-GaM/PD-GaM.pkl"
CANONICAL_3D_PATH = "thesis/data/raw/PD-GaM/3D_SMPL/PD-GaM_3D_SMPL_rot_trans_canonical.npz"
CANONICAL_6D_PATH = "thesis/data/raw/PD-GaM/6D_SMPL/PD-GaM_6D_SMPL_rot_trans_canonical.npz"

# Metadata: severity score per walk and walking stratum of each recording's evaluated window
SEVERITY_LABELS_PATH = "thesis/data/metadata/pd_gam_labels.json"
STRATA_LABELS_PATH = "thesis/data/metadata/walking_strata_labels_200f.json"
