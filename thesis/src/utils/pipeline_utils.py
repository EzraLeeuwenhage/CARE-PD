"""Config loading and a helper for the outputs of the models."""

import yaml


def validate_config(cfg):
    """Checks that the config asks for a known pose representation ('3D' or '6D')."""
    valid_reps = ["3D", "6D"]
    rep = cfg["data"].get("representation")
    assert rep in valid_reps, f"[Config Error] data.representation must be one of {valid_reps}, got {rep}"


def load_config(CONFIG_PATH="thesis/configs/spatiotemporal_3d.yaml"):
    """Loads a YAML config, validates it and fills the model name into the output folder.

    Args:
        CONFIG_PATH: Path of the YAML file.
    """
    with open(CONFIG_PATH) as f:
        cfg = yaml.safe_load(f)
    validate_config(cfg)
    model_name = cfg["model"]["name"]
    cfg["paths"]["output_dir"] = cfg["paths"]["output_dir"].format(model_name=model_name)
    return cfg


def unpack_inference_outputs(outputs):
    """Safely unpacks variable-length inference outputs from conditional and joint models."""
    gen_pose = outputs[0]
    gen_trans = outputs[1]
    # Get severity tensor if it exists (Joint model)
    gen_severity = outputs[2] if len(outputs) > 2 else None
    # Get scalar severity value for logging/rendering
    y_0_prior = outputs[3] if len(outputs) > 3 else None
    # Get soft label posterior (B, num_classes) if labels were sampled (Joint model)
    label_probs = outputs[4] if len(outputs) > 4 else None
    return gen_pose, gen_trans, gen_severity, y_0_prior, label_probs
