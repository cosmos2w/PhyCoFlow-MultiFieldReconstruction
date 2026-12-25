"""Fit the Active Emulsion 256 × 256 Spatial Scale profiles."""

from __future__ import annotations

import sys
from pathlib import Path

CASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CASE_DIR.parents[1]))

from scripts.posttraining import fit_spatial_scale as shared

fit_coefficients = shared.fit_coefficients


def validate_profile(config):
    """Check the composition and rollout conventions of the two AE profiles."""
    dataset = config["dataset"]
    if (
        config["case"] != "active_emulsion"
        or dataset.get("grid_shape") != [256, 256]
        or dataset.get("field_names") != ["phi", "vx", "vy"]
    ):
        raise ValueError("Active Emulsion requires a periodic 256x256 [phi, vx, vy] grid")
    augmentation = dataset.get("augmentation")
    if augmentation and augmentation.get("vector_fields") != ["vx", "vy"]:
        raise ValueError("Active Emulsion augmentation requires vector_fields=[vx, vy]")
    if config["model"]["name"] == "latent_fm" and (
        config["model"].get("conditioning_mode", "local_raster") != "local_raster"
        or config["rollout"]["solver"] != "euler"
        or config["observation_consistency"]["mode"] != "native"
        or not config["observation_consistency"].get("final_clamp")
    ):
        raise ValueError("Active Emulsion Latent FM requires native Euler with final clamp")


def fit_config(profile, source, seed, overrides, *, case_dir=None):
    config = shared.fit_config(profile, source, seed, overrides, case_dir=case_dir or CASE_DIR)
    if config["model"]["name"] != shared.load_config(profile)["model"]["name"]:
        raise ValueError("Parent model does not match the Spatial Scale profile")
    validate_profile(config)
    return config


def main(argv=None):
    shared.main(argv, configure=fit_config, default_samples=91)


if __name__ == "__main__":
    main()
