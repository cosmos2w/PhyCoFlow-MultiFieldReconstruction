"""Validate Spatial Scale against ordinary, non-AE scalable SSS profiles."""

from copy import deepcopy
from pathlib import Path

import pytest
from helpers.coherence import _post_config

from phycoflow_reconstruction.config import load_config, validate_config
from phycoflow_reconstruction.config.load import deep_merge
from phycoflow_reconstruction.config.spatial import spatial_options
from phycoflow_reconstruction.training.scalable_prefit import _prefit_config_sha256


def _config(**settings):
    config = _post_config(Path("fields.h5"), Path("parent"))
    config["coherence"]["families"] = {}
    config = deep_merge(config, load_config("configs/defaults/scalable_anchored_coherence.yaml"))
    config["coherence"]["scalable_anchored_coherence"].update(
        scale_objective="spatial",
        spatial_s=1.0,
        spatial_r=1.0,
        spatial_c=1.0,
        spatial_weight=0.1,
        **settings,
    )
    config["dataset"].update(coordinate_dim=2, physical_measure="native_rectilinear_area")
    config["checkpointing"] = {"selection_metric": "reconstruction_mse"}
    config["evaluation"].update(external_assessment=True, preview={"enabled": False})
    return config


@pytest.mark.parametrize("deterministic", [False, True])
def test_basis_defaults_cover_all_fields_and_graph_bands_without_a_grid(deterministic):
    config = _config()
    if deterministic:
        config["model"] = {"name": "coordinate_mlp", "hidden_dim": 8, "fourier_bands": 2}
        config["observation_consistency"] = {"mode": "none", "final_clamp": False}
    scale = config["coherence"]["families"]["multiscale_spectrum"]
    scale["geometry"]["operator"] = "knn_graph"
    original = deepcopy(config)
    validate_config(config)
    options = spatial_options(config)
    assert options["spatial_operator"] == "scale_basis"
    assert options["spatial_fields"] == ["u", "v"]
    assert options["spatial_bands"] == [0, 1]
    assert config == original


def test_basis_subset_uses_configured_fem_wavelength_count():
    config = _config(spatial_fields=["v"], spatial_bands=[2, 0])
    scale = config["coherence"]["families"]["multiscale_spectrum"]
    scale["bands"] = {"wavelengths": [1.0, 0.5, 0.25]}
    validate_config(config)
    assert spatial_options(config)["spatial_bands"] == [2, 0]


def test_reference_fit_binds_the_operator_and_gradient_settings():
    config = _config()

    def identity(**kwargs):
        candidate = deepcopy(config)
        candidate["coherence"]["scalable_anchored_coherence"].update(kwargs)
        return _prefit_config_sha256(candidate, seed=42, indexes=[0], source_rollout={})

    default = identity()
    assert default == identity(spatial_operator="scale_basis", spatial_fields=["u", "v"])
    assert default != identity(spatial_fields=["v"])
    assert default != identity(spatial_bands=[1])
    assert default != identity(spatial_weight=0.25)
    config["dataset"]["grid_shape"] = [8, 10]
    fft = {"spatial_operator": "periodic_fft", "spatial_wavelength_cells": [3, 5]}
    assert identity(**fft) != identity(**fft, spatial_chunk_size=1)


@pytest.mark.parametrize("shape", [[20], [10, 20], [12, 8, 16]])
def test_periodic_fft_requires_verified_grid_and_all_axes_periodic(shape):
    config = _config(spatial_operator="periodic_fft", spatial_wavelength_cells=[3.5, 5])
    config["dataset"].update(grid_shape=shape, grid_mapping_verified=False)
    scale = config["coherence"]["families"]["multiscale_spectrum"]
    scale["geometry"].update(
        operator="knn_graph", periodic=[True] * len(shape), periods=[n / (n - 1) for n in shape]
    )
    with pytest.raises(ValueError, match="verified grid"):
        validate_config(config)
    config["dataset"]["grid_mapping_verified"] = True
    validate_config(config)
    scale["geometry"]["periodic"][-1] = False
    with pytest.raises(ValueError, match="periodic on all"):
        validate_config(config)


@pytest.mark.parametrize(
    "settings, error",
    [
        ({"spatial_operator": "unknown"}, "spatial_operator"),
        ({"spatial_fields": ["u", "u"]}, "spatial_fields"),
        ({"spatial_fields": ["w"]}, "spatial_fields"),
        ({"spatial_bands": []}, "spatial_bands"),
        ({"spatial_bands": [2]}, "spatial_bands"),
        ({"spatial_bands": [True]}, "spatial_bands"),
        ({"spatial_bands": [0, 0]}, "spatial_bands"),
        ({"spatial_wavelength_cells": [4, 6]}, "periodic_fft"),
        ({"spatial_chunk_size": 1}, "periodic_fft"),
        ({"spatial_operator": "periodic_fft", "spatial_bands": [1]}, "scale_basis"),
        ({"spatial_operator": "periodic_fft"}, "spatial_wavelength_cells"),
        ({"spatial_operator": "periodic_fft", "spatial_wavelength_cells": [4, 3]}, "bounds"),
    ],
)
def test_invalid_spatial_selections_fail_before_fitting(settings, error):
    config = _config(**settings)
    config["dataset"]["grid_shape"] = [10, 12]
    with pytest.raises(ValueError, match=error):
        validate_config(config)
