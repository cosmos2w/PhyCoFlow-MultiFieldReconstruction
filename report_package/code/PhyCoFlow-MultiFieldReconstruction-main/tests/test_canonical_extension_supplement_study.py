"""Validation-only smoothing selection, then paired supplementary test release."""

import json

from test_canonical_extension_numerics import case_module
from test_canonical_extension_post import source_experiment


def test_supplement_locks_filter_before_test_without_relabeling_it_coherence(tmp_path):
    run = case_module("canonical_extension", "supplement_study").run_supplement_source
    exp = source_experiment(tmp_path, temporal_ratio=2)
    settings = {
        "steps": 1,
        "lr": 0.0001,
        "validate_every": 1,
        "checkpoint_every": 1,
        "calibration_batches": 1,
        "weights": [0.01],
        "arms": {"ks": ["A"]},
        "baseline_max_interpolation_ratio": 0.5,
        "development_mse_tolerance": 0.05,
        "evaluation_draws": 1,
        "auxiliary": {
            "ks_lag_steps": [1, 3],
            "ks_band_edges": [0.05, 0.5, 1.0, 2.0],
            "ks_floor": 1e-15,
            "ks_support_fraction": 1e-10,
            "ks_spatial_grid": 32,
            "ks_topology_slices": 3,
        },
    }
    selection = tmp_path / "selection.json"
    case_module("canonical_extension", "study").run_source(exp, settings, selection, screen=True)
    supplementary = {
        "common_grids": {"ks": [16, 32]},
        "smooth_grids": {"ks": [16, 32]},
        "mse_tolerance": 0.05,
        "draws": 1,
        "include_fourier_cubic": True,
    }
    filter_path = tmp_path / "filter.json"
    result = run(exp, supplementary, selection, filter_path, screen=True)
    assert result["complete"] is True and result["confirmation_claim"] is False
    assert result["selected_filter_grid"] in (16, 32)
    assert {"Base", "Data", "A", "Data+Smoothing", "FourierCubic"} == set(result["evaluations"])
    assert json.loads(filter_path.read_text())["split"] == "validation"
    assert json.loads(filter_path.read_text())["coherence_specialist"] is False
    original = filter_path.read_bytes()
    assert run(exp, supplementary, selection, filter_path, screen=True) == result
    assert filter_path.read_bytes() == original
    exp.data.close()
