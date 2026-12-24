"""Engineering-sized end-to-end development selection and held-out evaluation."""

import json

from test_canonical_extension_numerics import case_module
from test_canonical_extension_post import source_experiment


def test_development_selection_is_locked_before_test_and_reused_on_resume(tmp_path):
    run = case_module("canonical_extension", "study").run_source
    exp = source_experiment(tmp_path)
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
    result = run(exp, settings, selection, screen=True)
    assert result["complete"] is True and result["confirmation_claim"] is False
    locked = selection.read_bytes()
    assert json.loads(locked)["selection"]["split"] == "validation"
    assert {"Interpolation", "Native", "Base", "Data", "A"} == set(result["evaluations"])
    assert run(exp, settings, selection, screen=True) == result
    assert selection.read_bytes() == locked
    exp.data.close()
