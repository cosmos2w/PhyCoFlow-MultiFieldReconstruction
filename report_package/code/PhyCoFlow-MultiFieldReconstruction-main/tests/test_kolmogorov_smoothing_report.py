"""Smoothing controls retain their observation contract and validation guardrail."""

from pathlib import Path

import pytest
from test_kolmogorov_physics import load_case_module


def test_filter_selection_separates_free_and_clamped_and_applies_mse_guardrail(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "cases/kolmogorov"))
    module = load_case_module("scale_smoothing_report")
    rows = []
    for control, mse, vort, observation in (
        ("identity", 1.0, 1.0, 0),
        ("lp8_free", 1.06, 0.1, 0.3),
        ("lp16_free", 1.01, 0.4, 0.1),
        ("lp8_clamped", 1.01, 0.5, 0),
        ("lp16_clamped", 1.00, 0.6, 0),
    ):
        rows.append(
            {
                "arm": "Data",
                "control": control,
                "seed": 142,
                "trajectory": 1,
                "normalized_mse": mse,
                "vorticity_relative_l2": vort,
                "observation_rms_model_units": observation,
            }
        )
    selection = module.select_smoothing_controls(rows, data_arm="Data")
    assert selection["Data"]["free"] == "lp16_free"
    assert selection["Data"]["clamped"] == "lp8_clamped"
    rows[-1]["observation_rms_model_units"] = 0.1
    with pytest.raises(ValueError, match="observation"):
        module.select_smoothing_controls(rows, data_arm="Data")
