"""Static/momentum component balances use training gradients, not held-out metrics."""

from pathlib import Path

import pytest
from test_kolmogorov_physics import load_case_module


def test_component_presets_correct_raw_gradient_imbalance_without_amplifying_gauge(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "cases/kolmogorov"))
    module = load_case_module("scale_pde_balance")
    calibration = {
        "median_norms": {"Data": 2.0},
        "pde_component_diagnostics": [
            {
                "divergence": {"gradient_norm": 20.0},
                "pressure_poisson": {"gradient_norm": 500000.0},
                "pressure_gauge": {"gradient_norm": 0.0},
            }
        ],
    }
    raw = module.component_weights(calibration, "static", "raw")
    assert raw == {"divergence": 1, "pressure_poisson": 1, "pressure_gauge": 1}
    equal = module.component_weights(calibration, "static", "balanced_equal")
    assert equal == {"divergence": 0.1, "pressure_poisson": 4e-6, "pressure_gauge": 1}
    primary = module.component_weights(calibration, "static", "balanced_primary10")
    assert primary["pressure_poisson"] == pytest.approx(4e-5)
    assert primary["divergence"] == equal["divergence"]
    with pytest.raises(ValueError, match="components"):
        module.component_weights(calibration, "assisted", "balanced_equal")
    calibration["pde_component_diagnostics"][0]["divergence"]["gradient_norm"] = 0
    with pytest.raises(ValueError, match="gradient"):
        module.component_weights(calibration, "static", "balanced_equal")
