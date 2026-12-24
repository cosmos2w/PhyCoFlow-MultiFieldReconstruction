"""Factor summaries require all cells and preserve paired trajectory structure."""

from pathlib import Path

import pytest
from test_kolmogorov_physics import load_case_module


def test_factor_contrast_recovers_known_effect_and_rejects_incomplete_design(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "cases/kolmogorov"))
    module = load_case_module("scale_mechanism_report")
    matrix = load_case_module("scale_mechanism").mechanism_matrix()
    rows = []
    for arm, factors in matrix.items():
        if arm == "power_only":
            continue
        for trajectory in range(4):
            rows.append(
                {
                    "arm": arm,
                    "seed": 142,
                    "trajectory": trajectory,
                    "frame": 1,
                    "draw": 0,
                    "error": (trajectory + 1) * (0.9 if factors["power"] else 1.0),
                }
            )
    results = module.factor_contrasts(rows, "error")
    assert results["power"]["relative_change"] == pytest.approx(-0.1)
    assert results["support"]["relative_change"] == pytest.approx(0)
    with pytest.raises(ValueError, match="complete"):
        module.factor_contrasts(rows[:-1], "error")
