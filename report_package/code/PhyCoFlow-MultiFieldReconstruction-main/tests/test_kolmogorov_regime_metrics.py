"""Shifted-Re comparisons must not silently reuse the Re=40 dissipation scale."""

from pathlib import Path

import pytest
import torch
from test_kolmogorov_physics import laminar_batch, load_case_module

from phycoflow_reconstruction.contracts import DataSpec
from phycoflow_reconstruction.data.normalization import FieldNormalizer


def test_shifted_dissipation_uses_requested_Re_and_preserves_Re40_metrics(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "cases/kolmogorov"))
    axis = torch.arange(32, dtype=torch.float64) * 2 * torch.pi / 32
    target = torch.zeros(1, 3, 32, 32, dtype=torch.float64)
    target[:, 0] = axis.sin()[:, None]
    prediction = 2 * target
    normalizer = FieldNormalizer.identity(3)
    original = load_case_module("scale_metrics").static_measures(prediction, target, normalizer)
    compare = load_case_module("regime_metrics").regime_measures
    for reynolds in (30.0, 40.0, 60.0):
        result = compare(prediction, target, normalizer, reynolds=reynolds)
        assert float(result["energy_dissipation_absolute_error"]) == pytest.approx(1.5 / reynolds)
        assert float(result["energy_dissipation_relative_error"]) == pytest.approx(3.0)
        for key, value in original.items():
            if reynolds == 40 or not key.startswith("energy_dissipation"):
                torch.testing.assert_close(result[key], value, rtol=0, atol=0)
    for reynolds in (0, -30, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="Reynolds"):
            compare(prediction, target, normalizer, reynolds=reynolds)


def test_existing_momentum_provider_uses_batch_Re_for_shifted_laminar_solutions():
    provider = load_case_module("physics").KolmogorovPhysics(
        {"temporal_derivative_source": "DNS_instantaneous_vorticity_RHS"},
        DataSpec(("u", "v", "p"), ("1",) * 3, 2, (32, 32)),
        FieldNormalizer.identity(3),
    )
    for reynolds in (30.0, 60.0):
        batch = laminar_batch()
        batch.target_fields *= reynolds / 40
        batch.metadata["sample_context"]["conditions"][:, 0] = reynolds
        residuals = provider.residuals(batch.target_fields, batch)
        assert all(float(value.abs().max()) < 1e-11 for value in residuals.values())
        batch.metadata["sample_context"]["conditions"][:, 0] = 40
        incorrect = provider.residuals(batch.target_fields, batch)
        assert float(incorrect["momentum_u"].abs().max()) > 0.1
