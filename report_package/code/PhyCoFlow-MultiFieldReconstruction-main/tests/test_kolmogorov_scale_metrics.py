"""Resolution comparisons must preserve physical amplitudes and reject aliasing."""

import math

import torch
from test_kolmogorov_physics import load_case_module


def test_periodic_resampling_preserves_resolved_modes_and_removes_unresolved_modes():
    module = load_case_module("scale_metrics")
    x = torch.arange(64, dtype=torch.float64) * 2 * math.pi / 64
    y = torch.arange(16, dtype=torch.float64) * 2 * math.pi / 16
    field = (
        (2 + torch.cos(3 * x) + torch.sin(20 * x))[None, None, None, :]
        .expand(1, 1, 64, 64)
        .clone()
        .requires_grad_()
    )
    expected = (2 + torch.cos(3 * y))[None, None, None, :].expand(1, 1, 16, 16)
    actual = module.periodic_resample(field, 16)
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
    actual.square().mean().backward()
    assert torch.isfinite(field.grad).all()
    lifted = module.periodic_resample(actual, 64)
    torch.testing.assert_close(
        lifted, (2 + torch.cos(3 * x))[None, None, None, :].expand_as(field), atol=1e-12, rtol=1e-12
    )


def test_static_metrics_of_exact_reconstruction_have_zero_state_errors(monkeypatch):
    from pathlib import Path

    from test_kolmogorov_physics import laminar_batch

    from phycoflow_reconstruction.data.normalization import FieldNormalizer

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "cases/kolmogorov"))
    module = load_case_module("scale_metrics")
    truth = laminar_batch().target_fields.transpose(1, 2).reshape(1, 3, 32, 32)
    measures = module.static_measures(truth, truth, FieldNormalizer.identity(3))
    assert measures["normalized_mse"].item() == 0
    assert measures["vorticity_relative_l2"].item() == 0
    assert measures["divergence_rms"].item() < 1e-12
    assert not any("forecast" in key for key in measures)
