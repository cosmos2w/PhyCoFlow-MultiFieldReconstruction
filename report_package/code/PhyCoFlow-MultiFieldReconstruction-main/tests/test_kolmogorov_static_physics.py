"""Static PDE checks without reference states or temporal labels."""

import math

import pytest
import torch
from test_kolmogorov_physics import laminar_batch, load_case_module

from phycoflow_reconstruction.contracts import DataSpec
from phycoflow_reconstruction.data.normalization import FieldNormalizer


def test_static_constraints_accept_analytic_vortex_without_any_supervision_context():
    n = 32
    batch = laminar_batch(n)
    axis = torch.arange(n, dtype=torch.float64) * 2 * math.pi / n
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    fields = torch.stack(
        (x.sin() * y.cos(), -x.cos() * y.sin(), (2 * x).cos() / 4 + (2 * y).cos() / 4),
        -1,
    ).reshape(1, -1, 3)
    batch.target_fields = torch.full_like(fields, float("nan"))
    batch.metadata.pop("sample_context")
    normalizer = FieldNormalizer([0.3, -0.7, 2.0], [2.0, 3.0, 4.0])
    provider = load_case_module("static_physics").KolmogorovStaticPhysics(
        {}, DataSpec(("u", "v", "p"), ("1",) * 3, 2, (n, n)), normalizer
    )
    result = provider.loss(normalizer.encode(fields), batch)
    assert result.total < 1e-20
    assert result.diagnostics["temporal_derivative_source"] == "none"
    perturbed = fields.clone()
    perturbed[..., 2] += 0.1 * x.sin().reshape(1, -1)
    encoded = normalizer.encode(perturbed).requires_grad_()
    loss = provider.loss(encoded, batch).total
    loss.backward()
    torch.testing.assert_close(loss, torch.tensor(0.005, dtype=torch.float64))
    assert torch.isfinite(encoded.grad).all()
    assert encoded.grad.abs().sum() > 0


def test_static_constraints_reject_incomplete_or_reordered_queries_and_invalid_settings():
    batch = laminar_batch()
    spec = DataSpec(("u", "v", "p"), ("1",) * 3, 2, (32, 32))
    provider_type = load_case_module("static_physics").KolmogorovStaticPhysics
    normalizer = FieldNormalizer.identity(3)
    provider = provider_type({}, spec, normalizer)
    batch.query_valid_mask[0, 0] = False
    with pytest.raises(ValueError, match="complete valid grid"):
        provider.loss(batch.target_fields, batch)
    batch.query_valid_mask[0, 0] = True
    batch.metadata["query_indices"] = batch.metadata["query_indices"].flip(1)
    with pytest.raises(ValueError, match="ordering"):
        provider.loss(batch.target_fields, batch)
    for settings in (
        {"domain_length": float("nan")},
        {"domain_length": 0},
        {"weights": {"divergence": -1}},
        {"weights": {"pressure_poisson": float("inf")}},
        {"weights": {"divergence": 0, "pressure_poisson": 0, "pressure_gauge": 0}},
        {"weights": {"momentum_u": 1}},
    ):
        with pytest.raises(ValueError):
            provider_type(settings, spec, normalizer)
    with pytest.raises(ValueError, match="u,v,p"):
        provider_type({}, DataSpec(("u", "v"), ("1",) * 2, 2, (32, 32)), normalizer)


def test_static_report_matches_existing_physical_diagnostics_and_gauge_is_separate():
    batch = laminar_batch()
    spec = DataSpec(("u", "v", "p"), ("1",) * 3, 2, (32, 32))
    provider = load_case_module("static_physics").KolmogorovStaticPhysics(
        {}, spec, FieldNormalizer.identity(3)
    )
    generator = torch.Generator().manual_seed(45)
    values = torch.randn(1, 32 * 32, 3, generator=generator, dtype=torch.float64)
    fields = values.transpose(1, 2).reshape(1, 3, 32, 32)
    expected = load_case_module("physical_metrics").characterize(fields)
    actual = provider.evaluate(values, batch)
    for metric in ("divergence_rms", "pressure_poisson_rms"):
        assert actual[metric] == pytest.approx(float(expected[metric][0]), rel=1e-12)
    before = provider.residuals(values, batch)
    shifted = values.clone()
    shifted[..., 2] += 2
    after = provider.residuals(shifted, batch)
    for metric in ("divergence", "pressure_poisson"):
        torch.testing.assert_close(after[metric], before[metric], rtol=1e-12, atol=1e-10)
    torch.testing.assert_close(after["pressure_gauge"], before["pressure_gauge"] + 2)
