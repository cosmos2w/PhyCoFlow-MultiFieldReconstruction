"""Analytic checks of the periodic Kolmogorov momentum residual."""

import importlib.util
import math
from pathlib import Path

import pytest
import torch

from phycoflow_reconstruction.contracts import DataSpec, FieldSample
from phycoflow_reconstruction.data.normalization import FieldNormalizer
from phycoflow_reconstruction.data.sensor_protocols import SensorProtocol, build_observation_batch


def load_case_module(name):
    path = Path(__file__).resolve().parents[1] / "cases" / "kolmogorov" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"kolmogorov_test_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def laminar_batch(n=32):
    axis = torch.arange(n, dtype=torch.float64) * (2 * math.pi / n)
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    coords = torch.stack((x, y), -1).reshape(-1, 2)
    values = torch.stack((2.5 * torch.sin(4 * y), torch.zeros_like(y), torch.zeros_like(y)), -1)
    sample = FieldSample(
        values.reshape(-1, 3),
        coords / (2 * math.pi),
        coords,
        torch.tensor(0.0),
        "laminar",
        0,
        torch.tensor([40.0, 1.0, 4.0], dtype=torch.float64),
        ("u", "v", "p"),
        (n, n),
        metadata={"physics": {"temporal_derivative": torch.zeros(n * n, 3, dtype=torch.float64)}},
    )
    batch = build_observation_batch([sample], SensorProtocol(field_counts={"u": 4, "v": 4}))
    batch.target_fields = values.reshape(1, -1, 3)
    return batch


def test_laminar_solution_has_zero_residual_and_perturbation_has_gradient():
    batch = laminar_batch()
    spec = DataSpec(("u", "v", "p"), ("1",) * 3, 2, (32, 32))
    provider = load_case_module("physics").KolmogorovPhysics(
        {"temporal_derivative_source": "paired_finite_difference"},
        spec,
        FieldNormalizer.identity(3),
    )
    assert provider.loss(batch.target_fields, batch).total.item() < 1e-18
    perturbed = (0.8 * batch.target_fields).requires_grad_()
    loss = provider.loss(perturbed, batch).total
    loss.backward()
    assert loss > 1e-4
    assert torch.isfinite(perturbed.grad).all()
    assert perturbed.grad.abs().sum() > 0


def test_residual_decodes_physical_units_and_rejects_missing_time_or_scrambled_grid():
    batch = laminar_batch()
    normalizer = FieldNormalizer([1.0, 0.0, 2.0], [2.0, 3.0, 4.0])
    spec = DataSpec(("u", "v", "p"), ("1",) * 3, 2, (32, 32))
    provider = load_case_module("physics").KolmogorovPhysics({}, spec, normalizer)
    encoded = normalizer.encode(batch.target_fields)
    assert provider.loss(encoded, batch).total < 1e-18
    batch.metadata["query_indices"] = batch.metadata["query_indices"].flip(1)
    with pytest.raises(ValueError, match="ordering"):
        provider.loss(encoded, batch)
    batch.metadata["sample_context"]["physics"] = {}
    with pytest.raises(TypeError, match="temporal_derivative"):
        provider.loss(encoded, batch)


def test_instantaneous_dns_supervision_is_distinguished_from_saved_frame_differences():
    batch = laminar_batch()
    spec = DataSpec(("u", "v", "p"), ("1",) * 3, 2, (32, 32))
    source = "DNS_instantaneous_vorticity_RHS"
    provider = load_case_module("physics").KolmogorovPhysics(
        {"temporal_derivative_source": source}, spec, FieldNormalizer.identity(3)
    )
    assert provider.loss(batch.target_fields, batch).total < 1e-18
    assert (
        provider.loss(batch.target_fields, batch).diagnostics["temporal_derivative_source"]
        == source
    )
    assert provider.evaluate(batch.target_fields, batch)["temporal_derivative_source"] == source
