"""Case-owned residuals and physical metrics, independent of coherence scores."""

import math
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from test_canonical_extension_numerics import case_module

from phycoflow_reconstruction.contracts import DataSpec, FieldSample
from phycoflow_reconstruction.data.normalization import FieldNormalizer
from phycoflow_reconstruction.data.sensor_protocols import SensorProtocol, build_observation_batch


def test_ks_residual_matches_analytic_time_dependent_wave_with_gradients():
    residual = case_module("ks", "physics").ks_residual
    times = torch.arange(9, dtype=torch.float64) * 0.1
    x = torch.arange(64, dtype=torch.float64) * 60 / 64
    k = 4 * 2 * math.pi / 60
    a = 1 + 0.2 * times
    fields = (a[:, None] * torch.sin(k * x))[None].requires_grad_()
    result = residual(fields, times, domain_length=60.0)
    middle = fields[:, 1:-1]
    expected = (
        0.2 * torch.sin(k * x)[None, None]
        + 0.5 * k * a[1:-1, None].square() * torch.sin(2 * k * x)
        + (k**4 - k * k) * middle
    )
    torch.testing.assert_close(result, expected, atol=1e-11, rtol=1e-11)
    result.square().mean().backward()
    assert torch.isfinite(fields.grad).all() and fields.grad.norm() > 0
    assert residual(torch.ones_like(fields), times).abs().max() == 0


def trajectory_batch(fields, times, normalizer=None):
    normalizer = normalizer or FieldNormalizer.identity(1)
    t, x = torch.meshgrid(
        times,
        torch.arange(fields.shape[-1], dtype=fields.dtype) * 60 / fields.shape[-1],
        indexing="ij",
    )
    coordinates = torch.stack((t, x), -1).reshape(-1, 2)
    samples = [
        FieldSample(
            normalizer.encode(f.reshape(-1, 1)),
            coordinates / torch.tensor([100.0, 60.0]),
            coordinates,
            times,
            str(i),
            None,
            torch.ones(3),
            ("u",),
            tuple(f.shape),
            reconstruction_unit="space_time_trajectory",
        )
        for i, f in enumerate(fields)
    ]
    return build_observation_batch(
        samples,
        SensorProtocol(
            name="uniform_spacetime_stride",
            field_counts={"u": 1},
            temporal_downsample_ratio=2,
            spatial_downsample_ratio=4,
        ),
    )


def test_ks_provider_decodes_units_without_dense_derivative_labels_or_target_leakage():
    module = case_module("ks", "physics")
    times = torch.arange(9, dtype=torch.float64) * 0.1
    x = torch.arange(64, dtype=torch.float64) * 60 / 64
    fields = (torch.sin(4 * 2 * math.pi * x / 60)[None, :] * (1 + times[:, None]))[None]
    normalizer = FieldNormalizer([2.0], [3.0])
    batch = trajectory_batch(fields, times, normalizer)
    spec = DataSpec(("u",), ("1",), 2, (9, 64), reconstruction_unit="space_time_trajectory")
    provider = module.build_physics_provider(
        {"domain_length": 60.0, "residual_scale": 2.0}, spec, normalizer
    )
    prediction = batch.target_fields.detach().clone().requires_grad_()
    first = provider.loss(prediction, batch)
    expected = module.ks_residual(fields, times).square().mean() / 4
    # The repository batch builder stores model-facing tensors in float32.
    torch.testing.assert_close(first.total, expected.to(first.total), atol=1e-6, rtol=1e-5)
    batch.target_fields = torch.full_like(prediction, float("nan"))
    torch.testing.assert_close(provider.loss(prediction, batch).total, first.total)
    first.total.backward()
    assert torch.isfinite(prediction.grad).all() and prediction.grad.norm() > 0
    assert first.diagnostics["temporal_derivative_source"] == "reconstruction_centered_difference"


@pytest.mark.parametrize(
    "problem", ["nonuniform_time", "reversed_time", "permuted_queries", "missing_time"]
)
def test_ks_provider_rejects_invalid_time_or_query_layout(problem):
    module = case_module("ks", "physics")
    times = torch.arange(9, dtype=torch.float32) * 0.25
    fields = torch.randn(1, 9, 64, generator=torch.Generator().manual_seed(65))
    batch = trajectory_batch(fields, times)
    provider = module.build_physics_provider(
        {},
        DataSpec(("u",), ("1",), 2, (9, 64), reconstruction_unit="space_time_trajectory"),
        FieldNormalizer.identity(1),
    )
    if problem == "nonuniform_time":
        batch.metadata["sample_context"]["time"] = (times.square(),)
    elif problem == "reversed_time":
        batch.metadata["sample_context"]["time"] = (times.flip(0),)
    elif problem == "permuted_queries":
        batch.metadata["query_indices"] = batch.metadata["query_indices"].flip(1)
    else:
        del batch.metadata["sample_context"]["time"]
    with pytest.raises(ValueError):
        provider.loss(batch.target_fields, batch)


def test_ks_case_launcher_exposes_the_residual_provider():
    case_dir = Path(__file__).resolve().parents[1] / "cases/ks"
    code = f"import sys; sys.path.insert(0,{str(case_dir)!r})\nfrom case import CASE_SPEC\nfrom phycoflow_reconstruction.contracts import DataSpec\nfrom phycoflow_reconstruction.data.normalization import FieldNormalizer\nassert callable(CASE_SPEC.physics_factory)\np=CASE_SPEC.physics_factory({{}},DataSpec(('u',),('1',),2,(9,64),reconstruction_unit='space_time_trajectory'),FieldNormalizer.identity(1))\nassert type(p).__name__=='KSSpaceTimePhysics'\nprint(p.required_query_layout)"
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "full_grid"
