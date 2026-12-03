"""Bounded generic SSS geometry and device checks, without model evaluation.

CUDA cases opt in with PHYCOFLOW_TEST_CUDA=1 and a runtime-selected device.
Strict deterministic CUDA also needs CUBLAS_WORKSPACE_CONFIG before startup.
"""

import os
from copy import deepcopy

import pytest
import torch

pytest.importorskip("gudhi")

from test_frozen_coherence_observer import make_observer

from phycoflow_reconstruction.coherence.families.topology.geometry import (
    build_raster_map,
    rasterize_fields,
)
from phycoflow_reconstruction.training.scalable_runtime import ScalableRuntime


def irregular_support():
    y, x = torch.meshgrid(torch.arange(4.0), torch.arange(4.0), indexing="ij")
    points = torch.stack((x.flatten(), y.flatten()), -1).double()
    # Keep the boundary and perturb the interior: this is no longer a lattice.
    points[[5, 6, 9, 10]] += torch.tensor(
        [[.12, -.08], [-.13, .07], [.09, .11], [-.07, -.12]], dtype=torch.double
    )
    return points


def score_snapshot(device, fields, members):
    masses = torch.linspace(.2, 1.8, 16, dtype=torch.double).expand(2, -1).clone()
    masses[:, [3, 11]] = 0
    mode = "deterministic" if members == 1 else "conditional"
    observer, draws, families, artifacts = make_observer(
        mode, field_count=fields, occupation_weights=masses, coordinates=irregular_support()
    )
    if members > len(draws):
        extra = torch.randn(draws[:1].shape, dtype=draws.dtype,
                            generator=torch.Generator().manual_seed(247))
        draws = torch.cat((draws, extra))
    runtime = ScalableRuntime(
        artifacts, {name: deepcopy(family).to(device) for name, family in families.items()},
        steps_per_epoch=1, expected_provenance=artifacts["provenance"], scoring_mode=mode,
    )
    runtime.capture_score_components = True
    endpoints = draws[:members].to(device).clone().requires_grad_()
    context = {"generated_weights": masses.to(device), "reference_weights": masses.to(device),
               "conditional_draws": tuple(endpoints[1:])}
    batch = runtime.sampler.draw()
    values = {}
    for name, family in runtime.adapter.families.items():
        result, _, _ = runtime._score(
            name, family, endpoints[0], observer.reference.to(device),
            observer.coordinates.to(device), context, batch,
        )
        assert result.per_sample_cost.device == device
        gradient = torch.autograd.grad(result.scalar_loss, endpoints, retain_graph=True)[0]
        assert gradient.device == device and torch.isfinite(gradient).all()
        assert all(torch.count_nonzero(member) for member in gradient)
        for part in result.diagnostics["score_breakdown"].values():
            torch.testing.assert_close(part["score"], part["attraction"] - part["separation"])
        values[name] = result.per_sample_cost.detach().cpu(), gradient.detach().cpu()
    return values


@pytest.mark.parametrize("fields,members", [(1, 1), (3, 3), (7, 2)])
def test_irregular_support_runtime_keeps_all_field_and_member_gradients(fields, members):
    snapshot = score_snapshot(torch.device("cpu"), fields, members)
    assert set(snapshot) == {"global_distribution", "multiscale_spectrum", "topology"}
    for name, (_, gradient) in snapshot.items():
        # State and Scale retain complete anchors. A sampled Shape batch only
        # visits its selected unary/pair fields; absent fields may be stationary.
        if name != "topology":
            assert all(torch.count_nonzero(gradient[..., field]) for field in range(fields))


@pytest.mark.skipif(os.environ.get("PHYCOFLOW_TEST_CUDA") != "1",
                    reason="explicit runtime-selected CUDA qualification only")
@pytest.mark.parametrize("fields,members", [(1, 1), (3, 3), (7, 2)])
def test_irregular_support_cuda_matches_cpu_values_and_member_gradients(fields, members):
    device = torch.device(os.environ.get("PHYCOFLOW_TEST_DEVICE", "cuda"))
    assert device.type == "cuda" and torch.cuda.is_available()
    device = torch.device("cuda", torch.cuda.current_device() if device.index is None else device.index)
    previous = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        expected = score_snapshot(torch.device("cpu"), fields, members)
        actual = score_snapshot(device, fields, members)
    finally:
        torch.use_deterministic_algorithms(previous)
    for name in expected:
        for got, wanted in zip(actual[name], expected[name]):
            torch.testing.assert_close(got, wanted, rtol=2e-5, atol=2e-7)


def test_partial_nonuniform_native_lattice_preserves_mask_and_value_gradients():
    y, x = torch.meshgrid(torch.tensor([0., .4, 1.3, 3.]),
                          torch.tensor([0., .2, 1., 2.5]), indexing="ij")
    full = torch.stack((x.flatten(), y.flatten()), -1)
    indices = torch.cartesian_prod(torch.arange(4), torch.arange(4))
    selected = torch.tensor([15, 2, 8, 1, 14, 3, 6, 11, 12, 0, 7, 4, 9, 13])
    mapping = build_raster_map(full[selected], grid_shape=(4, 4), native_masked=True,
                               native_grid_indices=indices[selected])
    expected_mask = torch.ones(16, dtype=torch.bool)
    expected_mask[[5, 10]] = False
    assert torch.equal(mapping.valid_mask.flatten(), expected_mask)
    fields = torch.arange(28.).reshape(1, 14, 2).requires_grad_()
    raster = rasterize_fields(fields, mapping.neighbor_indices, mapping.neighbor_weights, (4, 4))
    torch.testing.assert_close(raster.permute(0, 2, 3, 1).reshape(1, 16, 2)[:, selected], fields)
    gradient = torch.autograd.grad(raster.sum(), fields)[0]
    torch.testing.assert_close(gradient, torch.ones_like(fields))
    with pytest.raises(ValueError, match="unique nonperiodic native lattice"):
        build_raster_map(full[selected], grid_shape=(4, 4), native_masked=True,
                         native_grid_indices=indices[selected], periodic=True, periods=(4., 4.))


def test_unstructured_raster_is_an_explicit_rectangular_surrogate():
    points = irregular_support()
    mapping = build_raster_map(points, grid_shape=(5, 6), neighbors=4)
    assert mapping.valid_mask is None and mapping.periods is None
    assert mapping.diagnostics["antialias_applied"] == 0
    torch.testing.assert_close(mapping.neighbor_weights.sum(1), torch.ones(30))
    constant = torch.ones(1, 16, 3, requires_grad=True)
    raster = rasterize_fields(constant, mapping.neighbor_indices, mapping.neighbor_weights, (5, 6))
    torch.testing.assert_close(raster, torch.ones(1, 3, 5, 6))
    assert torch.isfinite(torch.autograd.grad(raster.sum(), constant)[0]).all()
    # Native-mask mode does not infer an unstructured cloud's cells or holes.
    with pytest.raises(ValueError, match="source lattice"):
        build_raster_map(points, grid_shape=(4, 4), native_masked=True)
