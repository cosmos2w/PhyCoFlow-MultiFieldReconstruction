from types import SimpleNamespace

import pytest
import torch
from test_topology_finite_primary import config, family, provenance

from phycoflow_reconstruction.coherence.query_runtime import _shape_grid, score
from phycoflow_reconstruction.coherence.query_sampling import (
    ConditionQueryGroups,
    SharedQuerySampler,
    full_target_query_batch,
)
from phycoflow_reconstruction.coherence.shape_compute import LazyPooledShape
from phycoflow_reconstruction.data.normalization import FieldNormalizer


@pytest.mark.parametrize("mode, grouped, reference_dtype", [
    ("deterministic", False, torch.float32),
    ("conditional", True, torch.float32),
    ("conditional", False, torch.float64),
])
def test_spatial_shape_reuses_physical_conversion_with_exact_values_and_gradients(
    monkeypatch, mode, grouped, reference_dtype,
):
    settings = config()
    settings.update(
        units="physical_units", persistence={"definition": "scalable_pooled_v1", "projections": 4},
    )
    settings["components"]["mutual"] = {"enabled": True}
    settings["filtration"]["smoothing_sigma"] = 0.5
    topology = family(settings)
    normalizer = FieldNormalizer([0.3, -0.5], [1.25, 0.75])
    topology.normalization_offset.copy_(normalizer.offset)
    topology.normalization_scale.copy_(normalizer.scale)
    points = 16
    ids = torch.arange(points)
    support = SimpleNamespace(
        cell_ids=torch.stack((ids, ids.roll(1)), -1),
        cell_weights=torch.tensor([0.75, 0.25]).expand(points, -1),
    )
    generator = torch.Generator().manual_seed(8)
    targets = torch.randn(2, points, 2, dtype=reference_dtype, generator=generator)
    targets.requires_grad_()
    count = 1 if mode == "deterministic" else 2
    draws = torch.randn(count, 2, points, 2, generator=generator).requires_grad_()
    shape = LazyPooledShape([0.3, -0.5], [1.25, 0.75], projections=4)
    draws_grid = tuple(_shape_grid(topology, value, targets, support) for value in draws)
    with torch.no_grad():
        target_grid = _shape_grid(topology, targets, targets, support)
    shape.accumulate(draws_grid[0].detach(), target_grid, full_target_query_batch(2))
    shape.freeze(provenance=provenance(2))

    query = SharedQuerySampler(topology.field_names, seed=34).draw()
    if grouped:
        second_group = SharedQuerySampler(topology.field_names, seed=35).draw()
        batches = ConditionQueryGroups((query, second_group))
    else:
        batches = query
    groups = batches.slices(2) if grouped else [(slice(None), query)]
    expected = []
    for conditions, group in groups:
        terms = shape.score(
            draws_grid[0][conditions], None if count == 1 else draws_grid[1][conditions],
            target_grid[conditions], group, mode="paired" if count == 1 else "conditional",
        )
        expected.append(sum(topology.spatial_objective.weights[f"{kind}.persistence"] * value
                            for kind, value in terms.items()))
    expected = torch.cat(expected)
    calls = []
    convert = topology._units_and_fields

    def counted(fields, reference):
        calls.append((fields.dtype, reference.dtype))
        return convert(fields, reference)

    monkeypatch.setattr(topology, "_units_and_fields", counted)
    result, _, _ = score(
        "topology", topology, draws[0], targets, None,
        {"scoring_mode": mode, "conditional_draws": tuple(draws[1:]), "_spatial_support": support},
        batches, {"shape_object": shape},
    )
    assert len(calls) == count + (reference_dtype != draws.dtype)
    torch.testing.assert_close(result.per_sample_cost, expected, rtol=0, atol=0)
    cotangent = torch.tensor([0.7, -0.4])
    before = torch.autograd.grad(expected, draws, cotangent)[0]
    after, target_grad = torch.autograd.grad(result.per_sample_cost, (draws, targets), cotangent, allow_unused=True)
    torch.testing.assert_close(after, before, rtol=0, atol=0)
    assert target_grad is None
