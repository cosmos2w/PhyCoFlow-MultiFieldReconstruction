"""Sampling must preserve geometry, pairing and physical mass on its declared support."""

import pytest
import torch

from phycoflow_reconstruction.coherence.families.topology.geometry import (
    build_physical_cell_overlap_map,
    rasterize_fields,
)
from phycoflow_reconstruction.coherence.increment_scale import (
    IncrementGeometry,
    IncrementStencil,
    increment_differences,
    rectangular_increment_geometry,
)
from phycoflow_reconstruction.coherence.measures import rectilinear_nodal_weights
from scripts.posttraining.spatial_support import SpatialDesign


def test_irregular_cells_keep_physical_measure_and_interpolation_endpoints():
    # Two disconnected triangles, each with its own physical measure and affine interpolant.
    cells = torch.tensor([[0, 1, 2], [3, 4, 5]])
    weights = torch.tensor([[0.5, 0.2, 0.3], [0.1, 0.35, 0.55]], dtype=torch.float64)
    measure = torch.tensor([0.6, 0.4], dtype=torch.float64)
    mass = (measure[:, None] * weights).flatten()
    stencil = IncrementStencil(
        torch.tensor([0, 3]),
        torch.tensor([[1, 2], [4, 5]]),
        torch.tensor([[0.4, 0.6], [0.1, 0.9]], dtype=torch.float64),
        torch.tensor([0.5, 0.5], dtype=torch.float64),
    )
    geometry = IncrementGeometry(6, (stencil,))
    design = SpatialDesign(mass, cells, weights, measure, geometry)
    values = torch.arange(6, dtype=torch.float64)[:, None]
    reference = increment_differences(values, stencil)
    for i in range(1, 6):
        draw = design.draw(i, edge_count=2)
        assert torch.equal(draw.state_mass, measure)
        torch.testing.assert_close(
            increment_differences(values[draw.sites], draw.edges.stencils[0]), reference
        )
        assert draw.sites[draw.state_ids[0]] < 3 <= draw.sites[draw.state_ids[1]]
    with pytest.raises(ValueError, match="recover"):
        SpatialDesign(mass, cells, weights, measure.flip(0), geometry)


def test_epoch_redraw_native_projection_and_affine_displacements():
    x = torch.tensor([0, 0.04, 0.2, 0.5, 0.8, 0.9, 1.0], dtype=torch.float64)
    y = torch.tensor([0, 0.12, 0.3, 0.6, 0.85, 1.0], dtype=torch.float64)
    coords = torch.cartesian_prod(y, x).flip(1)
    shape = (3, 4)
    masses = rectilinear_nodal_weights(coords, (len(y), len(x)))
    shifts = [(0.09, 0), (0, 0.15), (-0.1, 0)]
    geometry = rectangular_increment_geometry(coords, shifts, origin_masses=masses)
    design = SpatialDesign.rectangular(coords, masses, geometry, shape)
    native = design.full()
    target = build_physical_cell_overlap_map(coords, torch.arange(len(coords)), grid_shape=shape)
    values = torch.randn(2, len(coords), 3, dtype=torch.float64, requires_grad=True)
    expected = rasterize_fields(values, target.neighbor_indices, target.neighbor_weights, shape)
    actual = native.raster(values).transpose(1, 2).reshape_as(expected)
    torch.testing.assert_close(actual, expected, atol=1e-7, rtol=1e-7)
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), values)[0],
        torch.autograd.grad(expected.sum(), values)[0],
        atol=1e-7,
        rtol=1e-7,
    )
    first = design.draw(1, edge_count=10)
    repeat = design.draw(1, edge_count=10)
    other = design.draw(2, edge_count=10)
    assert torch.equal(first.sites, repeat.sites)
    assert torch.equal(first.state_ids, repeat.state_ids)
    assert not torch.equal(first.sites[first.state_ids], other.sites[other.state_ids])
    assert first.sites.unique().numel() == len(first.sites)
    assert sum(len(s.origin_indices) for s in first.edges.stencils) == 10
    for shift, stencil in zip(shifts, first.edges.stencils, strict=True):
        delta = increment_differences(coords[first.sites], stencil)
        torch.testing.assert_close(delta, delta.new_tensor(shift).expand_as(delta))
    with pytest.raises(ValueError, match="at least one edge"):
        design.draw(1, edge_count=2)


def test_reusing_sites_does_not_change_the_queries_or_state_weights():
    from scripts.posttraining.spatial_reuse import reconstruct_cells

    coords = torch.cartesian_prod(torch.linspace(0, 1, 10), torch.linspace(0, 1, 16)).flip(1)
    masses = rectilinear_nodal_weights(coords.double(), (10, 16))
    geometry = rectangular_increment_geometry(coords, [(0, 0.25)], origin_masses=masses)
    spec = SpatialDesign.rectangular(coords, masses, geometry, (3, 6))
    draw = spec.draw(2, edge_count=12)
    reconstructed = reconstruct_cells(draw, coords, grid_shape=(3, 6))
    assert reconstructed.sites is draw.sites
    assert reconstructed.edges is draw.edges
    assert reconstructed.state_mass is draw.state_mass
    assert reconstructed.state_ids is draw.state_ids
    flat = torch.ones(2, 3, len(draw.sites), 5, requires_grad=True)
    raster = reconstructed.raster(flat)
    torch.testing.assert_close(raster, torch.ones(2, 3, 18, 5))
    raster.sum().backward()
    assert torch.all(flat.grad >= 0)


def test_stability_uses_differences_and_ordered_independent_family_scores():
    from scripts.posttraining.summarize_spatial_benchmark import training_stats

    history = [
        {
            "epoch": i,
            "loss": [10 - i, 1.0, 1.0 if i % 2 else 2.0],
            "visits": 2,
            "passes": 0.1,
            "updates": [
                {
                    "frames": [1, 2],
                    "gradient": {
                        "directional_products": [1.0, 0.0, 1.0],
                        "gradient_norms": [0.3, 0.2, 0.1],
                    },
                }
            ],
            "peak_reserved": 1024,
            "parts": {"forward_s": 0.5},
            "training_s": float(i),
            "sites": [1, 2],
            "state_sites": [1, 1],
        }
        for i in range(1, 7)
    ]
    stats = training_stats(history)
    assert stats["difference_sd_pct"][:2] == [0.0, 0.0]
    assert stats["difference_sd_pct"][2] > 0.0
    assert stats["nonpositive_directional_products"] == [0, 6, 0]
    assert stats["mean_seconds"] == 3.5
    assert stats["state_union"] == 1
    history[2]["updates"][0]["frames"] = [1, 1]
    with pytest.raises(ValueError, match="exposures"):
        training_stats(history)
