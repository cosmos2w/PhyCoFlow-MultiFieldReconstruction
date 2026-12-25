import math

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
from phycoflow_reconstruction.coherence.spatial_support import SpatialDesign, reconstruct_cells


def rectangular_design():
    coords = torch.cartesian_prod(
        torch.linspace(0, 1, 10, dtype=torch.float64),
        torch.linspace(0, 2, 16, dtype=torch.float64),
    ).flip(1)
    masses = rectilinear_nodal_weights(coords, (10, 16))
    shifts = [(0.04, 0), (0, -0.15), (-0.25, 0.2)]
    geometry = rectangular_increment_geometry(coords, shifts, origin_masses=masses)
    return coords, masses, shifts, geometry


def assert_same_plan(first, second):
    for name in ("sites", "state_ids", "state_mass", "cell_ids", "cell_weights"):
        torch.testing.assert_close(getattr(first, name), getattr(second, name), rtol=0, atol=0)
    for left, right in zip(first.edges.stencils, second.edges.stencils, strict=True):
        for name in vars(left):
            torch.testing.assert_close(getattr(left, name), getattr(right, name), rtol=0, atol=0)


def test_native_default_and_legacy_benchmark_replay():
    coords, masses, _, geometry = rectangular_design()
    canvas = (3, 6)
    design = SpatialDesign.rectangular(coords, masses, geometry, canvas)
    assert design.plan() is design.full()
    assert design.plan(1, 20) is design.full()
    full = design.full()
    assert torch.equal(full.sites, torch.arange(len(coords)))
    torch.testing.assert_close(full.state_mass, masses / masses.sum(), rtol=0, atol=0)
    assert tuple(len(s.origin_indices) for s in full.edges.stencils) == tuple(
        len(s.origin_indices) for s in geometry.stencils
    )
    fields = torch.randn(3, len(coords), 1, generator=torch.Generator().manual_seed(2))
    native_map = build_physical_cell_overlap_map(coords, full.sites, grid_shape=canvas)
    torch.testing.assert_close(
        full.to("cpu").raster(fields),
        rasterize_fields(fields, native_map.neighbor_indices, native_map.neighbor_weights, canvas)
        .flatten(-2)
        .transpose(1, 2),
    )

    draw = design.draw(2, seed=8, edge_count=16)
    assert draw.sites[draw.state_ids].tolist() == [
        33,
        21,
        39,
        40,
        60,
        30,
        81,
        83,
        70,
        105,
        91,
        93,
        97,
        149,
        118,
        122,
        108,
        142,
    ]
    assert [draw.sites[s.origin_indices].tolist() for s in draw.edges.stencils] == [
        [22, 42, 58, 84, 118, 142],
        [53, 76, 84, 125, 128],
        [30, 35, 66, 102, 123],
    ]


def test_fraction_counts_shared_queries_and_physical_projection():
    coords, masses, shifts, initial = rectangular_design()
    canvas = (3, 6)
    design = SpatialDesign.rectangular(coords, masses, initial, canvas)
    fraction = 0.15
    plan = design.plan(fraction, 3, seed=7)
    assert_same_plan(plan, design.plan(fraction, 3, seed=7))
    assert not torch.equal(plan.sites, design.plan(fraction, 4, seed=7).sites)

    count = math.ceil(fraction * len(coords))
    assert len(plan.state_ids) == count
    torch.testing.assert_close(
        plan.state_mass, torch.full((count,), 1 / count, dtype=torch.float64)
    )
    rng = torch.Generator().manual_seed(10)
    draws = (torch.arange(count) + torch.rand(count, generator=rng, dtype=torch.float64)) / count
    expected = torch.searchsorted(masses.cumsum(0) / masses.sum(), draws, right=True)
    torch.testing.assert_close(plan.sites[plan.state_ids], expected)
    for stencil, native, shift in zip(plan.edges.stencils, initial.stencils, shifts, strict=True):
        assert len(stencil.origin_indices) == math.ceil(fraction * len(native.origin_indices))
        torch.testing.assert_close(stencil.edge_weights.sum(), torch.ones((), dtype=torch.float64))
        differences = increment_differences(coords[plan.sites], stencil)
        torch.testing.assert_close(
            differences, differences.new_tensor(shift).expand_as(differences)
        )
    used = [plan.state_ids]
    for stencil in plan.edges.stencils:
        used.extend((stencil.origin_indices, stencil.endpoint_indices.flatten()))
    assert torch.equal(torch.cat(used).unique(), torch.arange(len(plan.sites)))

    reference = reconstruct_cells(plan, coords, grid_shape=canvas)
    assert_same_plan(plan, reference)
    values = torch.ones(2, 3, len(plan.sites), 7, requires_grad=True)
    rasters = plan.to("cpu").raster(values)
    torch.testing.assert_close(rasters, torch.ones(2, 3, math.prod(canvas), 7))
    rasters.sum().backward()
    assert (values.grad >= 0).all()


def test_masked_onedimensional_provider_preserves_seams_and_padding():
    stencil = IncrementStencil(
        torch.tensor([0, 1, 4, 5, 6]),
        torch.tensor([[1, 3], [0, 3], [5, 3], [6, 3], [4, 3]]),
        torch.tensor([[1.0, 0.0]]).repeat(5, 1),
        torch.tensor([0.1, 0.0, 0.3, 0.3, 0.3], dtype=torch.float64),
    )
    geometry = IncrementGeometry(7, (stencil,))
    valid = torch.tensor([True, True, False, False, True, True, True])
    valid_cells = torch.tensor([True, False, True])
    mass = torch.tensor([1.0, 1.0, 4, 5, 2, 2, 2], dtype=torch.float64)
    cells = torch.tensor([[0, 1, 0], [3, 3, 3], [4, 5, 6]])
    weights = torch.tensor([[0.5, 0.5, 0], [0, 0, 0], [1 / 3, 1 / 3, 1 / 3]])

    def region_projection(sites):
        # One projector row per region and the original masked Shape row.
        left = (sites < 2).nonzero().flatten()
        right = (sites >= 4).nonzero().flatten()
        assert len(left) and len(right)
        return torch.stack((left[0], left[0], right[0]))[:, None], valid_cells.float()[:, None]

    design = SpatialDesign(
        mass,
        cells,
        weights,
        None,
        geometry,
        valid_mask=valid,
        cell_valid_mask=valid_cells,
        project_sparse=region_projection,
    )
    full = design.full()
    assert torch.equal(full.sites, valid.nonzero().flatten())
    assert len(full.edges.stencils[0].origin_indices) == 4
    assert not torch.isin(
        full.sites[full.edges.stencils[0].endpoint_indices], torch.tensor([2, 3])
    ).any()

    plan = design.plan(0.5, 4, seed=59)
    assert len(plan.state_ids) == 3
    assert len(plan.edges.stencils[0].origin_indices) == 2
    assert valid[plan.sites].all()
    row_values = torch.where(plan.sites < 2, 10.0, 20.0)[:, None]
    torch.testing.assert_close(plan.raster(row_values).flatten(), torch.tensor([10.0, 0, 20.0]))

    invalid = valid.clone()
    invalid[1] = False
    with pytest.raises(ValueError, match="valid native sites"):
        SpatialDesign(
            mass, cells, weights, None, geometry, valid_mask=invalid, cell_valid_mask=valid_cells
        )


@pytest.mark.parametrize("fraction", [0, -0.1, 1.1, float("nan"), True])
def test_invalid_fraction(fraction):
    points = torch.arange(6)
    geometry = IncrementGeometry(
        len(points),
        (
            IncrementStencil(
                points,
                (points + 1).remainder(len(points))[:, None],
                torch.ones(6, 1),
                torch.full((6,), 1 / 6),
            ),
        ),
    )
    design = SpatialDesign(torch.ones(6), points[:, None], torch.ones(6, 1), None, geometry)
    with pytest.raises(ValueError, match="spatial fraction"):
        design.plan(fraction)
    with pytest.raises(ValueError, match="domain-aware"):
        design.plan(0.5)
