import h5py
import pytest
import torch

from phycoflow_reconstruction.coherence.increment_scale import increment_differences
from phycoflow_reconstruction.coherence.periodic_support import (
    periodic_lattice_design,
    validate_periodic_lattice,
)
from phycoflow_reconstruction.data.factory import open_field_dataset


def test_periodic_displacements_and_raster_are_independent_of_site_order():
    xy = torch.cartesian_prod(torch.arange(6) / 2, torch.arange(8) / 4).double().flip(1)
    xy = xy[torch.randperm(len(xy), generator=torch.Generator().manual_seed(1))] - 3
    shifts = [(0.25, 0), (0, -0.5)]
    periods = torch.tensor([2.0, 3.0])
    design = periodic_lattice_design(xy, shifts, periods=periods, grid_shape=(3, 4))
    for plan in (design.full(), design.plan(0.1, 4)):
        for stencil, shift in zip(plan.edges.stencils, shifts, strict=True):
            delta = increment_differences(xy[plan.sites], stencil)
            torch.testing.assert_close(
                (delta - delta.new_tensor(shift)).remainder(periods), torch.zeros_like(delta)
            )
        constant = torch.ones(len(plan.sites), 3, dtype=torch.float64)
        torch.testing.assert_close(plan.raster(constant), torch.ones(12, 3, dtype=torch.float64))
    torch.testing.assert_close(design.full().raster(xy).mean(0), xy.mean(0))
    for invalid in ([(0.11, 0)], [(2, 0)], [(0.25, 0), (-1.75, 0)]):
        with pytest.raises(ValueError, match="grid-aligned"):
            periodic_lattice_design(xy, invalid, periods=periods, grid_shape=(3, 4))
    with pytest.raises(ValueError, match="endpoint-free"):
        periodic_lattice_design(xy, shifts, periods=(1.75, 3), grid_shape=(3, 4))


def test_periodic_measure_uses_raw_cell_area_and_keeps_native_order(tmp_path):
    canonical = torch.cartesian_prod(torch.arange(4) * 0.5, torch.arange(6) * 0.25)
    order = torch.randperm(len(canonical), generator=torch.Generator().manual_seed(4))
    coordinates = torch.column_stack((canonical[order] + 2, torch.ones(len(order))))
    path = tmp_path / "periodic.h5"
    with h5py.File(path, "w") as handle:
        handle.create_dataset("coordinates", data=coordinates.reshape(6, 4, 1, 3).numpy())
        values = order.float().repeat(10, 1).reshape(1, 10, 6, 4, 1, 1)
        handle.create_dataset("fields", data=values.numpy())
        handle.create_dataset("time", data=torch.arange(10).numpy())
        handle.create_dataset("conditions", data=torch.zeros(1, 0).numpy())
    policy = {"provider": "uniform_periodic_grid", "periods": [2.0, 1.5]}
    dataset = open_field_dataset(
        {
            "path": path,
            "normalization": "none",
            "field_names": ["indicator"],
            "coordinate_dim": 3,
            "physical_measure": policy,
        }
    )
    try:
        lattice = dataset.periodic_lattice
        sample = dataset[0]
        assert lattice.axes == (0, 1)
        assert lattice.shape == (4, 6)
        torch.testing.assert_close(sample.values[:, 0], order.float())
        torch.testing.assert_close(order[lattice.index_to_site], torch.arange(len(order)))
        torch.testing.assert_close(
            sample.metadata["auxiliary"]["physical_weights"],
            torch.full((len(order),), 0.125, dtype=torch.float64),
        )
        assert dataset.physical_measure_receipt["total_mass"] == 3
        assert dataset.physical_measure_receipt["metadata"]["periods"] == [2.0, 1.5]
        assert sample.metadata["physical_measure"] == policy["provider"]
    finally:
        dataset.close()


def test_periodic_geometry_rejects_unverified_support():
    coordinates = torch.cartesian_prod(torch.arange(4) / 2, torch.arange(3) / 3)
    periods = (2, 1)
    with pytest.raises(ValueError, match="period"):
        validate_periodic_lattice(coordinates, periods=None)
    with pytest.raises(ValueError, match="real numeric"):
        validate_periodic_lattice(coordinates * (1 + 1j), periods=periods)
    with pytest.raises(ValueError, match="grid shape"):
        validate_periodic_lattice(coordinates, periods=periods, grid_shape=(2, 6))
    with pytest.raises(ValueError, match="unmasked"):
        validate_periodic_lattice(coordinates, periods=periods, mask=coordinates[:, 0] > 0)
    with pytest.raises(ValueError, match="complete Cartesian"):
        validate_periodic_lattice(coordinates[:-1], periods=periods)
    with pytest.raises(ValueError, match="endpoint-free"):
        validate_periodic_lattice(coordinates, periods=(1.5, 1))
    duplicate = coordinates.clone()
    duplicate[0] = duplicate[1]
    with pytest.raises(ValueError, match="exactly once"):
        validate_periodic_lattice(duplicate, periods=periods)
    nonuniform = coordinates.clone()
    nonuniform[nonuniform[:, 0] == 0, 0] -= 0.125
    with pytest.raises(ValueError, match="uniform"):
        validate_periodic_lattice(nonuniform, periods=periods)
