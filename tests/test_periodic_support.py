import pytest
import torch

from phycoflow_reconstruction.coherence.increment_scale import increment_differences
from phycoflow_reconstruction.coherence.periodic_support import periodic_lattice_design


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
