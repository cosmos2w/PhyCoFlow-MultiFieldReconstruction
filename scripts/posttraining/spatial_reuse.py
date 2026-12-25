"""Reuse the sampled increment endpoints to stabilize a sparse Shape raster."""

from __future__ import annotations

from dataclasses import replace

from phycoflow_reconstruction.coherence.families.topology.geometry import (
    build_physical_cell_overlap_map,
)
from scripts.posttraining.spatial_support import Support


def reconstruct_cells(plan: Support, coordinates, *, grid_shape=(32, 128)):
    """Nonperiodic complete rectangular parent grid only. No new model queries.

    Reconstruct the physical control-cell averages from the union of queried
    sites. The map is fixed for the draw and identical for target and members.
    Keep the State quadrature and all directed Scale edges untouched.
    """
    raster = build_physical_cell_overlap_map(
        coordinates.detach().cpu(), plan.sites.cpu(), grid_shape=grid_shape
    )
    return replace(plan, cell_ids=raster.neighbor_indices, cell_weights=raster.neighbor_weights)
