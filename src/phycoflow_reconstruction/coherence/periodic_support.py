"""Spatial SSS on a uniform, endpoint-free, doubly periodic physical lattice."""

import numpy as np
import torch
from scipy.spatial import cKDTree

from .families.topology.geometry import build_raster_map
from .increment_scale import IncrementGeometry, IncrementStencil
from .spatial_support import SpatialDesign


def periodic_lattice_design(coordinates, displacements, *, periods, grid_shape):
    """Use exact lattice shifts and periodic block averages, in any native site order.

    Physical vectors are given in coordinate column order (x, y). Shape rows
    follow (height, width). Both raster dimensions must divide the native grid.
    An off-grid shift needs its own interpolated stencil.
    """
    xy = torch.as_tensor(coordinates, dtype=torch.float64, device="cpu").detach()
    period = torch.as_tensor(periods, dtype=torch.float64, device="cpu")
    shifts = torch.as_tensor(displacements, dtype=torch.float64, device="cpu")
    if (
        xy.ndim != 2
        or xy.shape[1] != 2
        or not xy.numel()
        or not torch.isfinite(xy).all()
        or period.shape != (2,)
        or not torch.isfinite(period).all()
        or (period <= 0).any()
        or shifts.ndim != 2
        or shifts.shape[1] != 2
        or not len(shifts)
        or not torch.isfinite(shifts).all()
    ):
        raise ValueError("finite 2D coordinates, positive periods and physical shifts required")
    size = torch.tensor([xy[:, axis].unique().numel() for axis in range(2)])
    height, width = grid_shape
    if (
        min(size) < 2
        or size.prod() != len(xy)
        or type(height) is not int
        or type(width) is not int
        or min(height, width) < 2
        or size[0] % width
        or size[1] % height
    ):
        raise ValueError("periodic Shape lattice must divide a complete rectangular domain")
    pitch = period / size
    relative = (xy - xy.amin(0)) / pitch
    ij = relative.round().long()
    if (
        (ij >= size).any()
        or ij.unique(dim=0).size(0) != len(xy)
        or not torch.allclose(relative, ij.double(), rtol=0, atol=1e-4)
    ):
        raise ValueError("expected a uniform endpoint-free periodic lattice")
    offsets = (shifts / pitch).round().long()
    wrapped = offsets.remainder(size)
    if (
        not torch.allclose(shifts / pitch, offsets.double(), rtol=0, atol=1e-5)
        or (wrapped == 0).all(dim=1).any()
        or len(wrapped.unique(dim=0)) != len(wrapped)
    ):
        raise ValueError("require distinct nonzero grid-aligned periodic displacements")
    points = torch.arange(len(xy))
    lookup = torch.empty(tuple(size.tolist()), dtype=torch.long)
    lookup[ij[:, 0], ij[:, 1]] = points
    mass = torch.full((len(xy),), 1 / len(xy), dtype=torch.float64)
    stencils = []
    for offset in offsets:
        x, y = (ij + offset).remainder(size).T
        endpoint = lookup[x, y, None]
        stencils.append(
            IncrementStencil(points, endpoint, torch.ones_like(endpoint, dtype=xy.dtype), mass)
        )
    raster = build_raster_map(
        xy,
        grid_shape=grid_shape,
        periodic=True,
        periods=tuple(period.tolist()),
        antialias_downsample=True,
    )
    cells = raster.neighbor_indices
    weights = raster.neighbor_weights.double()
    # Fix the physical raster across epochs, including the seam. Reconstruct at
    # native nodes first to avoid shifting the raster origin with the sample.
    centers = (ij * pitch).numpy()

    def project(sites):
        tree = cKDTree(centers[sites.numpy()], boxsize=period.numpy())
        distance, indices = tree.query(centers, k=list(range(1, min(len(sites), 4) + 1)))
        exact = distance == 0
        w = np.where(exact.any(axis=1, keepdims=True), exact, np.maximum(distance, 1e-100) ** -2)
        w /= w.sum(axis=1, keepdims=True)
        return (
            torch.from_numpy(indices)[cells].flatten(1),
            (torch.from_numpy(w)[cells] * weights[..., None]).flatten(1),
        )

    return SpatialDesign(
        mass,
        cells,
        weights,
        torch.full((len(cells),), 1 / len(cells), dtype=xy.dtype),
        IncrementGeometry(len(xy), tuple(stencils)),
        project_sparse=project,
    )
