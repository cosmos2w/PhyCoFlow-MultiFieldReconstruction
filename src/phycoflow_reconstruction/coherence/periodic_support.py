"""Complete uniform periodic lattices and their spatial SSS support."""

from dataclasses import dataclass

import numpy as np
import torch
from scipy.spatial import cKDTree

from .families.topology.geometry import build_raster_map
from .increment_scale import IncrementGeometry, IncrementStencil
from .spatial_support import SpatialDesign


@dataclass(frozen=True)
class PeriodicLattice:
    """Verified grid axes and the gather from native sites to lattice order."""

    axes: tuple[int, ...]
    shape: tuple[int, ...]
    periods: torch.Tensor
    pitch: torch.Tensor
    indices: torch.Tensor
    index_to_site: torch.Tensor


def _real_cpu_tensor(value):
    tensor = (
        value.detach().cpu()
        if isinstance(value, torch.Tensor)
        else torch.from_numpy(np.ascontiguousarray(value))
    )
    if tensor.is_complex() or tensor.dtype == torch.bool:
        raise ValueError("periodic coordinates, periods and shifts must be real numeric values")
    return tensor.double()


def validate_periodic_lattice(coordinates, *, periods, grid_shape=None, mask=None):
    """Verify an unmasked 1D, 2D or 3D uniform, endpoint-free lattice.

    Periods use raw units in active coordinate-column order. Constant columns
    are omitted. Fields keep their native site order. The returned gather
    arranges those sites in increasing coordinate order for FFTs and shifts.
    """
    xy = _real_cpu_tensor(coordinates)
    if xy.ndim != 2 or not xy.numel() or not torch.isfinite(xy).all():
        raise ValueError("periodic lattice requires finite coordinates [points, columns]")
    axes = tuple((xy.amax(0) > xy.amin(0)).nonzero().flatten().tolist())
    if not 1 <= len(axes) <= 3:
        raise ValueError("periodic lattice requires one to three active axes")
    try:
        period = _real_cpu_tensor(periods)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "periodic lattice requires an explicit period on each active axis"
        ) from exc
    if period.shape != (len(axes),) or not torch.isfinite(period).all() or (period <= 0).any():
        raise ValueError("periodic lattice requires a positive finite period on each active axis")
    if mask is not None:
        valid = torch.as_tensor(mask, device="cpu")
        if valid.shape != (len(xy),) or valid.dtype != torch.bool or not valid.all():
            raise ValueError("periodic lattice requires a complete unmasked native grid")

    active = xy[:, list(axes)]
    shape = tuple(column.unique().numel() for column in active.T)
    size = torch.tensor(shape)
    if size.prod().item() != len(xy):
        raise ValueError("periodic lattice requires a complete Cartesian grid")
    if grid_shape is not None and (
        any(type(count) is not int or count < 1 for count in grid_shape)
        or sorted(count for count in grid_shape if count > 1) != sorted(shape)
    ):
        raise ValueError("periodic lattice does not match the declared native grid shape")

    pitch = period / size
    relative = (active - active.amin(0)) / pitch
    rounded = relative.round()
    if (
        (rounded < 0).any()
        or (rounded >= size).any()
        or not torch.allclose(relative, rounded, rtol=0, atol=1e-4)
    ):
        raise ValueError("expected a uniform endpoint-free periodic lattice")
    indices = rounded.long()
    flat_indices = indices[:, 0]
    for count, column in zip(shape[1:], indices.T[1:], strict=True):
        flat_indices = flat_indices * count + column
    if not (torch.bincount(flat_indices, minlength=len(xy)) == 1).all():
        raise ValueError("periodic lattice requires each native grid site exactly once")
    index_to_site = torch.empty(len(xy), dtype=torch.long)
    index_to_site[flat_indices] = torch.arange(len(xy))
    return PeriodicLattice(axes, shape, period.clone(), pitch, indices, index_to_site)


def periodic_lattice_design(coordinates, displacements, *, periods, grid_shape):
    """Use exact lattice shifts and periodic block averages, in any native site order.

    Physical vectors are given in coordinate column order (x, y). Shape rows
    follow (height, width). Both raster dimensions must divide the native grid.
    An off-grid shift needs its own interpolated stencil.
    """
    xy = _real_cpu_tensor(coordinates)
    shifts = _real_cpu_tensor(displacements)
    if (
        xy.ndim != 2
        or xy.shape[1] != 2
        or shifts.ndim != 2
        or shifts.shape[1] != 2
        or not len(shifts)
        or not torch.isfinite(shifts).all()
    ):
        raise ValueError("finite 2D coordinates and physical shifts required")
    lattice = validate_periodic_lattice(xy, periods=periods)
    size = torch.tensor(lattice.shape)
    height, width = grid_shape
    if (
        len(lattice.shape) != 2
        or type(height) is not int
        or type(width) is not int
        or min(height, width) < 2
        or size[0] % width
        or size[1] % height
    ):
        raise ValueError("periodic Shape lattice must divide a complete rectangular domain")
    period, pitch, ij = lattice.periods, lattice.pitch, lattice.indices
    offsets = (shifts / pitch).round().long()
    wrapped = offsets.remainder(size)
    if (
        not torch.allclose(shifts / pitch, offsets.double(), rtol=0, atol=1e-5)
        or (wrapped == 0).all(dim=1).any()
        or len(wrapped.unique(dim=0)) != len(wrapped)
    ):
        raise ValueError("require distinct nonzero grid-aligned periodic displacements")
    points = torch.arange(len(xy))
    lookup = lattice.index_to_site.view(lattice.shape)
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
