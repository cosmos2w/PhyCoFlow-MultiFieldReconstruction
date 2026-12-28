"""Shared native or reduced spatial support for State, Scale and Shape."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from math import ceil, isfinite
from numbers import Real

import torch

from .families.topology.geometry import build_physical_cell_overlap_map
from .increment_scale import IncrementGeometry, IncrementStencil
from .measures import normalize_measure_weights

SparseProjection = Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]]


@dataclass(frozen=True)
class Support:
    """Native query IDs and all three observers' indices into those queries."""

    sites: torch.Tensor
    state_ids: torch.Tensor
    state_mass: torch.Tensor
    cell_ids: torch.Tensor
    cell_weights: torch.Tensor
    edges: IncrementGeometry

    def raster(self, fields):
        """Project values [..., query sites, fields] onto the declared Shape rows."""
        if fields.ndim < 2 or fields.shape[-2] != len(self.sites):
            raise ValueError("Shape fields must align with the common query sites")
        if self.cell_ids.shape[1] == 1:
            values = fields.index_select(-2, self.cell_ids[:, 0])
            return values * self.cell_weights[:, :1].to(values)
        values = fields[..., self.cell_ids, :]
        return (values * self.cell_weights[..., None]).sum(-2)

    def to(self, device):
        """Transfer the fixed support for model and observer use on a device."""
        return Support(
            self.sites.to(device),
            self.state_ids.to(device),
            self.state_mass.float().to(device),
            self.cell_ids.to(device),
            self.cell_weights.float().to(device),
            self.edges.to(device, torch.float32),
        )


def _rectangular_rows(coordinates, sites, grid_shape):
    raster = build_physical_cell_overlap_map(
        coordinates, sites, grid_shape=grid_shape, neighbors=4, power=2.0
    )
    return raster.neighbor_indices, raster.neighbor_weights


def reconstruct_cells(plan: Support, coordinates, *, grid_shape=(32, 128)):
    """Reproject a benchmark draw on its existing nonperiodic rectangular queries."""
    indices, weights = _rectangular_rows(coordinates.detach().cpu(), plan.sites.cpu(), grid_shape)
    return replace(
        plan, cell_ids=indices.to(plan.sites.device), cell_weights=weights.to(plan.sites.device)
    )


def _stratified_rows(mass, count, rng):
    """Draw one atom per equal CDF interval; keep repeated atoms as separate draws."""
    cdf = mass.double().cumsum(0)
    u = (torch.arange(count) + torch.rand(count, generator=rng, dtype=torch.float64)) / count
    return torch.searchsorted(cdf / cdf[-1], u, right=True)


def _draw_edges(stencil, count, rng):
    rows = _stratified_rows(stencil.edge_weights, count, rng)
    return IncrementStencil(
        stencil.origin_indices[rows],
        stencil.endpoint_indices[rows],
        stencil.endpoint_weights[rows],
        torch.full((count,), 1 / count, dtype=torch.float64),
    )


def _boolean_mask(mask, count, name):
    value = torch.as_tensor(mask, device="cpu").detach()
    if value.dtype != torch.bool or value.shape != (count,) or not value.any():
        raise ValueError(f"{name} must be a nonempty boolean mask aligned with the domain")
    return value


def _projection_rows(indices, weights, cell_mask, site_count):
    indices = torch.as_tensor(indices, device="cpu").detach()
    weights = torch.as_tensor(weights, device="cpu").detach()
    if (
        indices.ndim != 2
        or len(indices) != len(cell_mask)
        or not indices.shape[1]
        or indices.dtype not in (torch.int32, torch.int64)
        or weights.shape != indices.shape
        or weights.is_complex()
        or (indices < 0).any()
        or (indices >= site_count).any()
        or not torch.isfinite(weights).all()
        or (weights < 0).any()
        or (weights[~cell_mask] != 0).any()
        or not torch.allclose(weights.double().sum(1), cell_mask.double())
    ):
        raise ValueError("invalid Shape projection indices, weights or cell mask")
    return indices.long(), weights


def _directed_geometry(geometry, valid_mask):
    """Check valid edges against the native mask and make padding safe to gather."""
    geometry = geometry.to("cpu")
    stencils = []
    for stencil in geometry.stencils:
        active = stencil.edge_weights > 0
        origin = stencil.origin_indices[active]
        endpoint = stencil.endpoint_indices[active]
        weights = stencil.endpoint_weights[active]
        valid_endpoints = valid_mask[endpoint]
        if not valid_mask[origin].all() or ((weights > 0) & ~valid_endpoints).any():
            raise ValueError("positive Scale edges must stay on the valid native sites")
        if active.all() and valid_endpoints.all():
            stencils.append(stencil)
        else:
            endpoint = torch.where(valid_endpoints, endpoint, origin[:, None])
            stencils.append(
                IncrementStencil(origin, endpoint, weights, stencil.edge_weights[active])
            )
    return IncrementGeometry(geometry.point_count, tuple(stencils))


def _local_edges(stencils, lookup, site_count):
    return IncrementGeometry(
        site_count,
        tuple(
            IncrementStencil(
                lookup[stencil.origin_indices],
                lookup[stencil.endpoint_indices],
                stencil.endpoint_weights,
                stencil.edge_weights,
            )
            for stencil in stencils
        ),
    )


class SpatialDesign:
    """Declare native quadrature, Shape rows and valid Scale stencils once.

    An optional sparse projector maps sorted native IDs to local column indices
    and weights on the same Shape rows. It owns region boundaries, periodic
    distances and any interpolation policy for that domain. Native and sparse
    rows must respect the same Shape cell mask. The State measure and Scale
    stencils depend only on their declared masses and support.

    Supply cell masses that recover the native State measure when using the
    benchmark's one-State-draw-per-cell policy. Use ``None`` for other native
    Shape maps.
    """

    def __init__(
        self,
        mass,
        cells,
        weights,
        cell_mass,
        geometry: IncrementGeometry,
        *,
        valid_mask=None,
        cell_valid_mask=None,
        project_sparse: SparseProjection | None = None,
        exact_shape: bool = False,
    ):
        mass = torch.as_tensor(mass, device="cpu").detach()
        if mass.is_complex() or mass.shape != (geometry.point_count,):
            raise ValueError("native State masses must align with the Scale point layout")
        valid = (
            (mass > 0)
            if valid_mask is None
            else _boolean_mask(valid_mask, len(mass), "native mask")
        )
        self.mass = normalize_measure_weights(
            mass,
            valid,
            batch_size=1,
            point_count=len(mass),
            device=torch.device("cpu"),
            dtype=torch.float64,
        )[0]
        if not (self.mass[valid] > 0).all():
            raise ValueError("valid native State sites must carry positive mass")
        self._native_sites = valid.nonzero().flatten()
        self.geometry = _directed_geometry(geometry, valid)

        rows = torch.as_tensor(cells).shape
        if len(rows) != 2 or not rows[0]:
            raise ValueError("Shape projection requires at least one cell row")
        self.cell_valid_mask = (
            torch.ones(rows[0], dtype=torch.bool)
            if cell_valid_mask is None
            else _boolean_mask(cell_valid_mask, rows[0], "Shape cell mask")
        )
        self.cells, weights = _projection_rows(cells, weights, self.cell_valid_mask, len(mass))
        valid_cells = valid[self.cells]
        if ((weights > 0) & ~valid_cells).any():
            raise ValueError("positive Shape weights must stay on the valid native sites")
        self.cells = torch.where(valid_cells, self.cells, self._native_sites[0])
        weights = weights.double()
        row_mass = weights.sum(1, keepdim=True)
        self.weights = weights / torch.where(row_mass > 0, row_mass, 1.0)
        if project_sparse is not None and not callable(project_sparse):
            raise TypeError("sparse Shape projector must be callable")
        self._project_sparse = project_sparse
        self._exact_shape = exact_shape
        self.cell_mass = None
        if cell_mass is not None:
            self.cell_mass = torch.as_tensor(cell_mass, device="cpu", dtype=torch.float64).detach()
            if (
                self.cell_mass.shape != self.cell_valid_mask.shape
                or not self.cell_valid_mask.all()
                or not torch.isfinite(self.cell_mass).all()
                or not (self.cell_mass > 0).all()
            ):
                raise ValueError("the benchmark requires positive mass on every control cell")
            reconstructed = torch.zeros_like(self.mass).scatter_add_(
                0, self.cells.flatten(), (self.weights * self.cell_mass[:, None]).flatten()
            )
            if not torch.allclose(self.mass, reconstructed, rtol=2e-5, atol=1e-12):
                raise ValueError("control cells do not recover the native State measure")
            self.cdf = self.weights.cumsum(1).contiguous()
            self.cdf /= self.cdf[:, -1:].clone()

        lookup = self._lookup(self._native_sites)
        self._full = Support(
            self._native_sites,
            torch.arange(len(self._native_sites)),
            self.mass[self._native_sites],
            lookup[self.cells],
            self.weights,
            self.geometry
            if valid.all()
            else _local_edges(self.geometry.stencils, lookup, len(self._native_sites)),
        )

    @classmethod
    def rectangular(cls, coordinates, mass, geometry, grid_shape=(32, 128)):
        """Nonperiodic 2D grid with physical overlap and sparse four-neighbor IDW."""
        coordinates = torch.as_tensor(coordinates, device="cpu").detach()
        if coordinates.shape != (geometry.point_count, 2):
            raise ValueError("rectangular Shape coordinates must be [native points, 2]")
        grid_shape = tuple(grid_shape)

        def project(sites):
            return _rectangular_rows(coordinates, sites, grid_shape)

        cells, weights = project(torch.arange(len(coordinates)))
        cell_mass = torch.full((len(cells),), 1 / len(cells), dtype=torch.float64)
        return cls(mass, cells, weights, cell_mass, geometry, project_sparse=project)

    def full(self):
        """Use every valid native State site and every valid directed Scale edge."""
        return self._full

    def _lookup(self, sites):
        lookup = torch.full((len(self.mass),), -1, dtype=torch.long)
        lookup[sites] = torch.arange(len(sites))
        return lookup

    def _pack(self, points, stencils):
        used = [points]
        for stencil in stencils:
            used.extend((stencil.origin_indices, stencil.endpoint_indices.flatten()))
        sites = torch.unique(torch.cat(used), sorted=True)
        lookup = self._lookup(sites)
        return sites, lookup[points], _local_edges(stencils, lookup, len(sites))

    def draw(self, epoch, *, seed=73483, edge_count=4096):
        """Replay the spatial benchmark's fixed cell and total-edge draw counts."""
        if (
            type(epoch) is not int
            or epoch < 1
            or type(edge_count) is not int
            or edge_count < len(self.geometry.stencils)
        ):
            raise ValueError("need a positive epoch and at least one edge per lag")
        if self.cell_mass is None:
            raise ValueError("the benchmark draw requires physical control-cell masses")
        rng = torch.Generator().manual_seed(seed + epoch)
        u = torch.rand((len(self.cells), 1), generator=rng, dtype=torch.float64)
        choices = torch.searchsorted(self.cdf, u, right=True)
        points = self.cells.gather(1, choices).flatten()
        size, extra = divmod(edge_count, len(self.geometry.stencils))
        selected = tuple(
            _draw_edges(stencil, size + (index < extra), rng)
            for index, stencil in enumerate(self.geometry.stencils)
        )
        sites, state_ids, edges = self._pack(points, selected)
        return Support(
            sites, state_ids, self.cell_mass, state_ids[:, None], torch.ones_like(u), edges
        )

    def plan(self, fraction=1.0, epoch=1, *, seed=73483):
        """Share a fixed native plan or an epoch-specific fractional draw.

        Fraction applies separately to State and each lag's valid edges. The
        unique query count can be higher because each selected edge retains its
        interpolation endpoints. Shape reuses that union on every endpoint.
        """
        if (
            isinstance(fraction, bool)
            or not isinstance(fraction, Real)
            or not isfinite(fraction)
            or not 0 < fraction <= 1
        ):
            raise ValueError("spatial fraction must be finite and lie in (0, 1]")
        if type(epoch) is not int or epoch < 1:
            raise ValueError("spatial plan requires a positive epoch")
        if fraction == 1:
            return self.full()
        if self._project_sparse is None and not self._exact_shape:
            raise ValueError(
                "a reduced spatial plan requires a domain-aware sparse Shape projector"
            )

        rng = torch.Generator().manual_seed(seed + epoch)
        count = ceil(fraction * len(self._native_sites))
        native_mass = self._full.state_mass
        points = self._native_sites[_stratified_rows(native_mass, count, rng)]
        state_mass = torch.full((count,), 1 / count, dtype=torch.float64)
        selected = []
        for stencil in self.geometry.stencils:
            drawn = _draw_edges(stencil, ceil(fraction * len(stencil.origin_indices)), rng)
            endpoints = torch.where(
                drawn.endpoint_weights > 0, drawn.endpoint_indices, drawn.origin_indices[:, None]
            )
            selected.append(replace(drawn, endpoint_indices=endpoints))

        if self._exact_shape:
            full = self.full()
            lookup = self._lookup(full.sites)
            return replace(full, state_ids=lookup[points], state_mass=state_mass,
                           edges=_local_edges(selected, lookup, len(full.sites)))
        sites, state_ids, edges = self._pack(points, selected)
        if len(sites) == len(self._native_sites):
            cell_ids, cell_weights = self._full.cell_ids, self._full.cell_weights
        else:
            indices, weights = self._project_sparse(sites)
            cell_ids, cell_weights = _projection_rows(
                indices, weights, self.cell_valid_mask, len(sites)
            )
        return Support(sites, state_ids, state_mass, cell_ids, cell_weights, edges)
