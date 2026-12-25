"""Physical quadrature for the full versus redrawn SSS comparison."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from phycoflow_reconstruction.coherence.families.topology.geometry import (
    build_physical_cell_overlap_map,
)
from phycoflow_reconstruction.coherence.increment_scale import IncrementGeometry, IncrementStencil


@dataclass(frozen=True)
class Support:
    sites: torch.Tensor
    state_ids: torch.Tensor
    state_mass: torch.Tensor
    cell_ids: torch.Tensor
    cell_weights: torch.Tensor
    edges: IncrementGeometry

    def raster(self, fields):
        if self.cell_ids.shape[1] == 1:
            return fields.index_select(-2, self.cell_ids[:, 0])
        values = fields[..., self.cell_ids, :]
        return (values * self.cell_weights[..., None]).sum(-2)

    def to(self, device):
        return Support(
            self.sites.to(device),
            self.state_ids.to(device),
            self.state_mass.float().to(device),
            self.cell_ids.to(device),
            self.cell_weights.float().to(device),
            self.edges.to(device, torch.float32),
        )


def _draw_edges(stencil, count, rng):
    """One uniform physical-mass draw per equal CDF stratum, retaining interpolation rows."""
    mass = stencil.edge_weights.double()
    cdf = mass.cumsum(0)
    u = (torch.arange(count) + torch.rand(count, generator=rng, dtype=torch.float64)) / count
    rows = torch.searchsorted(cdf / cdf[-1], u, right=True)
    return IncrementStencil(
        stencil.origin_indices[rows],
        stencil.endpoint_indices[rows],
        stencil.endpoint_weights[rows],
        torch.full((count,), 1 / count, dtype=torch.float64),
    )


class SpatialDesign:
    """A common native site order for State, the physical raster and the edge bank.

    Positive projection rows represent conditional site masses within fixed cells.
    Cell masses times these rows must recover the native State measure.
    """

    def __init__(self, mass, cells, weights, cell_mass, geometry):
        self.mass = mass.detach().cpu().double().flatten()
        self.mass = self.mass / self.mass.sum()
        self.cells = cells.cpu().long()
        self.weights = weights.cpu().double()
        self.cell_mass = cell_mass.cpu().double()
        self.geometry = geometry
        if (
            self.mass.numel() != geometry.point_count
            or self.cells.shape != self.weights.shape
            or self.cells.ndim != 2
            or len(self.cell_mass) != len(self.cells)
            or self.cells.min() < 0
            or self.cells.max() >= len(self.mass)
            or not torch.isfinite(self.weights).all()
            or (self.weights < 0).any()
            or not (self.cell_mass > 0).all()
            or not (self.mass > 0).all()
            or not torch.allclose(self.weights.sum(1), torch.ones_like(self.cell_mass))
        ):
            raise ValueError("invalid common control cells")
        self.weights = self.weights / self.weights.sum(1, keepdim=True)
        reconstructed = torch.zeros_like(self.mass).scatter_add_(
            0, self.cells.flatten(), (self.weights * self.cell_mass[:, None]).flatten()
        )
        if not torch.allclose(self.mass, reconstructed, rtol=2e-5, atol=1e-12):
            raise ValueError("control cells do not recover the native State measure")
        self.cdf = self.weights.cumsum(1).contiguous()
        self.cdf /= self.cdf[:, -1:].clone()

    @classmethod
    def rectangular(cls, coordinates, mass, geometry, grid_shape=(32, 128)):
        grid = build_physical_cell_overlap_map(
            coordinates, torch.arange(len(mass)), grid_shape=grid_shape
        )
        n = grid_shape[0] * grid_shape[1]
        return cls(
            mass,
            grid.neighbor_indices,
            grid.neighbor_weights,
            torch.full((n,), 1 / n, dtype=torch.float64),
            geometry,
        )

    def full(self):
        ids = torch.arange(len(self.mass))
        return Support(ids, ids, self.mass, self.cells, self.weights, self.geometry)

    def draw(self, epoch, *, seed=73483, edge_count=4096):
        if epoch < 1 or edge_count < len(self.geometry.stencils):
            raise ValueError("need a positive epoch and at least one edge per lag")
        rng = torch.Generator().manual_seed(seed + epoch)
        u = torch.rand((len(self.cells), 1), generator=rng, dtype=torch.float64)
        choices = torch.searchsorted(self.cdf, u, right=True)
        points = self.cells.gather(1, choices).flatten()
        size, extra = divmod(edge_count, len(self.geometry.stencils))
        selected = tuple(
            _draw_edges(s, size + (i < extra), rng) for i, s in enumerate(self.geometry.stencils)
        )
        sites = torch.unique(
            torch.cat(
                [
                    points,
                    *(
                        ids
                        for s in selected
                        for ids in (s.origin_indices, s.endpoint_indices.flatten())
                    ),
                ]
            ),
            sorted=True,
        )
        lookup = torch.full((len(self.mass),), -1, dtype=torch.long)
        lookup[sites] = torch.arange(len(sites))
        edges = IncrementGeometry(
            len(sites),
            tuple(
                IncrementStencil(
                    lookup[s.origin_indices],
                    lookup[s.endpoint_indices],
                    s.endpoint_weights,
                    s.edge_weights,
                )
                for s in selected
            ),
        )
        return Support(
            sites,
            lookup[points],
            self.cell_mass,
            lookup[points][:, None],
            torch.ones_like(u),
            edges,
        )
