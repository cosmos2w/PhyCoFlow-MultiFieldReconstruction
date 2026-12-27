"""One global-to-regional window family for Self and Mutual Increment Scale."""

from dataclasses import dataclass
from math import isfinite, prod

import torch


def validate_position(settings, dimensions):
    """The optional contrast is explicit. Omission preserves the original profile."""
    if not isinstance(settings, dict) or set(settings) != {"bins", "locality"}:
        raise ValueError("increment_position requires only bins and locality")
    alpha = settings["locality"]
    if type(alpha) not in (int, float) or not isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError("increment_position.locality must lie in [0, 1]")
    bins = settings["bins"]
    if (
        not isinstance(bins, (list, tuple))
        or len(bins) != dimensions
        or any(type(n) is not int or n < 1 for n in bins)
    ):
        raise ValueError("local increment bins require one positive count per coordinate axis")


@dataclass(frozen=True)
class IncrementPosition:
    """Frozen physical origin bins on one ordered lag bank."""

    geometry: object
    locality: float
    regions: tuple
    bins: tuple[int, ...]

    @classmethod
    def build(
        cls, coordinates, geometry, settings, *, sites=None, full_geometry=None, periods=None
    ):
        """Build on raw physical coordinates, including for a compacted epoch plan.

        For a fractional draw sites maps compact point IDs to native IDs. Always
        normalize by the fixed full-domain regional mass, even for an empty draw.
        """
        xy = torch.as_tensor(coordinates, device="cpu", dtype=torch.float64).detach()
        full = geometry if full_geometry is None else full_geometry
        if xy.ndim != 2 or len(xy) != full.point_count or not torch.isfinite(xy).all():
            raise ValueError("expected finite native coordinates for increment regions")
        validate_position(settings, xy.shape[1])
        regions = []
        bins = settings["bins"]
        size = prod(bins)
        if size > len(xy):
            raise ValueError("more increment regions than native sites")
        ids = torch.zeros(len(xy), dtype=torch.long)
        if periods is not None:
            from .periodic_support import validate_periodic_lattice

            lattice = validate_periodic_lattice(xy, periods=periods)
            if len(lattice.shape) != xy.shape[1]:
                raise ValueError("periodic bins require active axes only")
        for dim, (axis, count) in enumerate(zip(xy.T, bins, strict=True)):
            lo, hi = axis.aminmax()
            if hi == lo and count != 1:
                raise ValueError("cannot partition a constant coordinate axis")
            if count > 1:
                if periods is None:
                    rank = ((axis - lo) / (hi - lo) * count).long().clamp_max(count - 1)
                else:
                    rank = (lattice.indices[:, dim] * count) // lattice.shape[dim]
                ids = ids * count + rank
        if sites is None:
            sites = torch.arange(len(xy))
        sites = torch.as_tensor(sites, device="cpu")
        if (
            sites.dtype != torch.long
            or sites.shape != (geometry.point_count,)
            or (sites < 0).any()
            or (sites >= len(xy)).any()
            or sites.unique().numel() != len(sites)
        ):
            raise ValueError("invalid increment site map")
        for edge, native in zip(geometry.stencils, full.stencils, strict=True):
            mass = torch.zeros(size, dtype=torch.float64).index_add_(
                0, ids[native.origin_indices.cpu()], native.edge_weights.cpu().double()
            )
            region = ids[sites[edge.origin_indices.cpu()]]
            if ((mass[region] == 0) & (edge.edge_weights.cpu() > 0)).any():
                raise ValueError("sampled increment lies outside full regional support")
            scale = torch.where(mass > 0, mass.rsqrt(), 0)
            device = edge.edge_weights.device
            regions.append((region.to(device), scale.to(device), mass.sqrt().to(device)))
        return cls(geometry, settings["locality"], tuple(regions), tuple(bins))

    @property
    def resolved(self):
        return self.locality > 0 and self.regions[0][1].numel() > 1

    def project(self, lag, columns, pairs, mass):
        """Blend windows before the norm. The global direction has unit gain."""
        ids, inverse, root = self.regions[lag]
        ids = ids.to(mass.device)
        inverse, root = inverse.to(mass), root.to(mass)
        fraction = self.locality**0.5
        rows = []
        for left, right in pairs:
            values = columns[left] * columns[right] * mass
            sums = values.new_zeros((*values.shape[:-1], len(root)))
            regional = sums.index_add_(-1, ids, values) * inverse
            if fraction < 1:
                mean = values.sum(-1, keepdim=True)
                regional = fraction * regional + (1 - fraction) * mean * root
            rows.append(regional)
        return torch.stack(rows, dim=-2)
