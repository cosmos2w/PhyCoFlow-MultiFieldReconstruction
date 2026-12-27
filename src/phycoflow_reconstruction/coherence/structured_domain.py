"""Static, colocated planar observations on a structured physical domain."""

from dataclasses import dataclass

import numpy as np
import torch
from scipy.ndimage import label
from scipy.spatial import cKDTree

from .increment_scale import IncrementGeometry, IncrementStencil
from .spatial_support import SpatialDesign


def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _check_perimeter(grid):
    """Positive local Jacobians require a simple outer ring for global injectivity."""
    ring = np.concatenate((grid[0, :-1], grid[:-1, -1], grid[-1, :0:-1], grid[:0:-1, 0]))
    end = np.roll(ring, -1, axis=0)
    step = end - ring
    pairs = cKDTree((ring + end) / 2).query_pairs(
        np.linalg.norm(step, axis=1).max(), output_type="ndarray"
    )
    i, j = pairs.T
    other = (j - i > 1) & (j - i < len(ring) - 1)

    def straddles(i, j):
        return _cross(step[i], ring[j] - ring[i]) * _cross(step[i], end[j] - ring[i]) <= 0

    lo, hi = np.minimum(ring, end), np.maximum(ring, end)
    overlaps = (np.maximum(lo[i], lo[j]) <= np.minimum(hi[i], hi[j])).all(1)
    if np.any(other & overlaps & straddles(i, j) & straddles(j, i)):
        raise ValueError("self-intersecting structured perimeter")


@dataclass(frozen=True)
class StructuredDomain:
    """Site IDs are row-major storage offsets. Observers use sorted compact IDs."""

    xy: torch.Tensor
    mask: torch.Tensor
    mass: torch.Tensor
    quads: np.ndarray
    lines: np.ndarray
    placement: str
    units: str
    crs: str

    @classmethod
    def build(cls, coordinates, valid, *, placement, units, crs, metric, weights=None):
        grid = np.asarray(coordinates, dtype=np.float64)
        valid = np.asarray(valid)
        if (
            valid.ndim != 2
            or min(valid.shape) < 2
            or valid.dtype != bool
            or grid.shape != (*valid.shape, 2)
            or not np.isfinite(grid).all()
            or not valid.any()
        ):
            raise ValueError(
                "need finite planar [H,W,2] coordinates and a static boolean [H,W] mask"
            )
        if (
            metric != "euclidean"
            or units not in ("m", "km")
            or not isinstance(crs, str)
            or not crs.strip()
            or any(t in crs.lower() for t in ("4326", "degree", "latlon", "lonlat", "crs84"))
        ):
            raise ValueError("project geographic data to a declared planar CRS in m or km")
        if placement not in ("node", "cell") or (placement == "cell" and weights is None):
            raise ValueError(
                "colocate all fields on nodes or cell centers with explicit cell areas"
            )
        ids = np.arange(valid.size).reshape(valid.shape)
        cells = np.stack([ids[:-1, :-1], ids[:-1, 1:], ids[1:, 1:], ids[1:, :-1]], -1).reshape(
            -1, 4
        )
        xy = grid.reshape(-1, 2)
        corners = xy[cells]
        sides = np.roll(corners, -1, axis=1) - corners
        jac = _cross(sides, -np.roll(sides, 1, axis=1))
        if not np.all(jac > 0):
            raise ValueError(
                "nonpositive structured Jacobian: check folds and orient columns x, rows y"
            )
        _check_perimeter(grid)
        keep = valid.ravel()[cells].all(1)
        quads = cells[keep]
        if weights is None:
            # Integrate the Q1 basis against the affine Jacobian on the unit square.
            basis = np.array([[4, 2, 1, 2], [2, 4, 2, 1], [1, 2, 4, 2], [2, 1, 2, 4]]) / 36
            weights = np.bincount(
                quads.ravel(), (jac[keep] @ basis).ravel(), minlength=valid.size
            ).reshape(valid.shape)
        mass = np.asarray(weights, dtype=np.float64)
        if (
            mass.shape != valid.shape
            or not np.isfinite(mass).all()
            or not np.all(mass[valid] > 0)
            or np.any(mass[~valid] != 0)
        ):
            raise ValueError(
                "supply positive physical areas on every valid site including thin channels, zero elsewhere"
            )
        # Retain valid links without incident valid quads (one-site channels).
        covered = keep.reshape(ids.shape[0] - 1, ids.shape[1] - 1)
        horizontal = valid[:, :-1] & valid[:, 1:]
        vertical = valid[:-1, :] & valid[1:, :]
        horizontal[:-1] &= ~covered
        horizontal[1:] &= ~covered
        vertical[:, :-1] &= ~covered
        vertical[:, 1:] &= ~covered
        lines = np.concatenate(
            [
                np.stack([p[m], q[m]], 1)
                for p, q, m in (
                    (ids[:, :-1], ids[:, 1:], horizontal),
                    (ids[:-1, :], ids[1:, :], vertical),
                )
            ]
        )
        return cls(
            torch.from_numpy(xy.copy()),
            torch.from_numpy(valid.copy()),
            torch.from_numpy(mass.flatten()),
            quads,
            lines,
            placement,
            units,
            crs,
        )

    @property
    def sites(self):
        return self.mask.flatten().nonzero().flatten()

    def describe(self):
        grid = self.xy.view(*self.mask.shape, 2)
        rectangular = (grid[..., 0] == grid[0, :, 0]).all() and (
            grid[..., 1] == grid[:, 0:1, 1]
        ).all()
        geometry = "rectilinear" if rectangular else "curvilinear"
        return {
            "geometry_class": geometry if self.mask.all() else f"masked_{geometry}",
            "provider": "structured_domain",
            "coordinate_units": self.units,
            "crs": self.crs,
            "metric": "euclidean",
            "placement": self.placement,
            "boundary": "no_extrapolation_nonperiodic",
            "connectivity": "four_neighbor_all_corners_v1",
            "interpolation": "visible_p1_00_11_v1",
            "topology": "masked_vertex_lower_star_v1",
            "valid_sites": int(self.mask.sum()),
            "valid_cells": len(self.quads),
            "channel_edges": len(self.lines),
            "components": int(label(self.mask.numpy())[1]),
            "area": float(self.mass.sum()),
        }

    def design(self, geometry):
        ids = torch.arange(self.mask.numel())[:, None]
        valid = self.mask.flatten()
        return SpatialDesign(
            self.mass,
            ids,
            valid[:, None].double(),
            None,
            geometry,
            valid_mask=valid,
            cell_valid_mask=valid,
            exact_shape=True,
        )

    def increments(self, displacements):
        xy = self.xy.numpy()
        # Query bounded batches of segment/cell candidates. A midpoint ball
        # contains every intersecting element center by the triangle inequality.
        elements = []
        for indices in (self.quads, self.lines):
            if len(indices):
                vertices = xy[indices]
                centers = vertices.mean(1)
                radii = np.linalg.norm(vertices - centers[:, None], axis=2).max(1)
                # Keep a few large offshore cells from inflating every coastal search.
                groups = np.floor(np.log2(radii))
                for size in np.unique(groups):
                    take = groups == size
                    elements.append((indices[take], cKDTree(centers[take]), radii[take].max()))
        sites = self.sites.numpy()
        stencils = []
        for vector in displacements:
            b = np.asarray(vector, dtype=np.float64)
            if b.shape != (2,) or not np.isfinite(b).all() or not np.linalg.norm(b):
                raise ValueError("expected nonzero finite planar displacements")
            if (abs(b) > np.ptp(xy, axis=0)).any():
                raise ValueError(f"no admissible straight increments for displacement {vector}")
            batch = max(
                1,
                min(
                    2048,
                    int(65536 * min((r for _, _, r in elements), default=1) / np.linalg.norm(b)),
                ),
            )
            chunks = [
                _visible(xy, sites[i : i + batch], b, elements) for i in range(0, len(sites), batch)
            ]
            if not any(chunks):
                raise ValueError(f"no admissible straight increments for displacement {vector}")
            origin, target, coeff = (
                torch.from_numpy(np.concatenate(part))
                for part in zip(*(row for row in chunks if row), strict=True)
            )
            mass = self.mass[origin]
            stencils.append(IncrementStencil(origin, target, coeff, mass / mass.sum()))
        return IncrementGeometry(len(xy), tuple(stencils))


def _visible(xy, origins, b, elements):
    """Clip rays to valid elements, then require gap-free coverage of [0,1]."""
    starts = xy[origins]
    length = np.linalg.norm(b)
    eps = 1e-10
    intervals = []
    for indices, tree, radius in elements:
        # Bound search width even for multi-cell lags. Consecutive midpoint
        # balls cover the complete segment, including grazing intersections.
        pieces = 1 if length <= 16 * radius else int(np.ceil(length / (4 * radius)))
        half_step = b / (2 * pieces)
        count = tree.n
        candidates = []
        for part in range(pieces):
            hits = tree.query_ball_point(
                starts + (2 * part + 1) * half_step, (radius + length / (2 * pieces)) * (1 + eps)
            )
            if any(hits):
                row = np.repeat(np.arange(len(origins)), [len(h) for h in hits])
                candidates.append(row * count + np.concatenate(hits).astype(np.int64))
        if not candidates:
            continue
        keys = candidates[0] if len(candidates) == 1 else np.unique(np.concatenate(candidates))
        row, cell = np.divmod(keys, count)
        nodes = indices[cell]
        if nodes.shape[1] == 4:
            p = xy[nodes]
            sides = np.roll(p, -1, axis=1) - p
            offset = _cross(sides, starts[row, None] - p)
            slope = _cross(sides, b)
            # Inside iff offset + t*slope >= 0 at each oriented side.
            parallel = abs(slope) <= eps * np.linalg.norm(sides, axis=2) * length
            t = -offset / np.where(parallel, 1, slope)
            lo = np.where(~parallel & (slope > 0), t, 0).max(1).clip(min=0)
            hi = np.where(~parallel & (slope < 0), t, 1).min(1).clip(max=1)
            ok = ~np.any(
                parallel & (offset < -eps * np.linalg.norm(sides, axis=2) * length), axis=1
            )
        else:
            delta = xy[nodes] - starts[row, None]
            ok = (abs(_cross(delta, b)) <= eps * length**2).all(1)
            t = (delta @ b) / length**2
            lo, hi = t.min(1).clip(min=0), t.max(1).clip(max=1)
            nodes = nodes[:, [0, 1, 1, 1]]
        ok &= hi > lo
        if ok.any():
            intervals.append((row[ok], lo[ok], hi[ok], nodes[ok]))
    if not intervals:
        return None
    row, lo, hi, nodes = (np.concatenate(part) for part in zip(*intervals, strict=True))
    order = np.lexsort((lo, row))
    row, lo, hi = row[order], lo[order], hi[order]
    # Prefix max, reset at each origin by separating consecutive rows by 2.
    previous = np.maximum.accumulate(hi + 2 * row)
    gap = lo > np.maximum(0, np.r_[0, previous[:-1]] - 2 * row) + eps
    blocked = np.bincount(row[gap], minlength=len(origins)) > 0
    end = np.flatnonzero((hi >= 1 - eps) & ~blocked[row])
    if not len(end):
        return None
    end = end[np.unique(row[end], return_index=True)[1]]
    origin = origins[row[end]]
    target = starts[row[end]] + b
    vertices = nodes[order[end]]
    a, _c, d, _e = xy[vertices].transpose(1, 0, 2)
    lower = _cross(d - a, target - a) <= 0
    ids = np.where(lower[:, None], vertices[:, [0, 1, 2]], vertices[:, [0, 2, 3]])
    x, y, z = xy[ids].transpose(1, 0, 2)
    det = _cross(y - x, z - x)
    line = vertices[:, 1] == vertices[:, 3]
    det[line] = 1
    u, v = _cross(target - x, z - x) / det, _cross(y - x, target - x) / det
    u[line] = np.linalg.norm(target[line] - x[line], axis=1) / np.linalg.norm(
        y[line] - x[line], axis=1
    )
    v[line] = 0
    coeff = np.stack([1 - u - v, u, v], 1)
    if (coeff < -1e-7).any():
        raise ValueError("ill-conditioned physical interpolation; check coordinates and units")
    coeff = coeff.clip(min=0)
    return origin, ids, coeff / coeff.sum(1, keepdims=True)
