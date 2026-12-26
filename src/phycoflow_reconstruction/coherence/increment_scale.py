"""Signed self and mutual Scale curves on one fixed physical edge measure."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, prod

import numpy as np
import torch

from .families.multiscale_spectrum.losses import vector_energy_score
from .query_sampling import QueryBatch, index_pair, pair_count

VERSION = "scale_increment_self_mutual_v1"
PAIRED_VERSION = "scale_increment_self_mutual_paired_v1"
EMPIRICAL_VERSION = "scale_increment_self_mutual_empirical_v1"


@dataclass(frozen=True)
class IncrementStencil:
    """One displacement, with a unit-sum interpolant and normalized origin masses.

    Shapes are [edges], [edges, neighbors], [edges, neighbors] and [edges].
    The caller encodes masks, periodic seams and barriers in the fixed indices
    and masses. All fields share the same stencil.
    """

    origin_indices: torch.Tensor
    endpoint_indices: torch.Tensor
    endpoint_weights: torch.Tensor
    edge_weights: torch.Tensor

    def __post_init__(self):
        origin = torch.as_tensor(self.origin_indices).detach()
        endpoint = torch.as_tensor(self.endpoint_indices).detach()
        interpolation = torch.as_tensor(self.endpoint_weights).detach()
        mass = torch.as_tensor(self.edge_weights).detach()
        if (
            origin.ndim != 1
            or not origin.numel()
            or endpoint.ndim != 2
            or endpoint.shape[0] != origin.numel()
            or not endpoint.shape[1]
            or interpolation.shape != endpoint.shape
            or mass.shape != origin.shape
            or origin.dtype not in (torch.int32, torch.int64)
            or endpoint.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError("invalid increment stencil shapes or indices")
        if interpolation.is_complex() or mass.is_complex():
            raise ValueError("increment stencil weights must be real")
        interpolation = interpolation.to(
            dtype=torch.promote_types(interpolation.dtype, torch.float32)
        )
        mass = mass.to(dtype=torch.promote_types(mass.dtype, torch.float32))
        row_mass = interpolation.sum(-1)
        if (
            (origin < 0).any()
            or (endpoint < 0).any()
            or not torch.isfinite(interpolation).all()
            or not torch.isfinite(mass).all()
            or (interpolation < 0).any()
            or (mass < 0).any()
            or not torch.allclose(row_mass, torch.ones_like(row_mass))
            or not torch.allclose(mass.sum(), mass.new_ones(()))
        ):
            raise ValueError("increment stencil requires normalized weights and valid indices")
        object.__setattr__(self, "origin_indices", origin.long())
        object.__setattr__(self, "endpoint_indices", endpoint.long())
        object.__setattr__(self, "endpoint_weights", interpolation)
        object.__setattr__(self, "edge_weights", mass)


@dataclass(frozen=True)
class IncrementGeometry:
    """Ordered stencils on a fixed point layout."""

    point_count: int
    stencils: tuple[IncrementStencil, ...]

    def __post_init__(self):
        stencils = tuple(self.stencils)
        if (
            self.point_count < 1
            or not stencils
            or any(
                max(int(stencil.origin_indices.max()), int(stencil.endpoint_indices.max()))
                >= self.point_count
                for stencil in stencils
            )
        ):
            raise ValueError("increment geometry has empty support or an out-of-range point index")
        object.__setattr__(self, "stencils", stencils)

    def to(self, device, dtype=None):
        """Keep fixed index and weight tensors with the scoring fields."""
        device = torch.device(device)
        return IncrementGeometry(
            self.point_count,
            tuple(
                IncrementStencil(
                    stencil.origin_indices.to(device=device),
                    stencil.endpoint_indices.to(device=device),
                    stencil.endpoint_weights.to(device=device, dtype=dtype),
                    stencil.edge_weights.to(device=device, dtype=dtype),
                )
                for stencil in self.stencils
            ),
        )


def rectangular_increment_geometry(
    coordinates, displacements, *, max_origins=None, seed=0, origin_masses=None
):
    """Build nonperiodic multilinear stencils on a complete Cartesian grid.

    Coordinates [points, dimensions] and displacements [lags, dimensions] use
    the same raw coordinate units and axis order. Coordinates can be unevenly
    spaced and can follow any fixed point order. This constructor is for a
    rectangular domain without internal barriers. Origin masses default to
    uniform site mass. An optional cap takes the first eligible sites for each
    displacement in a shared seeded permutation, making the origin banks
    nested as the cap grows.
    """
    points = torch.as_tensor(coordinates, dtype=torch.float64, device="cpu").detach().numpy()
    shifts = torch.as_tensor(displacements, dtype=torch.float64, device="cpu").detach().numpy()
    if (
        points.ndim != 2
        or not points.size
        or shifts.ndim != 2
        or shifts.shape[1] != points.shape[1]
        or not len(shifts)
        or not np.isfinite(points).all()
        or not np.isfinite(shifts).all()
        or np.any(np.all(shifts == 0, axis=1))
        or (max_origins is not None and (type(max_origins) is not int or max_origins < 1))
    ):
        raise ValueError("invalid coordinates, displacements or origin cap")
    site_count, dimension = points.shape
    axes_and_ranks = [np.unique(column, return_inverse=True) for column in points.T]
    grid_shape = tuple(len(axis) for axis, _ in axes_and_ranks)
    strides = [prod(grid_shape[axis + 1 :]) for axis in range(dimension)]
    flat_indices = sum(rank * stride for (_, rank), stride in zip(axes_and_ranks, strides))
    if prod(grid_shape) != site_count or len(np.unique(flat_indices)) != site_count:
        raise ValueError("increment geometry requires a full Cartesian grid without duplicates")
    flat_to_point = np.argsort(flat_indices)
    masses = (
        np.ones(site_count)
        if origin_masses is None
        else torch.as_tensor(origin_masses, dtype=torch.float64, device="cpu").detach().numpy()
    )
    if (
        masses.shape != (site_count,)
        or not np.isfinite(masses).all()
        or np.any(masses < 0)
        or not np.any(masses > 0)
    ):
        raise ValueError("invalid increment origin masses")
    origin_order = (
        np.arange(site_count)
        if max_origins is None or max_origins >= site_count
        else np.random.default_rng(seed).permutation(site_count)
    )
    lower = np.array([axis[0] for axis, _ in axes_and_ranks])
    upper = np.array([axis[-1] for axis, _ in axes_and_ranks])
    rounding = 8 * np.finfo(points.dtype).eps * np.maximum(np.abs(lower), np.abs(upper))
    stencils = []
    for shift in shifts:
        shifted = points + shift
        valid = np.all((shifted >= lower - rounding) & (shifted <= upper + rounding), axis=1)
        available = origin_order[valid[origin_order] & (masses[origin_order] > 0)]
        origins = np.sort(available[:max_origins])
        if not origins.size or np.any((upper == lower) & (shift != 0)):
            raise ValueError(f"displacement {shift.tolist()} has no supported origins")
        targets = shifted[origins].clip(lower, upper)
        indices = np.zeros((len(origins), 1), dtype=np.int64)
        weights = np.ones_like(indices, dtype=np.float64)
        for axis_number, ((axis, rank), stride) in enumerate(zip(axes_and_ranks, strides)):
            if shift[axis_number] == 0:
                indices += rank[origins, None] * stride
                continue
            target = targets[:, axis_number]
            high = np.searchsorted(axis, target)
            low = np.where(axis[high] == target, high, np.maximum(high - 1, 0))
            if np.array_equal(low, high):
                indices += high[:, None] * stride
                continue
            width = axis[high] - axis[low]
            fraction = np.divide(
                target - axis[low], width, out=np.zeros_like(target), where=width != 0
            )
            brackets = np.stack((low, high), axis=-1)
            interpolation = np.stack((1.0 - fraction, fraction), axis=-1)
            indices = (indices[:, :, None] + brackets[:, None, :] * stride).reshape(
                len(origins), -1
            )
            weights = (weights[:, :, None] * interpolation[:, None, :]).reshape(len(origins), -1)
        edge_masses = masses[origins]
        stencils.append(
            IncrementStencil(
                origins, flat_to_point[indices], weights, edge_masses / edge_masses.sum()
            )
        )
    return IncrementGeometry(site_count, tuple(stencils))


def increment_differences(fields, stencil):
    """Pointwise differences [..., edges, channels] for one fixed stencil."""
    if fields.ndim < 2 or not fields.is_floating_point():
        raise ValueError("increment fields must be floating point [..., points, channels]")
    with torch.autocast(device_type=fields.device.type, enabled=False):
        fields = fields.to(dtype=torch.promote_types(fields.dtype, torch.float32))
        values_at_origins = fields.index_select(-2, stencil.origin_indices.to(fields.device))
        neighbors = stencil.endpoint_indices.to(fields.device).unbind(-1)
        differences = fields.index_select(-2, neighbors[0]) - values_at_origins
        if len(neighbors) > 1:
            weights = stencil.endpoint_weights.to(fields).unbind(-1)
            differences = differences * weights[0][:, None]
            for ids, weight in zip(neighbors[1:], weights[1:]):
                differences = differences.addcmul(
                    fields.index_select(-2, ids) - values_at_origins, weight[:, None]
                )
        return differences


def increment_products(fields, geometry, pairs, *, position=None):
    """Raw signed products [..., queries, lags, optional regions] for fields [..., points, channels].

    Offset cancellation precedes interpolation, multiplication and summation.
    Each requested field's increments are reused within each lag. No dense
    channel-by-channel Gram matrix is formed.
    """
    if position is not None and position.geometry is not geometry:
        raise ValueError("increment position plan belongs to a different geometry")
    resolved = position is not None and position.resolved
    pairs = tuple(pairs)
    if (
        fields.ndim < 2
        or fields.shape[-2] != geometry.point_count
        or not fields.is_floating_point()
        or not pairs
        or any(not 0 <= left <= right < fields.shape[-1] for left, right in pairs)
    ):
        raise ValueError("invalid increment fields, geometry or query pairs")
    unique = sorted({channel for pair in pairs for channel in pair})
    positions = {channel: index for index, channel in enumerate(unique)}
    selected_pairs = [(positions[left], positions[right]) for left, right in pairs]
    with torch.autocast(device_type=fields.device.type, enabled=False):
        if len(unique) != fields.shape[-1]:
            fields = fields.index_select(-1, torch.tensor(unique, device=fields.device))
        fields = fields.to(dtype=torch.promote_types(fields.dtype, torch.float32))
        products = []
        for lag, stencil in enumerate(geometry.stencils):
            increments = increment_differences(fields, stencil)
            columns = increments.unbind(-1)
            mass = stencil.edge_weights.to(increments)
            if resolved:
                products.append(position.project(lag, columns, selected_pairs, mass))
                continue
            products.append(
                torch.stack(
                    [
                        (columns[left] * columns[right] * mass).sum(-1)
                        for left, right in selected_pairs
                    ],
                    dim=-1,
                )
            )
        return torch.stack(products, dim=-2 if resolved else -1)


def fit_increment_scales(reference_batches, geometry, *, tolerance=1e-4):
    """Fit [lags, channels] scales from a stream of TRAIN [B, points, channels].

    The caller owns split selection. Accumulate squared increments per field
    and add the squared resolution tolerance before taking the square root.
    The result is a frozen float64 CPU tensor.
    """
    total = None
    count = 0
    with torch.no_grad():
        for reference in reference_batches:
            if (
                reference.ndim != 3
                or not len(reference)
                or (total is not None and reference.shape[-1] != total.shape[1])
            ):
                raise ValueError("invalid TRAIN reference batch for increment calibration")
            fields = reference.shape[-1]
            energies = increment_products(
                reference, geometry, ((field, field) for field in range(fields))
            )
            batch_sum = energies.sum(dim=0, dtype=torch.float64).T.cpu()
            total = batch_sum if total is None else total + batch_sum
            count += len(reference)
    if total is None or not torch.isfinite(total).all():
        raise ValueError("increment calibration needs finite TRAIN increment energies")
    tolerance = torch.as_tensor(tolerance, device=total.device, dtype=total.dtype).detach()
    if not torch.isfinite(tolerance).all() or (tolerance <= 0).any():
        raise ValueError("increment calibration tolerance must be positive and finite")
    try:
        tolerance = torch.broadcast_to(tolerance, total.shape)
    except RuntimeError as exc:
        raise ValueError("increment tolerance must broadcast to [lags, channels]") from exc
    scales = (total / count + tolerance.square()).sqrt()
    if not torch.isfinite(scales).all() or (scales <= 0).any():
        raise ValueError("increment normalization scales must be positive and finite")
    return scales


def increment_features(fields, geometry, scales, pairs, *, lag_weights=None, position=None):
    """Calibrated Euclidean embeddings [..., queries, flattened lag and region].

    Supply positive finite fitted scales [lags, channels] and optional positive
    unit-sum lag weights. Default equal lag weights preserve the full curve.
    """
    pairs = tuple(pairs)
    num_lags = len(geometry.stencils)
    dtype = torch.promote_types(fields.dtype, torch.float32)
    scales = torch.as_tensor(scales, device=fields.device, dtype=dtype).detach()
    if (
        scales.shape != (num_lags, fields.shape[-1])
        or not (torch.isfinite(scales) & (scales > 0)).all()
    ):
        raise ValueError("increment scales must be positive and finite with shape [lags, channels]")
    weights = None
    if lag_weights is not None:
        weights = torch.as_tensor(lag_weights, device=fields.device, dtype=dtype).detach()
        if weights.shape != (num_lags,) or not (
            (torch.isfinite(weights) & (weights > 0)).all()
            & torch.isclose(weights.sum(), weights.new_ones(()))
        ):
            raise ValueError("increment lag weights must be positive and sum to one")
    products = increment_products(fields, geometry, pairs, position=position)
    ids = torch.tensor(pairs, device=fields.device)
    left = scales.index_select(1, ids[:, 0]).T
    right = scales.index_select(1, ids[:, 1]).T
    if position is not None and position.resolved:
        factor = (num_lags**-0.5 if weights is None else weights.sqrt()) / (left * right)
        return (products * factor[..., None]).flatten(-2)
    if weights is None:
        return products / (left * right * num_lags**0.5)
    return products * weights.sqrt() / (left * right)


def increment_query_pairs(batch: QueryBatch, field_count: int):
    """Field pairs in the canonical order of a shared query batch."""
    return (
        *((draw.index, draw.index) for draw in batch.self_queries),
        *(index_pair(field_count, draw.index) for draw in batch.pair_queries),
    )


def score_increment_features(
    members,
    reference,
    batch: QueryBatch,
    *,
    field_count,
    mode="conditional",
    capture_score_components=False,
):
    """Score [J, B, Q, lags] against [B, Q, lags], using a common feature bank.

    The query order is given by increment_query_pairs. The fair and empirical
    conventions reuse the existing finite-ensemble Euclidean score.
    """
    groups = (
        ("self", "self", batch.self_queries, field_count),
        ("mutual", "pair", batch.pair_queries, pair_count(field_count)),
    )
    versions = {"conditional": VERSION, "paired": PAIRED_VERSION, "empirical": EMPIRICAL_VERSION}
    if (
        members.ndim != 4
        or members.shape[1:] != reference.shape
        or members.shape[-2] != len(batch.self_queries) + len(batch.pair_queries)
        or not members.shape[-1]
        or mode not in versions
        or (members.shape[0] != 1 if mode == "paired" else members.shape[0] < 2)
    ):
        raise ValueError("increment feature shapes or ensemble scoring mode disagree")
    for _, _, draws, population in groups:
        count = sum(draw.count for draw in draws)
        if (
            bool(draws) != bool(population)
            or len({draw.index for draw in draws}) != len(draws)
            or any(
                draw.population != population
                or draw.draws != count
                or not 0 <= draw.index < population
                or not 0 < draw.probability <= 1
                or draw.count < 1
                or not isfinite(draw.weight)
                for draw in draws
            )
        ):
            raise ValueError("increment query batch does not match its self and mutual populations")
    with torch.autocast(device_type=members.device.type, enabled=False):
        members = members.to(dtype=torch.promote_types(members.dtype, torch.float32))
        reference = reference.to(dtype=torch.promote_types(reference.dtype, torch.float32))
        if mode == "paired":
            attraction = torch.linalg.vector_norm(members[0] - reference, dim=-1)
            separation, score = torch.zeros_like(attraction), attraction
        else:
            score, attraction, separation = vector_energy_score(
                members, reference, empirical=mode == "empirical"
            )
    terms = {"score": score}
    if capture_score_components:
        terms.update(attraction=attraction.detach(), separation=separation.detach())
    leaves = {"self": {}, "pair": {}}
    leaf_breakdown = {"self": {}, "pair": {}}
    breakdown = {}
    start = 0
    for name, kind, draws, _ in groups:
        if not draws:
            continue
        query_slice = slice(start, start + len(draws))
        weights = score.new_tensor([draw.weight for draw in draws])
        breakdown[name] = {
            term: (value[:, query_slice] * weights).sum(-1) for term, value in terms.items()
        }
        leaves[kind] = {draw.index: score[:, start + i] for i, draw in enumerate(draws)}
        if capture_score_components:
            leaf_breakdown[kind] = {
                draw.index: {term: value[:, start + i].detach() for term, value in terms.items()}
                for i, draw in enumerate(draws)
            }
        start += len(draws)
    combined = {
        term: sum(group[term] for group in breakdown.values()) / len(breakdown) for term in terms
    }
    result = {
        "version": versions[mode],
        "score": combined["score"],
        "self": breakdown["self"]["score"],
        "mutual": breakdown["mutual"]["score"] if "mutual" in breakdown else None,
        "leaves": leaves,
    }
    if capture_score_components:
        breakdown["increment"] = combined
        result["score_breakdown"] = {
            group: {term: value.detach() for term, value in group_terms.items()}
            for group, group_terms in breakdown.items()
        }
        result["leaf_score_breakdown"] = leaf_breakdown
    return result


def sampled_increment_scale(
    members,
    reference,
    batch,
    geometry,
    scales,
    *,
    mode="conditional",
    lag_weights=None,
    position=None,
    capture_score_components=False,
):
    """One balanced signed increment score on matched condition-member maps."""
    if (
        members.ndim != 4
        or members.shape[1:] != reference.shape
        or members.device != reference.device
    ):
        raise ValueError("increment maps must align as members [J,B,P,C] and reference [B,P,C]")
    field_count = members.shape[-1]
    pairs = increment_query_pairs(batch, field_count)
    with torch.no_grad():
        target = increment_features(reference, geometry, scales, pairs, lag_weights=lag_weights, position=position)
    predicted = increment_features(members, geometry, scales, pairs, lag_weights=lag_weights, position=position)
    result = score_increment_features(
        predicted,
        target,
        batch,
        field_count=field_count,
        mode=mode,
        capture_score_components=capture_score_components,
    )
    if position is not None and position.resolved:
        result["version"] += "_regional_v1"
    return result
