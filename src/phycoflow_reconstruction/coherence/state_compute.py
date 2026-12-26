"""Frozen hard/diverse State directions and common Hilbert energy score."""

from __future__ import annotations

import hashlib

import torch

from .member_pairs import member_pair_denominator, member_pair_indices

VERSION = "round8_state_hard_diverse_hilbert_v1"
PAIRED_VERSION = "scalable_state_paired_hilbert_v1"


def select_directions(candidates, hardness, field_order, seed, *, preserve_input=False):
    """Four angular farthest-first anchors, then four ranked-hardness anchors.

    The first direction is lowest original ID. Sign-equivalent duplicates are
    removed in original order. Hardness must be mean projected weighted W2^2
    measured from fixed TRAIN/SOURCE, supplied by the caller.
    """
    q = torch.as_tensor(candidates).detach().cpu().to(torch.float64)
    original = q.clone()
    h = torch.as_tensor(hardness).detach().cpu().to(torch.float64)
    if (
        q.ndim != 2
        or h.shape != (q.shape[0],)
        or q.shape[1] != len(field_order)
        or not torch.isfinite(q).all()
        or not torch.isfinite(h).all()
        or (h < 0).any()
    ):
        raise ValueError("invalid directions, field order or hardness")
    if len(field_order) == 1:
        ids = []
    else:
        norms = q.norm(dim=1)
        if (norms <= 0).any():
            raise ValueError("directions must be nonzero")
        q = q / norms[:, None]
        unique = []
        for i in range(len(q)):
            if not any(abs(float(q[i] @ q[j])) >= 1 - 1e-10 for j in unique):
                unique.append(i)
        ids = unique[:1]
        while len(ids) < min(4, len(unique)):
            remaining = [i for i in unique if i not in ids]
            ids.append(min(remaining, key=lambda i: (max(abs(float(q[i] @ q[j])) for j in ids), i)))
        # Average tied ranks to avoid assigning different hardness to equal values.
        rank = {}
        for i in unique:
            less = sum(h[j] < h[i] for j in unique)
            equal = sum(h[j] == h[i] for j in unique)
            rank[i] = (float(less) + (float(equal) - 1) / 2) / max(len(unique) - 1, 1)
        while len(ids) < min(8, len(unique)):
            remaining = [i for i in unique if i not in ids]
            ids.append(
                min(
                    remaining,
                    key=lambda i: (
                        -(rank[i] - 0.25 * max(abs(float(q[i] @ q[j])) for j in ids)),
                        i,
                    ),
                )
            )
    retained = original if preserve_input else q
    selected = retained[ids].clone()
    digest = hashlib.sha256(selected.contiguous().numpy().astype("<f8").tobytes()).hexdigest()
    return {
        "version": VERSION,
        "field_order": tuple(field_order),
        "seed": int(seed),
        "candidate_directions": retained.clone(),
        "hardness": h.clone(),
        "selected_ids": tuple(ids),
        "directions": selected,
        "weights": torch.full((len(ids),), 1 / len(ids), dtype=torch.float64)
        if ids
        else torch.empty(0, dtype=torch.float64),
        "sha256": digest,
        "mixed_active": bool(ids),
    }


def common_distance(
    marginal_x,
    mixed_x,
    marginal_y,
    mixed_y,
    *,
    marginal_weight=1.0,
    mixed_weight=1.0,
    marginal_coefficient=1.0,
    mixed_coefficient=1.0,
):
    """Distance from the same fixed feature embedding for all score pairs."""
    if (
        min(marginal_weight, marginal_coefficient) <= 0
        or mixed_weight < 0
        or mixed_coefficient <= 0
    ):
        raise ValueError("invalid metric weights")
    s = ((marginal_x - marginal_y) ** 2).sum(-1) * marginal_weight * marginal_coefficient
    if mixed_x is not None or mixed_y is not None:
        if mixed_x is None or mixed_y is None:
            raise ValueError("both mixed representations are required")
        s = s + ((mixed_x - mixed_y) ** 2).sum(-1) * mixed_weight * mixed_coefficient
    positive = s > 0
    return torch.where(
        positive, torch.sqrt(torch.where(positive, s, torch.ones_like(s))), torch.zeros_like(s)
    )


def fair_score(
    marginal_members, marginal_reference, mixed_members=None, mixed_reference=None, **weights
):
    """Score cached per-endpoint quantile features; member dimension is first."""
    j = marginal_members.shape[0]
    if j < 2 or (mixed_members is None) != (mixed_reference is None):
        raise ValueError("at least two members and matching mixed features required")

    def distance(i, right, reference=False):
        mx = None if mixed_members is None else mixed_members[i]
        my = (
            None
            if mixed_members is None
            else (mixed_reference if reference else mixed_members[right])
        )
        return common_distance(
            marginal_members[i],
            mx,
            marginal_reference if reference else marginal_members[right],
            my,
            **weights,
        )

    attraction = torch.stack([distance(i, 0, True) for i in range(j)]).mean(0)
    separation = sum(
        (distance(i, k) for i, k in member_pair_indices(j)), torch.zeros_like(attraction)
    ) / member_pair_denominator(j)
    return attraction - separation, attraction, separation


def fit_source_hardness(batches, candidates, *, preserve_input=False):
    """Stream matched TRAIN/SOURCE batches, averaging exact projected W2².

    Each batch is (source [B,J,N,C], reference [B,N,C], source masses
    [B,N], reference masses [B,N]); endpoint scales/field order are already
    frozen and applied by the caller. Supports unequal endpoint measures.
    """
    from .base import weighted_w2_columns

    directions = torch.as_tensor(candidates).detach()
    if directions.ndim != 2 or (directions.norm(dim=-1) == 0).any():
        raise ValueError("invalid direction bank")
    if not preserve_input:
        directions = directions / directions.norm(dim=-1, keepdim=True)
    total = torch.zeros(len(directions), dtype=torch.float64)
    count = 0
    for source, reference, source_weights, reference_weights in batches:
        if (
            source.ndim != 4
            or reference.ndim != 3
            or source.shape[0] != reference.shape[0]
            or source.shape[-1] != directions.shape[1]
        ):
            raise ValueError("TRAIN source/reference batch shape mismatch")
        d = directions.to(source)
        for b in range(source.shape[0]):
            for j in range(source.shape[1]):
                value = weighted_w2_columns(
                    source[b, j] @ d.T, reference[b] @ d.T, source_weights[b], reference_weights[b]
                )
                total += value.detach().cpu().double()
                count += 1
    if not count:
        raise ValueError("TRAIN stream must be nonempty")
    return total / count


def _detached_cdf(sorted_mass):
    # PyTorch 2.5 lacks a strictly deterministic CUDA cumsum. These detached
    # physical masses carry no field gradients through the transfer.
    if sorted_mass.is_cuda and torch.are_deterministic_algorithms_enabled():
        return sorted_mass.cpu().cumsum(1).to(sorted_mass.device)
    return sorted_mass.cumsum(1)


def prepare_endpoint(x, masses, directions, channel_weights=None):
    """Prepare endpoint sorts and CDFs; live inputs retain their gradients.

    For an observer cache, the caller must detach and privately own the result,
    and validate identity including directions, masses and reference mutation.
    Breakpoints are not cached.
    """
    if x.ndim != 3 or not torch.isfinite(x).all():
        raise ValueError("invalid endpoint")
    bsz, _, fields = x.shape
    d = torch.as_tensor(directions, device=x.device, dtype=x.dtype).detach()
    if d.ndim != 2 or d.shape[1] != fields:
        raise ValueError("invalid directions")
    mass = torch.as_tensor(masses, device=x.device, dtype=x.dtype).detach()
    if mass.ndim == 1:
        mass = mass.expand(bsz, -1)
    if (
        mass.shape != x.shape[:2]
        or not torch.isfinite(mass).all()
        or (mass < 0).any()
        or (mass.sum(-1) <= 0).any()
    ):
        raise ValueError("invalid endpoint masses")
    mass = mass / mass.sum(-1, keepdim=True)
    p = torch.cat((x, x @ d.T), -1)
    val, idx = p.sort(dim=1)
    sorted_mass = mass.unsqueeze(-1).expand_as(p).gather(1, idx)
    cdf = _detached_cdf(sorted_mass).clamp(max=1)
    return val.transpose(1, 2).contiguous(), cdf.transpose(1, 2).contiguous()


def _common_cdf_intervals(cdfs):
    breaks = torch.cat([torch.zeros_like(cdfs[0][..., :1]), *cdfs], dim=-1).sort(dim=-1).values
    lower, upper = breaks[..., :-1], breaks[..., 1:]
    midpoints = ((upper + lower) / 2).contiguous()
    weights = (upper - lower).clamp_min(0).sqrt()
    return midpoints, weights


def exact_common_embeddings(
    endpoints, masses, directions, channel_weights=None, *, compiled_reference=None
):
    """Sort each endpoint once; embed on all endpoints' merged CDF intervals.

    Endpoints are [B,N,C]; masses may differ by endpoint. Every pair then has
    exact weighted projected W2² in one common finite Hilbert space.
    """
    if not endpoints or len(endpoints) != len(masses):
        raise ValueError("each endpoint needs its own masses")
    bsz, _, fields = endpoints[0].shape
    d = torch.as_tensor(directions, device=endpoints[0].device, dtype=endpoints[0].dtype)
    if d.ndim != 2 or d.shape[1] != fields:
        raise ValueError("invalid directions")
    channel_weights = (
        torch.ones(fields, device=endpoints[0].device, dtype=endpoints[0].dtype)
        if channel_weights is None
        else torch.as_tensor(
            channel_weights, device=endpoints[0].device, dtype=endpoints[0].dtype
        ).detach()
    )
    if (
        channel_weights.shape != (fields,)
        or not torch.isfinite(channel_weights).all()
        or (channel_weights < 0).any()
        or channel_weights.sum() <= 0
    ):
        raise ValueError("invalid marginal channel weights")
    channel_weights = channel_weights / channel_weights.sum()
    projected, cdfs = [], []
    for i, (x, raw_mass) in enumerate(zip(endpoints, masses)):
        if x.ndim != 3 or x.shape[0] != bsz or x.shape[2] != fields:
            raise ValueError("invalid endpoint")
        if compiled_reference is not None and i == len(endpoints) - 1:
            value, cdf = compiled_reference
            if (
                value.shape != (bsz, fields + len(d), x.shape[1])
                or cdf.shape != value.shape
                or value.device != x.device
                or value.dtype != x.dtype
                or cdf.device != x.device
                or cdf.dtype != x.dtype
            ):
                raise ValueError("incompatible compiled reference")
        else:
            value, cdf = prepare_endpoint(x, raw_mass, d, channel_weights)
        projected.append(value)
        cdfs.append(cdf)
    mid, interval_weights = _common_cdf_intervals(cdfs)
    marginal_weights = channel_weights.sqrt()[None, :, None]
    result = []
    for value, cdf in zip(projected, cdfs):
        index = torch.searchsorted(cdf, mid).clamp_max(value.shape[-1] - 1)
        features = value.gather(-1, index) * interval_weights
        marginal = (features[:, :fields] * marginal_weights).reshape(bsz, -1)
        mixed = None if not len(d) else (features[:, fields:] / len(d) ** 0.5).reshape(bsz, -1)
        result.append((marginal, mixed))
    return result


def score_family(
    members,
    reference,
    member_weights,
    reference_weights,
    bank,
    quantile_count=None,
    *,
    condition_chunk_size=None,
    marginal_weight=1.0,
    mixed_weight=1.0,
    marginal_coefficient=1.0,
    mixed_coefficient=1.0,
    channel_weights=None,
    mode="conditional",
    compiled_reference=None,
    empirical=False,
    capture_score_components=False,
):
    """FamilyResult and exact autograd semantic channel probe tensors.

    Members [J,B,N,C] are embedded exactly once each; reference is [B,N,C].
    Semantic probes sum channel chain-rule terms over identical reference and
    member pairs, keeping attraction and separation together.
    """
    from ..contracts import FamilyResult, TermResult

    if mode not in {"conditional", "paired"} or bank["version"] != VERSION or members.ndim != 4:
        raise ValueError("invalid State mode, bank or members")
    if (mode == "paired" and members.shape[0] != 1) or (
        mode == "conditional" and members.shape[0] < 2
    ):
        raise ValueError(
            "paired State requires one member; conditional State requires independent draws"
        )
    if (
        marginal_weight <= 0
        or marginal_coefficient <= 0
        or mixed_coefficient <= 0
        or mixed_weight < 0
        or (bank["mixed_active"] and mixed_weight <= 0)
    ):
        raise ValueError("active metric weights and coefficients must be positive")
    if quantile_count is not None:
        raise ValueError("exact State representation does not accept quantile_count")
    if condition_chunk_size is not None and (
        type(condition_chunk_size) is not int or condition_chunk_size < 1
    ):
        raise ValueError("condition_chunk_size must be a positive integer")
    j = len(members)

    def score_conditions(members, reference, member_weights, reference_weights, compiled):
        embeddings = exact_common_embeddings(
            [*members, reference],
            [member_weights] * len(members) + [reference_weights],
            bank["directions"],
            channel_weights,
            compiled_reference=compiled,
        )
        ref = embeddings.pop()
        metrics = (marginal_weight * marginal_coefficient, mixed_weight * mixed_coefficient)

        def pair(left, right):
            sm = (left[0] - right[0]).square().sum(-1)
            sx = torch.zeros_like(sm) if left[1] is None else (left[1] - right[1]).square().sum(-1)
            sq = metrics[0] * sm + metrics[1] * sx
            positive = sq > 0
            dist = torch.where(
                positive,
                torch.sqrt(torch.where(positive, sq, torch.ones_like(sq))),
                torch.zeros_like(sq),
            )
            return (
                dist,
                state_channel_contribution(sm, sq, metrics[0]),
                state_channel_contribution(sx, sq, metrics[1]),
            )

        attract = [pair(e, ref) for e in embeddings]
        separate = [pair(embeddings[i], embeddings[k]) for i, k in member_pair_indices(j)]
        vals = [sum((p[n] for p in attract), torch.zeros_like(attract[0][n])) / j for n in range(3)]
        attraction = vals[0].detach() if capture_score_components else None
        if mode == "conditional":
            if capture_score_components:
                scored = []
                for n, value in enumerate(vals):
                    repulsion = sum((p[n] for p in separate), torch.zeros_like(value)) / member_pair_denominator(j, empirical=empirical)
                    scored.append(value - repulsion)
                    if n == 0:
                        separation = repulsion.detach()
                vals = scored
            else:
                vals = [
                    v - sum((p[n] for p in separate), torch.zeros_like(v)) / member_pair_denominator(j, empirical=empirical)
                    for n, v in enumerate(vals)
                ]
        elif capture_score_components:
            separation = torch.zeros_like(attraction)
        return (*vals, attraction, separation) if capture_score_components else tuple(vals)

    batch = members.size(1)
    if condition_chunk_size is None or condition_chunk_size >= batch:
        terms = score_conditions(members, reference, member_weights, reference_weights, compiled_reference)
    else:
        from torch.utils.checkpoint import checkpoint

        # All CDF intervals for one condition stay in a single graph. Recompute
        # the chunk during a VJP so exact embeddings need not coexist in memory.
        parts = []
        for start in range(0, batch, condition_chunk_size):
            sl = slice(start, start + condition_chunk_size)
            args = (
                members[:, sl], reference[sl],
                member_weights if member_weights.ndim == 1 else member_weights[sl],
                reference_weights if reference_weights.ndim == 1 else reference_weights[sl],
                None if compiled_reference is None else tuple(x[sl] for x in compiled_reference),
            )
            if torch.is_grad_enabled():
                parts.append(checkpoint(score_conditions, *args, use_reentrant=False, preserve_rng_state=False))
            else:
                parts.append(score_conditions(*args))
        terms = tuple(torch.cat(group) for group in zip(*parts, strict=True))
    vals = terms[:3]
    if capture_score_components:
        attraction, separation = terms[3:]
    score = vals[0]
    result = FamilyResult(
        {
            (
                "global_distribution.scalable_paired"
                if mode == "paired"
                else "global_distribution.scalable_fair"
            ): TermResult(score, score.mean())
        },
        score,
        score.mean(),
        {
            "score_definition": "round4_empirical_v_state_v1" if empirical else (PAIRED_VERSION if mode == "paired" else VERSION),
            "directions_sha256": bank["sha256"],
            "quantile_representation": "exact_merged_weighted_cdf_v1",
            "conditional_draws": j,
        },
    )
    if capture_score_components:
        result.diagnostics["score_breakdown"] = {
            "state.total": {
                "attraction": attraction.mean(),
                "separation": separation.mean(),
                "score": score.detach().mean(),
            }
        }
    return result, {
        "state.marginal": vals[1].mean(),
        "state.mixed": vals[2].mean() if bank["mixed_active"] else None,
    }


def state_channel_contribution(channel_squared, common_squared, weight):
    """Exact channel chain-rule contribution with zero-distance convention."""
    positive = common_squared > 0
    denom = torch.sqrt(torch.where(positive, common_squared, torch.ones_like(common_squared)))
    factor = torch.where(positive, weight / (2 * denom), torch.zeros_like(denom)).detach()
    return factor * channel_squared


def group_projection_scores(members, reference, member_weights, reference_weights, directions, *, empirical=False, capture_score_components=False):
    """Complete per-projection W2 energy leaves [B,P], outside the C8 norm.

    Members are [J,B,N,C], reference is [B,N,C]; masses are [N] or [B,N].
    J=1 gives paired distance; J>=2 uses every member and both gradients.
    """
    if members.ndim != 4 or reference.ndim != 3 or members.shape[1:] != reference.shape:
        raise ValueError("invalid group projection endpoints")
    d = torch.as_tensor(directions, device=members.device, dtype=members.dtype).detach()
    if d.ndim != 2 or d.shape[1] != members.shape[-1] or not torch.isfinite(d).all():
        raise ValueError("invalid projection directions")
    if len(d) == 0:
        empty = members.new_empty((members.shape[1], 0))
        if capture_score_components:
            return empty, {key: empty.detach() for key in ("attraction", "separation", "score")}
        return empty
    if (d.norm(dim=1) == 0).any():
        raise ValueError("projection direction must be nonzero")
    # Preserve the original per-direction matrix multiplication (including its
    # tie behaviour), but sort all independent projected columns together.
    values, cdfs = [], []
    for x, raw_mass in zip([*members, reference], [member_weights] * len(members) + [reference_weights]):
        mass = torch.as_tensor(raw_mass, device=x.device, dtype=x.dtype).detach()
        if mass.ndim == 1:
            mass = mass.expand(x.shape[0], -1)
        if mass.shape != x.shape[:2] or not torch.isfinite(mass).all() or (mass < 0).any() or (mass.sum(-1) <= 0).any() or not torch.isfinite(x).all():
            raise ValueError("invalid endpoint or masses")
        mass = mass / mass.sum(-1, keepdim=True)
        projected = torch.cat([x @ direction[None, :].T for direction in d], dim=-1)
        value, index = projected.sort(dim=1)
        sorted_mass = mass.unsqueeze(-1).expand_as(projected).gather(1, index)
        cdf = _detached_cdf(sorted_mass)
        values.append(value.transpose(1, 2).contiguous())
        cdfs.append(cdf.clamp(max=1).transpose(1, 2).contiguous())
    mid, interval_weights = _common_cdf_intervals(cdfs)
    vectors = [value.gather(-1, torch.searchsorted(cdf, mid).clamp_max(value.shape[-1] - 1)) * interval_weights
               for value, cdf in zip(values, cdfs)]
    def distance(a, b):
        return torch.linalg.vector_norm(a - b, dim=-1)
    attraction = torch.stack([distance(v, vectors[-1]) for v in vectors[:-1]]).mean(0)
    score = attraction
    if len(members) > 1:
        separation = sum(
            (distance(vectors[i], vectors[k]) for i, k in member_pair_indices(len(members))),
            torch.zeros_like(attraction),
        ) / member_pair_denominator(len(members), empirical=empirical)
        score = attraction - separation
    elif capture_score_components:
        separation = torch.zeros_like(attraction)
    if capture_score_components:
        return score, {"attraction": attraction.detach(), "separation": separation.detach(),
                       "score": score.detach()}
    return score
