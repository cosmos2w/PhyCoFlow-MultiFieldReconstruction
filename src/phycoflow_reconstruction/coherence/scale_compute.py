"""All-pairs signed and rho estimators with complete nonadditive anchors."""

from __future__ import annotations

import math

import torch

from .member_pairs import member_pair_denominator, member_pair_indices
from .families.multiscale_spectrum.losses import (
    almost_fair_crps,
    joint_spectral_energy_score,
    paired_joint_spectral_mean_distance,
    vector_energy_score,
)
from .query_sampling import index_pair

VERSION = "round8_all_pairs_scale_v1"
PAIRED_VERSION = "paired_sampled_scale_v1"


def sampled_scale(
    draws,
    target,
    batch,
    *,
    filters,
    scales,
    mass,
    power_floor,
    band_weights,
    self_descriptors,
    target_self_descriptor,
    mean_kwargs,
    mode="conditional",
    _skip_anchors=False,
    _anchors_only=False,
    capture_score_components=False,
):
    """Return separate signed, rho, joint and log-power-self [B] blocks.

    draws [J,B,K,C], target [B,K,C]. The two self descriptors must be the
    *complete* normalized log-power vector [J,B,S*C] and [B,S*C].
    ``mean_kwargs`` supplies all frozen arguments to the joint mean anchor.
    The returned blocks are unweighted; caller applies fixed physical weights.
    """
    if draws.ndim != 4 or draws.shape[1:] != target.shape or draws.shape[0] < 1:
        raise ValueError("draws [J,B,K,C] and target [B,K,C] with J>=1 required")
    c = draws.shape[-1]
    if (
        filters.shape[1] != draws.shape[2]
        or scales.shape != (filters.shape[0], c)
        or power_floor.shape != scales.shape
    ):
        raise ValueError("spectral shapes do not match")
    if (
        not torch.isfinite(scales).all()
        or not (scales > 0).all()
        or not torch.isfinite(power_floor).all()
        or not (power_floor > 0).all()
    ):
        raise ValueError("positive finite frozen scales and power floors required")
    if (
        len(batch.self_queries) == 0
        or (c > 1 and not batch.pair_queries)
        or (c == 1 and batch.pair_queries)
    ):
        raise ValueError("query batch does not match population")
    if (
        self_descriptors.shape[:2] != draws.shape[:2]
        or self_descriptors.shape[2:] != target_self_descriptor.shape[1:]
        or self_descriptors.shape[1:] != target_self_descriptor.shape
    ):
        raise ValueError("self anchor descriptor shapes mismatch")
    if target_self_descriptor.ndim != 2 or target_self_descriptor.shape[-1] != filters.shape[0] * c:
        raise ValueError("complete band/field log-power descriptor required")
    bw = band_weights.to(draws)
    if (
        bw.shape != (filters.shape[0],)
        or not torch.isfinite(bw).all()
        or (bw < 0).any()
        or not torch.isclose(bw.sum(), bw.new_tensor(1.0))
    ):
        raise ValueError("band weights must be nonnegative and sum to one")
    f = filters.to(draws)
    s = scales.to(draws)
    norm = mass.to(draws).sum().sqrt()
    if (
        mode not in ("paired", "conditional", "empirical")
        or (mode == "paired" and len(draws) != 1)
        or (mode in ("conditional", "empirical") and len(draws) < 2)
    ):
        raise ValueError(
            "paired mode needs one prediction; conditional mode needs at least two draws"
        )
    paired = mode == "paired"

    def vector_score(x, y):
        if paired:
            score = torch.linalg.vector_norm(x[0] - y, dim=-1)
            return (score, score.detach(), torch.zeros_like(score)) if capture_score_components else score
        values = vector_energy_score(x, y, empirical=mode == "empirical")
        return values if capture_score_components else values[0]

    def leaf(a, b=None):
        x = draws[..., a].unsqueeze(-2) / s[:, a, None]  # [J,B,S,K]
        y = target[..., a].unsqueeze(-2) / s[:, a, None]
        if b is None:
            values = vector_score(x * f / norm, y * f / norm)
            if capture_score_components:
                return ((values[0] * bw).sum(-1),
                        *((value.detach() * bw).sum(-1) for value in values[1:]))
            return (values * bw).sum(-1)
        xb = draws[..., b].unsqueeze(-2) / s[:, b, None]
        yb = target[..., b].unsqueeze(-2) / s[:, b, None]
        plus = vector_score(
            (x + xb) * f / (math.sqrt(2) * norm), (y + yb) * f / (math.sqrt(2) * norm)
        )
        minus = vector_score(
            (x - xb) * f / (math.sqrt(2) * norm), (y - yb) * f / (math.sqrt(2) * norm)
        )
        if capture_score_components:
            return (((plus[0] + minus[0]) * 0.5 * bw).sum(-1),
                    *(((plus[i].detach() + minus[i].detach()) * 0.5 * bw).sum(-1)
                      for i in (1, 2)))
        return ((plus + minus) * 0.5 * bw).sum(-1)

    self_values = {} if _anchors_only else {d.index: leaf(d.index) for d in batch.self_queries}
    pair_values = {} if _anchors_only else {d.index: leaf(*index_pair(c, d.index)) for d in batch.pair_queries}
    self_leaves = ({index: values[0] for index, values in self_values.items()}
                   if capture_score_components else self_values)
    pair_leaves = ({index: values[0] for index, values in pair_values.items()}
                   if capture_score_components else pair_values)
    signed_self = sum(d.weight * self_leaves[d.index] for d in batch.self_queries) if not _anchors_only else None
    signed_pair = sum(
        (d.weight * pair_leaves[d.index] for d in batch.pair_queries),
        start=target.new_zeros(target.shape[0]),
    ) if not _anchors_only else None
    signed = signed_self / c + (1 - 1 / c) * signed_pair if not _anchors_only else None
    score_breakdown = {}
    if capture_score_components and not _anchors_only:
        parts = []
        for index in (1, 2):
            self_part = sum(d.weight * self_values[d.index][index] for d in batch.self_queries)
            pair_part = sum(
                (d.weight * pair_values[d.index][index] for d in batch.pair_queries),
                start=target.new_zeros(target.shape[0]),
            )
            parts.append(self_part / c + (1 - 1 / c) * pair_part)
        score_breakdown["signed"] = {"attraction": parts[0], "separation": parts[1],
                                      "score": signed.detach()}

    def rho(x, a, b):
        xa, xb = x[..., a], x[..., b]
        # [J,B,S] or [B,S]; no dense field-pair Gram.
        pa = torch.einsum("...k,sk->...s", xa.square(), f.square())
        pb = torch.einsum("...k,sk->...s", xb.square(), f.square())
        cross = torch.einsum("...k,sk->...s", xa * xb, f.square())
        return cross / ((pa + power_floor[:, a].to(x)) * (pb + power_floor[:, b].to(x))).sqrt()

    rho_leaves, rho_parts = {}, {}
    for draw in (() if _anchors_only else batch.pair_queries):
        member_rho = rho(draws, *index_pair(c, draw.index))
        target_rho = rho(target, *index_pair(c, draw.index))
        if paired:
            value = (member_rho[0] - target_rho).abs()
            if capture_score_components:
                rho_parts[draw.index] = (value.detach().mean(-1),
                                         torch.zeros_like(value).mean(-1))
        elif capture_score_components:
            # Reuse the exact vector-energy call made by almost_fair_crps, but
            # retain its already computed positive separation for recording.
            value, attraction, separation = vector_energy_score(
                member_rho[..., None], target_rho[..., None], empirical=mode == "empirical"
            )
            rho_parts[draw.index] = (attraction.detach().mean(-1), separation.detach().mean(-1))
        else:
            value = almost_fair_crps(member_rho, target_rho, empirical=mode == "empirical")
        rho_leaves[draw.index] = value.mean(-1)
    rho_score = None if c == 1 or _anchors_only else sum(d.weight * rho_leaves[d.index] for d in batch.pair_queries)
    if capture_score_components and rho_score is not None:
        score_breakdown["rho"] = {
            "attraction": sum(d.weight * rho_parts[d.index][0] for d in batch.pair_queries),
            "separation": sum(d.weight * rho_parts[d.index][1] for d in batch.pair_queries),
            "score": rho_score.detach(),
        }
    if _skip_anchors:
        joint = self_anchor = None
    elif paired:
        kwargs = dict(mean_kwargs)
        kwargs["prediction_piece_means"] = kwargs.pop("draw_piece_means")[0]
        joint = paired_joint_spectral_mean_distance(
            draws[0], target, filters=f, scales=s, mass=mass, **kwargs
        )
        self_anchor = torch.linalg.vector_norm(self_descriptors[0] - target_self_descriptor, dim=-1)
        if capture_score_components:
            for key, value in (("joint", joint), ("log_power_self", self_anchor)):
                score_breakdown[key] = {"attraction": value.detach(),
                                        "separation": torch.zeros_like(value),
                                        "score": value.detach()}
    else:
        joint_values = joint_spectral_energy_score(
            draws, target, filters=f, scales=s, mass=mass, empirical=mode == "empirical", **mean_kwargs
        )
        self_values = vector_energy_score(self_descriptors, target_self_descriptor, empirical=mode == "empirical")
        joint, self_anchor = joint_values[0], self_values[0]
        if capture_score_components:
            for key, values in (("joint", joint_values), ("log_power_self", self_values)):
                score_breakdown[key] = dict(zip(
                    ("score", "attraction", "separation"),
                    (value.detach() for value in values),
                ))
    result = {
        "version": "round4_empirical_v_scale_v1" if mode == "empirical" else (PAIRED_VERSION if paired else VERSION),
        "signed": signed,
        "rho": rho_score,
        "joint": joint,
        "log_power_self": self_anchor,
        "leaves": {"self": self_leaves, "pair_signed": pair_leaves, "pair_rho": rho_leaves},
    }
    if capture_score_components:
        result["score_breakdown"] = score_breakdown
    return result


def third_order_scores(members, reference, queries, region_masses, scales, *, empirical=False, capture_score_components=False):
    """Regional centered triple fair leaves on already filtered physical fields.

    Inputs members [J,B,S,N,C], reference [B,S,N,C], queries iterable of
    (region, ((band,field),(band,field),(band,field))), masses [R,N] and
    strictly positive scales [R,S,C]. Distinct fields are required. Returns
    [B,Q], including every member; J=1 is paired scoring.
    """
    if members.ndim != 5 or members.shape[1:] != reference.shape or len(members) < 1:
        raise ValueError("invalid filtered endpoints")
    mass = torch.as_tensor(region_masses, device=members.device, dtype=members.dtype).detach()
    scale = torch.as_tensor(scales, device=members.device, dtype=members.dtype).detach()
    if (
        mass.ndim != 2
        or mass.shape[1] != reference.shape[-2]
        or scale.shape != (mass.shape[0], reference.shape[1], reference.shape[-1])
        or not torch.isfinite(mass).all()
        or (mass < 0).any()
        or (mass.sum(-1) <= 0).any()
        or not torch.isfinite(scale).all()
        or (scale <= 0).any()
    ):
        raise ValueError("invalid region masses or scales")
    mass = mass / mass.sum(-1, keepdim=True)
    leaves = []
    parts = {key: [] for key in ("attraction", "separation", "score")}
    for region, terms in queries:
        if (
            not 0 <= region < len(mass)
            or len(terms) != 3
            or len({field for _, field in terms}) != 3
            or any(
                not (0 <= band < reference.shape[1] and 0 <= field < reference.shape[-1])
                for band, field in terms
            )
        ):
            raise ValueError("invalid regional triple query")
        w = mass[region]

        def descriptor(x, terms=terms, w=w, region=region):
            factors = []
            for band, field in terms:
                value = x[..., band, :, field]
                center = (value * w).sum(-1, keepdim=True)
                factors.append((value - center) / scale[region, band, field])
            return torch.asinh((factors[0] * factors[1] * factors[2] * w).sum(-1))

        x, y = descriptor(members), descriptor(reference)
        leaf = (x - y).abs().mean(0)
        if capture_score_components:
            attraction = leaf.detach()
        if len(members) > 1:
            separation = sum(
                (
                    (x[i] - x[k]).abs()
                    for i, k in member_pair_indices(len(members))
                ),
                torch.zeros_like(leaf),
            ) / member_pair_denominator(len(members), empirical=empirical)
            leaf = leaf - separation
        elif capture_score_components:
            separation = torch.zeros_like(leaf)
        leaves.append(leaf)
        if capture_score_components:
            parts["attraction"].append(attraction)
            parts["separation"].append(separation.detach())
            parts["score"].append(leaf.detach())
    scores = torch.stack(leaves, -1) if leaves else members.new_empty((members.shape[1], 0))
    if capture_score_components:
        return scores, {key: torch.stack(values, -1) if values else scores.detach()
                        for key, values in parts.items()}
    return scores
