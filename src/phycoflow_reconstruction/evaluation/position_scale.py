"""Position-aware Scale assessment on cached states, without changing legacy panels."""

import math

import numpy as np
import torch

from ..coherence.families.multiscale_spectrum.statistics import (
    piecewise_fluctuations,
    spectral_coefficients,
)
from ..coherence.increment_scale import increment_differences, sampled_increment_scale
from ..coherence.residual_score import squared_residual_terms


@torch.no_grad()
def measure_position_scores(spec, position, scales, reference, models, *, chunk_size=4):
    """Use the same PanelSpec and Prediction inputs as measure_increment_panel.

    Returns model -> group -> term -> [condition]. Signed terms have an extra
    field axis and use all fields, independent of the sampled product queries.
    """
    geometry = position.geometry
    expected = (len(spec.sample_ids), geometry.point_count, len(spec.fields))
    if (
        type(chunk_size) is not int
        or chunk_size < 1
        or reference.shape != expected
        or not models
        or tuple(lag.origins for lag in spec.lags)
        != tuple(len(s.origin_indices) for s in geometry.stencils)
    ):
        raise ValueError("invalid position panel, reference shape or lag support")
    weights = torch.tensor([lag.weight for lag in spec.lags], dtype=torch.float64)
    scales = torch.as_tensor(scales, device="cpu", dtype=torch.float64)
    out = {}
    for name, model in models.items():
        if (
            not name.strip()
            or name == "reference"
            or model.sample_ids != spec.sample_ids
            or not model.member_manifest.strip()
            or model.mode not in ("paired", "conditional")
            or model.values.ndim != 4
            or model.values.shape[:1] + model.values.shape[2:] != expected
        ):
            raise ValueError("model identity, manifest, sample IDs or shape mismatch")
        chunks = []
        for start in range(0, len(spec.sample_ids), chunk_size):
            sl = slice(start, start + chunk_size)
            target = torch.as_tensor(reference[sl], dtype=torch.float64, device="cpu")
            members = torch.as_tensor(
                model.values[sl], dtype=torch.float64, device="cpu"
            ).transpose(0, 1)
            result = sampled_increment_scale(
                members,
                target,
                spec.queries,
                geometry,
                scales,
                position=position,
                mode=model.mode,
                lag_weights=weights,
                capture_score_components=True,
            )
            terms = result["score_breakdown"]
            signed = {}
            for k, edge in enumerate(geometry.stencils):
                residual = increment_differences(members, edge) - increment_differences(
                    target, edge
                )
                row = squared_residual_terms(
                    residual / scales[k], edge.edge_weights, mode=model.mode
                )
                for key, value in row.items():
                    signed[key] = signed.get(key, 0) + weights[k] * value
            terms["signed"] = signed
            chunks.append(terms)
        out[name] = {}
        for group, row in chunks[0].items():
            terms = {k: torch.cat([part[group][k] for part in chunks]).numpy() for k in row}
            if not all(np.isfinite(x).all() for x in terms.values()):
                raise ValueError("nonfinite position assessment")
            out[name][group] = terms
    return out


@torch.no_grad()
def fitted_band_terms(
    family, members, target, coordinates, *, mode, bands=None, train_power_rms=1.0
):
    """Filtered field residual on the frozen family's ordered analysis support.

    Uses all configured fields and selected filter rows. A unit denominator
    gives raw squared units. Pass the fixed TRAIN power RMS for normalized values.
    """
    if (
        members.ndim != 4
        or members.shape[1:] != target.shape
        or not math.isfinite(train_power_rms)
        or train_power_rms <= 0
    ):
        raise ValueError("expected matched fields and positive TRAIN power RMS")
    family._require_ready(target, coordinates)
    filters = family.filters
    if bands is not None:
        bands = tuple(bands)
        if (
            not bands
            or len(set(bands)) != len(bands)
            or any(type(i) is not int or not 0 <= i < len(filters) for i in bands)
        ):
            raise ValueError("expected distinct fitted band indices")
        filters = filters[list(bands)]
    states = family._select(torch.cat((target[None], members)).flatten(0, 1))
    fluctuations = piecewise_fluctuations(states, family.piece_measures, family.piece_index)
    coeff = spectral_coefficients(fluctuations * family.mass[None, :, None], family.basis)
    coeff = coeff.double().unflatten(0, (len(members) + 1, len(target)))
    weights = filters.double().square().sum(0) / train_power_rms
    return squared_residual_terms(coeff[1:] - coeff[0], weights, mode=mode)
