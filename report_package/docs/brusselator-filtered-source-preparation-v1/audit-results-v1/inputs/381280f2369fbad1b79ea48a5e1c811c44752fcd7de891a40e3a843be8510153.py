"""KS B_SF: single-field temporal spectral and spatial band-energy coherence.

This case-local prototype is not the original cross-field B family. Inputs are
paired, training-normalized complete trajectories; only space is periodic.
"""

import math
from itertools import pairwise
from numbers import Integral, Real

import torch

from phycoflow_reconstruction.coherence.families.cross_spectrum.statistics import (
    normalized_cross_band_coupling,
)


def single_field_components(
    prediction,
    reference,
    *,
    times,
    domain_length,
    lag_steps,
    band_edges,
    floor,
    support_fraction,
):
    """Compare paired normalized ``[batch,time,x]`` fields; detach the reference.

    ``band_edges`` are angular wavenumbers, with left-inclusive/right-exclusive
    bands except for the inclusive final edge. Both components exclude DC and
    use only modes in these bands. Space samples must be uniformly ordered over
    ``[0, domain_length)``; no duplicated periodic endpoint is allowed by the
    caller's layout contract. Time is a shared uniform, nonperiodic vector.

    ``floor`` bounds the lag power-product denominator via ``floor**2`` and is
    the absolute reference power/variance support threshold. Band coupling uses
    the existing squared-correlation statistic with additive ``eps=floor**2``.
    Relative thresholds use ``support_fraction`` times reference maxima, never
    prediction statistics. Every trajectory must have at least one active mode
    at every requested lag and at least one active band pair, or this raises.

    Return differentiable ``lag``, ``band``, their equal-weight ``total`` and
    JSON-safe diagnostics. Each trajectory has equal weight. Inputs must be
    float32/64; mixed-precision callers must explicitly provide a supported dtype.
    No normalization is fitted here. The caller must supply paired *training*
    references and keep them out of model conditioning; split provenance cannot
    be inferred or enforced from tensors alone. This is not a reference-bank API.
    """
    for name, fields in (("prediction", prediction), ("reference", reference)):
        if (
            not isinstance(fields, torch.Tensor)
            or fields.ndim != 3
            or fields.shape[0] < 1
            or fields.shape[1] < 3
            or fields.shape[2] < 4
            or fields.dtype not in (torch.float32, torch.float64)
            or not bool(torch.isfinite(fields).all())
        ):
            raise ValueError(
                f"{name} must be finite real float32/64 [batch,time,x], with sizes >= [1,3,4]"
            )
    if (
        prediction.shape != reference.shape
        or prediction.dtype != reference.dtype
        or prediction.device != reference.device
    ):
        raise ValueError("prediction and reference must have the same shape, dtype and device")
    for name, value in (("domain_length", domain_length), ("floor", floor)):
        if (
            isinstance(value, bool)
            or not isinstance(value, Real)
            or not math.isfinite(value)
            or value <= 0
        ):
            raise ValueError(f"{name} must be finite and positive")
    if (
        isinstance(support_fraction, bool)
        or not isinstance(support_fraction, Real)
        or not math.isfinite(support_fraction)
        or not 0 < support_fraction < 1
    ):
        raise ValueError("support_fraction must be finite and strictly between zero and one")
    limits = torch.finfo(prediction.dtype)
    if not math.sqrt(limits.tiny) <= floor <= math.sqrt(limits.max):
        raise ValueError("floor squared must be representable as a normal value in the input dtype")
    if (
        not isinstance(times, torch.Tensor)
        or times.shape != (prediction.shape[1],)
        or times.dtype not in (torch.float32, torch.float64)
        or not bool(torch.isfinite(times).all())
    ):
        raise ValueError("times must be a finite floating-point vector aligned with time")
    times = times.detach()
    differences = times.diff()
    if not bool((differences > 0).all()) or not torch.allclose(
        differences, differences[:1].expand_as(differences), rtol=1e-5, atol=0.0
    ):
        raise ValueError("times must be strictly increasing and uniformly spaced (rtol=1e-5)")
    if (
        not isinstance(lag_steps, (list, tuple))
        or not lag_steps
        or any(
            isinstance(lag, bool)
            or not isinstance(lag, Integral)
            or not 0 < lag <= prediction.shape[1] - 2
            for lag in lag_steps
        )
        or len(set(lag_steps)) != len(lag_steps)
    ):
        raise ValueError(
            "lag_steps must be unique positive integers with at least two valid time pairs"
        )
    if (
        not isinstance(band_edges, (list, tuple))
        or len(band_edges) < 3
        or any(
            isinstance(edge, bool) or not isinstance(edge, Real) or not math.isfinite(edge)
            for edge in band_edges
        )
        or band_edges[0] < 0
        or any(left >= right for left, right in pairwise(band_edges))
        or band_edges[-1] > (prediction.shape[-1] // 2) * (2 * math.pi / domain_length)
    ):
        raise ValueError(
            "band_edges must increase from a nonnegative value within resolved wavenumbers, defining at least two bands"
        )
    reference = reference.detach()
    a = torch.fft.rfft(prediction, dim=-1, norm="forward")[..., 1:]
    b = torch.fft.rfft(reference, dim=-1, norm="forward")[..., 1:]
    wavenumbers = torch.arange(1, a.shape[-1] + 1, device=a.device, dtype=prediction.dtype)
    wavenumbers = wavenumbers * (2 * math.pi / domain_length)
    weights = torch.full_like(wavenumbers, 2.0)
    if prediction.shape[-1] % 2 == 0:
        weights[-1] = 1.0
    bands = [
        (wavenumbers >= left)
        & (wavenumbers <= right if index == len(band_edges) - 2 else wavenumbers < right)
        for index, (left, right) in enumerate(pairwise(band_edges))
    ]
    if any(not bool(mask.any()) for mask in bands):
        raise ValueError("each spatial band must contain at least one nonzero Fourier mode")

    retained = torch.stack(bands).any(0)
    lag_costs, lag_counts = [], []
    for lag in lag_steps:
        coherences = []
        for z in (a, b):
            left, right = z[:, :-lag], z[:, lag:]
            power_left = left.abs().square().mean(1)
            power_right = right.abs().square().mean(1)
            denominator = (power_left * power_right).clamp_min(floor**2).sqrt()
            coherences.append((left * right.conj()).mean(1) / denominator)
        # The last powers are from the detached training reference only.
        active = (
            (
                power_left
                > (power_left[:, retained].amax(-1, keepdim=True) * support_fraction).clamp_min(
                    floor
                )
            )
            & (
                power_right
                > (power_right[:, retained].amax(-1, keepdim=True) * support_fraction).clamp_min(
                    floor
                )
            )
            & retained
        )
        counts = active.sum(-1)
        if bool((counts == 0).any()):
            indices = torch.nonzero(counts == 0).flatten().cpu().tolist()
            raise ValueError(
                f"lag component has no reference support at lag {lag}; trajectory indices {indices}"
            )
        lag_counts.append(counts)
        lag_costs.append(((coherences[0] - coherences[1]).abs().square() * active).sum(-1))
    lag_loss = (torch.stack(lag_costs, -1).sum(-1) / torch.stack(lag_counts, -1).sum(-1)).mean()

    energies = [
        torch.stack([(z.abs().square() * weights)[..., mask].sum(-1) for mask in bands], -1)
        for z in (a, b)
    ]
    upper = torch.triu_indices(len(bands), len(bands), offset=1, device=a.device)
    band_costs, band_counts = [], []
    for index, (generated, target) in enumerate(zip(*energies)):
        ca = normalized_cross_band_coupling(generated[..., None], floor**2)[..., 0, 0]
        cb = normalized_cross_band_coupling(target[..., None], floor**2)[..., 0, 0]
        variance = target.var(dim=0, correction=0)
        active = variance > (variance.max() * support_fraction).clamp_min(floor)
        pairs = active[upper[0]] & active[upper[1]]
        count = int(pairs.sum())
        if count == 0:
            raise ValueError(
                f"band component has no reference support; trajectory indices [{index}]"
            )
        band_counts.append(count)
        band_costs.append((ca - cb)[upper[0], upper[1]][pairs].square().mean())
    band_loss = torch.stack(band_costs).mean()
    if not bool(torch.isfinite(torch.stack((lag_loss, band_loss))).all()):
        raise ValueError("non-finite spectral statistic: check input scale and numerical floors")
    return {
        "lag": lag_loss,
        "band": band_loss,
        "total": (lag_loss + band_loss) / 2,
        "diagnostics": {
            "variant": "single_field_spectrum_v1",
            "component_weights": {"lag": 0.5, "band": 0.5},
            "floor": float(floor),
            "support_fraction": float(support_fraction),
            "lag_steps": [int(lag) for lag in lag_steps],
            "fft_normalization": "forward",
            "wavenumber_units": "radians_per_length",
            "dtype": str(prediction.dtype),
            "aggregation": "equal_trajectory_mean_of_active_entry_means",
            "support_source": "detached_reference_only",
            "domain_length": float(domain_length),
            "logical_shape": list(prediction.shape[1:]),
            "band_edges": [float(edge) for edge in band_edges],
            "band_mode_counts": [int(mask.sum()) for mask in bands],
            "reference_mean_band_energy": energies[1].mean(1).cpu().tolist(),
            "periodic_axes": ["space"],
            "physical_lags": [float(times[1] - times[0]) * lag for lag in lag_steps],
            "valid_time_pairs": [prediction.shape[1] - lag for lag in lag_steps],
            "lag_active_counts": torch.stack(lag_counts, -1).cpu().tolist(),
            "lag_excluded_counts": (retained.sum() - torch.stack(lag_counts, -1)).cpu().tolist(),
            "band_active_pair_counts": band_counts,
            "band_excluded_pair_counts": [upper.shape[-1] - count for count in band_counts],
        },
    }
