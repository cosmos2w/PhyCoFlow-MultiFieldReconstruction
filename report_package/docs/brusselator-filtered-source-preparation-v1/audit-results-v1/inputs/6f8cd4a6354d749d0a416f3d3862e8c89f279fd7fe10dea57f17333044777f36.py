"""Explicit Reynolds-number dissipation diagnostics; the frozen Re=40 path is unchanged."""

import math

from physical_metrics import characterize
from scale_metrics import static_measures


def regime_measures(prediction, target, normalizer, *, reynolds):
    if not math.isfinite(reynolds) or reynolds <= 0:
        raise ValueError("Reynolds number must be finite and positive")
    result = static_measures(prediction, target, normalizer)
    if reynolds != 40:
        a = characterize(prediction, reynolds=reynolds)["energy_dissipation"]
        b = characterize(target, reynolds=reynolds)["energy_dissipation"]
        result["energy_dissipation_absolute_error"] = (a - b).abs()
        result["energy_dissipation_relative_error"] = (a - b).abs() / b.abs().clamp_min(1e-8)
    return result
