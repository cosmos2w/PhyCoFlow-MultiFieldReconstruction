"""Frozen component balances derived from the raw source-training calibration."""

import math
from statistics import median


def component_weights(calibration, regime, mode):
    if regime not in {"assisted", "static"}:
        raise ValueError("unknown PDE information regime")
    if mode not in {"raw", "balanced_equal", "balanced_primary10"}:
        raise ValueError("unknown PDE balance preset")
    primary = ("momentum_u", "momentum_v") if regime == "assisted" else ("pressure_poisson",)
    names = (*primary, "divergence", "pressure_gauge")
    records = calibration["pde_component_diagnostics"]
    if not records or any(set(row) != set(names) for row in records):
        raise ValueError("component calibration does not match the PDE components")
    weights = dict.fromkeys(names, 1.0)
    if mode == "raw":
        return weights
    data_norm = calibration["median_norms"]["Data"]
    if not math.isfinite(data_norm) or data_norm <= 1e-12:
        raise ValueError("invalid retention gradient for component balancing")
    for name in (*primary, "divergence"):
        values = [row[name]["gradient_norm"] for row in records]
        if any(not math.isfinite(x) or x <= 1e-12 for x in values):
            raise ValueError(f"cannot balance an invalid or zero {name} gradient")
        weights[name] = min(1e6, max(1e-6, data_norm / median(values)))
        if name in primary and mode == "balanced_primary10":
            weights[name] *= 10
    return weights
