"""Resolve role-specific point budgets without rewriting saved configurations."""

import math
from collections.abc import Mapping
from typing import Any


def prefit_frame_count(config, train_size):
    """Cap the reproducible TRAIN panel without changing its sampling law."""
    cap = config["coherence"].get("scalable_anchored_coherence", {}).get("max_samples")
    default = max(1, (train_size + 9) // 10)
    if cap is None:
        return default
    if type(cap) is not int or cap < 1:
        raise ValueError("coherence.scalable_anchored_coherence.max_samples must be a positive integer or null")
    return min(default, cap)


def native_prefit(config):
    prefit = config.get("coherence", {}).get("prefit")
    return isinstance(prefit, Mapping) and prefit.get("point_count") == "native"


def _count(config, value):
    if value != "native":
        return int(value)
    shape = config["dataset"].get("grid_shape")
    if (not isinstance(shape, (tuple, list)) or len(shape) != 2
            or any(type(n) is not int or n < 2 for n in shape)):
        raise ValueError("native support requires the verified two-dimensional dataset.grid_shape")
    return math.prod(shape)


def prefit_point_count(config: Mapping[str, Any], *, default: int | None = None) -> int:
    coherence = config.get("coherence", {})
    prefit = coherence.get("prefit", {})
    if "point_count" in prefit:
        return _count(config, prefit["point_count"])
    if default is not None:
        return int(coherence.get("compute_budget", {}).get("point_count", default))
    return int(coherence["compute_budget"]["point_count"])


def fidelity_point_count(config: Mapping[str, Any]) -> int:
    budget = config.get("optimization", {}).get("multitask", {}).get("fidelity_budget", {})
    if "selected_point_count" in budget:
        return _count(config, budget["selected_point_count"])
    return int(config["coherence"]["compute_budget"]["point_count"])


def validate_native_capacity(config, native_points):
    """Check explicit counts before prefit or SOURCE rollout. Preserve legacy caps."""
    coherence = config["coherence"]
    budget = config["optimization"].get("multitask", {}).get("fidelity_budget", {})
    complement = budget.get("rotating_complement")
    extra = complement.get("points") if isinstance(complement, Mapping) else None
    if ((native_prefit(config) or budget.get("selected_point_count") == "native")
            and _count(config, "native") != native_points):
        raise ValueError("dataset.grid_shape does not match the native site count")
    selected = fidelity_point_count(config)
    if type(extra) is int and selected + extra > native_points:
        raise ValueError(
            "field-risk selected point count plus rotating_complement.points exceeds the native grid. "
            "Reduce the field-risk counts or omit the complement and its reference_law "
            "when field risk covers the full domain. SSS spatial_fraction is independent."
        )
    if "prefit" in coherence:
        for key, count in (
            ("coherence.prefit.point_count", prefit_point_count(config)),
            ("fidelity_budget.selected_point_count", selected),
        ):
            if count > native_points:
                raise ValueError(f"{key}={count} exceeds the {native_points} native points")
