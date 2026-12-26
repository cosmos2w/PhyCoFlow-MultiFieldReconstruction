"""Resolve role-specific point budgets without rewriting saved configurations."""

from collections.abc import Mapping
from typing import Any


def prefit_point_count(config: Mapping[str, Any]) -> int:
    coherence = config["coherence"]
    prefit = coherence.get("prefit", {})
    if "point_count" in prefit:
        return int(prefit["point_count"])
    return int(coherence["compute_budget"]["point_count"])


def fidelity_point_count(config: Mapping[str, Any]) -> int:
    budget = config.get("optimization", {}).get("multitask", {}).get("fidelity_budget", {})
    if "selected_point_count" in budget:
        return int(budget["selected_point_count"])
    return int(config["coherence"]["compute_budget"]["point_count"])
