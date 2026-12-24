"""Prospective KS residual search with matched strategy-level candidate budgets."""

import math
from itertools import combinations

FAMILIES = ("A", "B_SF", "C")
WEIGHTS = (0.01, 0.1, 1.0)
LEARNING_RATES = (2.5e-6, 5e-6, 1e-5, 2e-5, 4e-5, 8e-5, 1.6e-4)


def build_search(*, inactive_families):
    if len(set(inactive_families)) != len(inactive_families) or not set(inactive_families) < set(
        FAMILIES
    ):
        raise ValueError(
            "Require distinct known inactive families and at least one active coherence family"
        )
    all_arms = ["+".join(group) for size in (1, 2, 3) for group in combinations(FAMILIES, size)]
    arms = [arm for arm in all_arms if not set(arm.split("+")) & set(inactive_families)]
    rates = {7: LEARNING_RATES, 3: (1e-5, 2e-5, 4e-5), 1: (2e-5,)}[len(arms)]
    candidates = []

    def add(strategy, arm, lr, weight):
        candidates.append(
            {
                "id": f"{arm}_lr{lr:g}_w{weight:g}",
                "strategy": strategy,
                "arm": arm,
                "lr": lr,
                "weight": weight,
                "steps": 300,
                "validation_steps": list(range(0, 301, 50)),
            }
        )

    for lr in rates:
        add("Data", "Data", lr, 0.0)
    for arm in arms:
        for weight in WEIGHTS:
            add("coherence", arm, 2e-5, weight)
    for lr in rates:
        for weight in WEIGHTS:
            add("PDE", "PDE", lr, weight)
    return {
        "candidates": candidates,
        "optimizer_updates": sum(r["steps"] for r in candidates),
        "inactive_families": list(inactive_families),
        "unavailable_arms": [arm for arm in all_arms if arm not in arms],
    }


def select_search_means(plan, means):
    """Select already-authenticated validation means; this API does not load artifacts."""
    if plan != build_search(inactive_families=plan["inactive_families"]):
        raise ValueError("Search plan differs from the prospective design")
    if set(means) != {r["id"] for r in plan["candidates"]}:
        raise ValueError("Require exactly all declared validation candidates")
    for values in means.values():
        if not {"normalized_mse", "derivative_composite_error"} <= set(values) or any(
            not isinstance(v, (float, int)) or not math.isfinite(v) or v < 0
            for v in values.values()
        ):
            raise ValueError("Require finite nonnegative validation metrics")
    anchor = "Data_lr2e-05_w0"
    limit = 1.05 * means[anchor]["normalized_mse"]
    rows = [
        {
            **candidate,
            "means": means[candidate["id"]],
            "mse_guard_passed": means[candidate["id"]]["normalized_mse"] <= limit,
        }
        for candidate in plan["candidates"]
    ]

    def choose(group):
        eligible = [row for row in group if row["mse_guard_passed"]]
        if eligible:
            return {
                **min(
                    eligible,
                    key=lambda r: (
                        r["means"]["derivative_composite_error"],
                        r["means"]["normalized_mse"],
                        r["id"],
                    ),
                ),
                "selection_status": "eligible_minimum_physical_error",
            }
        if group:
            return {
                **min(group, key=lambda r: (r["means"]["normalized_mse"], r["id"])),
                "selection_status": "all_MSE_guard_failed_minimum_MSE_preserved",
            }
        return None

    coherence = [r for r in rows if r["strategy"] == "coherence"]
    return {
        "anchor_id": anchor,
        "development_mse_tolerance": 0.05,
        "strategies": {
            s: choose([r for r in rows if r["strategy"] == s]) for s in ("Data", "PDE", "coherence")
        },
        "coherence_arms": {
            arm: choose([r for r in coherence if r["arm"] == arm])
            for arm in sorted({r["arm"] for r in coherence})
        },
        "best_single": choose([r for r in coherence if "+" not in r["arm"]]),
        "best_proper_subset": choose([r for r in coherence if r["arm"] != "A+B_SF+C"]),
        "full_combination": choose([r for r in coherence if r["arm"] == "A+B_SF+C"]),
        "candidates": rows,
        "confirmation_claim": False,
    }
