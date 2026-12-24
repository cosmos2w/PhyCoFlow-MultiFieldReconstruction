"""Prospective strategy budgets and symmetric validation selection."""

import pytest


def test_all_families_have_equal_strategy_opportunities_and_matched_data():
    from cases.canonical_matched.plan import build_search

    plan = build_search(inactive_families=[])
    runs = plan["candidates"]
    coherence = [r for r in runs if r["strategy"] == "coherence"]
    pde = [r for r in runs if r["strategy"] == "PDE"]
    data = [r for r in runs if r["strategy"] == "Data"]
    assert len(coherence) == len(pde) == 21
    assert len(data) == 7
    assert len({(r["arm"], r["lr"], r["weight"]) for r in runs}) == 49
    assert {r["lr"] for r in pde} == {r["lr"] for r in data}
    assert {r["lr"] for r in coherence} == {2e-5}
    assert {r["steps"] for r in runs} == {300}
    assert {tuple(r["validation_steps"]) for r in runs} == {tuple(range(0, 301, 50))}
    assert plan["optimizer_updates"] == 14700


@pytest.mark.parametrize("inactive,count", [(["C"], 9), (["A", "C"], 3)])
def test_inactive_families_are_reported_and_budgets_remain_matched(inactive, count):
    from cases.canonical_matched.plan import build_search

    plan = build_search(inactive_families=inactive)
    runs = plan["candidates"]
    assert len([r for r in runs if r["strategy"] == "coherence"]) == count
    assert len([r for r in runs if r["strategy"] == "PDE"]) == count
    assert len([r for r in runs if r["strategy"] == "Data"]) == count // 3
    assert all(not set(r["arm"].split("+")) & set(inactive) for r in runs)
    assert plan["inactive_families"] == inactive
    assert plan["unavailable_arms"]
    assert all(set(arm.split("+")) & set(inactive) for arm in plan["unavailable_arms"])
    assert {r["lr"] for r in runs if r["strategy"] == "PDE"} == {
        r["lr"] for r in runs if r["strategy"] == "Data"
    }


@pytest.mark.parametrize("inactive", [["unknown"], ["C", "C"], ["A", "B_SF", "C"], ["PDE"]])
def test_invalid_or_unavailable_strategy_fails_before_scheduling(inactive):
    from cases.canonical_matched.plan import build_search

    with pytest.raises(ValueError):
        build_search(inactive_families=inactive)


def summaries(plan):
    return {
        r["id"]: {"normalized_mse": 1.0, "derivative_composite_error": 1.0}
        for r in plan["candidates"]
    }


def test_selection_uses_common_anchor_and_rejects_physics_wins_with_bad_mse():
    from cases.canonical_matched.plan import build_search, select_search_means

    plan = build_search(inactive_families=[])
    means = summaries(plan)
    means["Data_lr0.00016_w0"] = {"normalized_mse": 100.0, "derivative_composite_error": 0.0}
    means["PDE_lr0.00016_w1"] = {"normalized_mse": 2.0, "derivative_composite_error": 0.01}
    means["PDE_lr2e-05_w0.1"] = {"normalized_mse": 1.02, "derivative_composite_error": 0.8}
    means["A+B_SF_lr2e-05_w1"] = {"normalized_mse": 1.04, "derivative_composite_error": 0.7}
    selected = select_search_means(plan, means)
    assert selected["strategies"]["PDE"]["id"] == "PDE_lr2e-05_w0.1"
    assert selected["strategies"]["coherence"]["id"] == "A+B_SF_lr2e-05_w1"
    assert selected["anchor_id"] == "Data_lr2e-05_w0"
    assert selected["strategies"]["Data"]["id"] != "Data_lr0.00016_w0"
    assert selected["confirmation_claim"] is False
    assert selected["best_proper_subset"]["id"] == "A+B_SF_lr2e-05_w1"
    assert len(selected["coherence_arms"]) == 7


@pytest.mark.parametrize(
    "corruption", ["missing", "extra", "nonfinite", "negative", "changed_plan"]
)
def test_selection_rejects_incomplete_or_invalid_search(corruption):
    from cases.canonical_matched.plan import build_search, select_search_means

    plan = build_search(inactive_families=["C"])
    means = summaries(plan)
    first = next(iter(means))
    if corruption == "missing":
        means.pop(first)
    elif corruption == "extra":
        means["undeclared"] = dict(means[first])
    elif corruption == "nonfinite":
        means[first]["normalized_mse"] = float("nan")
    elif corruption == "negative":
        means[first]["derivative_composite_error"] = -1
    else:
        plan["candidates"][0]["steps"] = 301
    with pytest.raises(ValueError):
        select_search_means(plan, means)


def test_failed_strategy_is_retained_and_ties_do_not_depend_on_input_order():
    from cases.canonical_matched.plan import build_search, select_search_means

    plan = build_search(inactive_families=["C"])
    means = summaries(plan)
    for r in plan["candidates"]:
        if r["strategy"] != "Data":
            means[r["id"]]["normalized_mse"] = 1.1
    result = select_search_means(plan, means)
    reversed_result = select_search_means(plan, dict(reversed(list(means.items()))))
    assert result == reversed_result
    assert (
        result["strategies"]["coherence"]["selection_status"]
        == "all_MSE_guard_failed_minimum_MSE_preserved"
    )
    assert result["strategies"]["PDE"]["mse_guard_passed"] is False
    assert result["full_combination"] is None
    assert len(result["candidates"]) == 21
    means["Data_lr2e-05_w0"]["normalized_mse"] = 0.0
    zero = select_search_means(plan, means)
    assert zero["strategies"]["coherence"]["mse_guard_passed"] is False
