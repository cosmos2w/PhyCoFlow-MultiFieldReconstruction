"""Ordered gates use paired numerical evidence and never turn a later pass into a fallback."""

from itertools import product
from pathlib import Path

import pytest
from test_kolmogorov_physics import load_case_module

METRICS = (
    "normalized_mse",
    "vorticity_relative_l2",
    "enstrophy_relative_error",
    "energy_dissipation_absolute_error",
)
ARMS = {
    "candidate": "B",
    "best_single": "B",
    "best_pair": "AB",
    "abc": "ABC",
    "data": "Data",
    "base": "Base",
    "pde_assisted": "PDE_a",
    "pde_static": "PDE_s",
}


def gate_fixture():
    cells = set(product(range(142, 147), range(2), (1, 30, 59), range(2)))
    values = {
        "Base": (1.2, 1.2, 1.2, 1.2),
        "Data": (1.0, 1.0, 1.0, 1.0),
        "B": (1.01, 0.9, 1.02, 1.02),
        "AB": (1.0, 0.85, 1.0, 1.0),
        "ABC": (1.015, 0.8, 0.98, 0.98),
        "PDE_a": (1.01, 0.88, 1.15, 1.15),
        "PDE_s": (1.01, 0.89, 1.15, 1.15),
    }
    rows = [
        {
            "arm": arm,
            "seed": seed,
            "trajectory": trajectory,
            "frame": frame,
            "draw": draw,
            "selected_step": 150,
            **dict(zip(METRICS, scores)),
        }
        for arm, scores in values.items()
        for seed, trajectory, frame, draw in sorted(cells)
    ]
    return rows, cells


@pytest.fixture
def assess(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "cases/kolmogorov"))
    return load_case_module("confirmation_decisions").assess_confirmation


def test_all_ordered_gates_pass_when_every_required_paired_bound_passes(assess):
    rows, cells = gate_fixture()
    result = assess(rows, arms=ARMS, expected_cells=cells, integral_margin=0.1, draws=100)
    assert list(result["claims"]) == ["usefulness", "pde_comparability", "abc_increment"]
    assert all(x["passes_ordered_gate"] for x in result["claims"].values())


def test_tighter_margin_sensitivity_does_not_replace_the_primary_decision(assess):
    rows, cells = gate_fixture()
    result = assess(rows, arms=ARMS, expected_cells=cells, integral_margin=0.1, draws=100)
    sensitivity = {
        (x["mse_margin"], x["pde_vorticity_margin"]): x["passes_ordered_gates"]
        for x in result["margin_sensitivity"]
    }
    assert set(sensitivity) == set(product((0.0, 0.02, 0.05), (0.0, 0.05, 0.1)))
    assert not any(sensitivity[(0.0, 0.1)].values())
    assert sensitivity[(0.02, 0.0)]["usefulness"]
    assert not sensitivity[(0.02, 0.0)]["pde_comparability"]
    assert not sensitivity[(0.02, 0.0)]["abc_increment"]
    assert all(sensitivity[(0.05, 0.1)].values())
    assert all(x["passes_ordered_gate"] for x in result["claims"].values())
    assert [len(x["checks"]) for x in result["claims"].values()] == [4, 4, 8]
    check = result["claims"]["usefulness"]["checks"][1]
    assert check["effect"]["relative_change"] == pytest.approx(-0.1)
    assert check["margin"] == 0 and check["passed"]
    assert result["integral_margin"] == 0.1
    assert result["checkpoint_authentication_performed"] is False


@pytest.mark.parametrize("margin", [None, True, -0.01, float("nan"), float("inf")])
def test_integral_guardrail_must_be_explicit_finite_and_nonnegative(assess, margin):
    rows, cells = gate_fixture()
    with pytest.raises(ValueError, match="integral"):
        assess(rows, arms=ARMS, expected_cells=cells, integral_margin=margin, draws=100)


def test_no_op_source_prevents_usefulness_and_blocks_later_claims_without_hiding_effects(assess):
    rows, cells = gate_fixture()
    for row in rows:
        if row["arm"] == "B" and row["seed"] == 146:
            row["selected_step"] = 0
    result = assess(rows, arms=ARMS, expected_cells=cells, integral_margin=0.1, draws=100)
    assert result["zero_step_sources"]["B"] == [146]
    assert not result["claims"]["usefulness"]["passes_ordered_gate"]
    for name in ("pde_comparability", "abc_increment"):
        assert result["claims"][name]["requirements_passed"]
        assert not result["claims"][name]["passes_ordered_gate"]
        assert result["claims"][name]["checks"]


@pytest.mark.parametrize(
    "change", [{"pde_static": "PDE_a"}, {"data": "Base"}, {"candidate": "Data"}]
)
def test_comparator_roles_cannot_alias_or_replace_the_selected_coherence(assess, change):
    rows, cells = gate_fixture()
    with pytest.raises(ValueError, match="roles"):
        assess(rows, arms={**ARMS, **change}, expected_cells=cells, integral_margin=0.1, draws=100)


def test_margin_equality_is_not_a_pass_and_later_numeric_passes_remain_visible(assess):
    rows, cells = gate_fixture()
    for row in rows:
        if row["arm"] == "B":
            row["enstrophy_relative_error"] = 1.125
    result = assess(rows, arms=ARMS, expected_cells=cells, integral_margin=0.125, draws=100)
    claim = result["claims"]["usefulness"]
    check = claim["checks"][2]
    assert check["effect"]["high"] == check["margin"] == 0.125
    assert not claim["passes_ordered_gate"]
    assert result["claims"]["pde_comparability"]["requirements_passed"]
    assert not result["claims"]["pde_comparability"]["passes_ordered_gate"]
    assert result["claims"]["abc_increment"]["requirements_passed"]
    assert not result["claims"]["abc_increment"]["passes_ordered_gate"]


def test_pde_and_candidate_control_effects_are_reported_without_extra_gates(assess):
    rows, cells = gate_fixture()
    result = assess(rows, arms=ARMS, expected_cells=cells, integral_margin=0.1, draws=100)
    controls = result["control_contrasts"]
    assert set(controls) == {
        "candidate_vs_base",
        "pde_assisted_vs_data",
        "pde_assisted_vs_base",
        "pde_static_vs_data",
        "pde_static_vs_base",
    }
    assert controls["pde_assisted_vs_data"]["vorticity_relative_l2"]["high"] < 0
    assert controls["pde_assisted_vs_data"]["enstrophy_relative_error"]["low"] > 0
    assert all(set(x) == set(METRICS) for x in controls.values())
    assert all(x["passes_ordered_gate"] for x in result["claims"].values())


def test_failure_against_either_pde_control_blocks_the_joint_claim_and_abc_claim(assess):
    rows, cells = gate_fixture()
    for row in rows:
        if row["arm"] == "PDE_s":
            row["vorticity_relative_l2"] = 0.7
    claims = assess(rows, arms=ARMS, expected_cells=cells, integral_margin=0.1, draws=100)["claims"]
    assert claims["usefulness"]["passes_ordered_gate"]
    assert [x["passed"] for x in claims["pde_comparability"]["checks"]] == [True, True, True, False]
    assert not claims["pde_comparability"]["passes_ordered_gate"]
    assert claims["abc_increment"]["requirements_passed"]
    assert not claims["abc_increment"]["passes_ordered_gate"]


@pytest.mark.parametrize("all_zero", [True, False])
def test_undefined_ratio_bounds_cannot_pass_an_integral_guardrail(assess, all_zero):
    import json

    rows, cells = gate_fixture()
    for row in rows:
        if row["arm"] == "Data" and (all_zero or row["trajectory"] == 0):
            row["enstrophy_relative_error"] = 0.0
    result = assess(rows, arms=ARMS, expected_cells=cells, integral_margin=0.1, draws=100)
    check = result["claims"]["usefulness"]["checks"][2]
    assert check["effect"]["high"] is None
    assert check["effect"]["zero_reference_bootstrap_draws"] > 0
    assert not check["passed"] and not result["claims"]["usefulness"]["passes_ordered_gate"]
    assert isinstance(check["effect"]["absolute_difference"], float)
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize(
    "damage", ["missing", "duplicate", "step", "nonfinite", "condition", "control"]
)
def test_incomplete_or_inconsistent_evidence_is_rejected(assess, damage):
    rows, cells = gate_fixture()
    row = next(r for r in rows if r["arm"] == "B")
    if damage == "missing":
        rows.remove(row)
    elif damage == "duplicate":
        rows.append(dict(row))
    elif damage == "step":
        row["selected_step"] = 0
    elif damage == "nonfinite":
        row["normalized_mse"] = float("nan")
    elif damage == "condition":
        row["sensor_count"] = 64
    else:
        rows.remove(next(r for r in rows if r["arm"] == "Base"))
    with pytest.raises(ValueError):
        assess(rows, arms=ARMS, expected_cells=cells, integral_margin=0.1, draws=100)
