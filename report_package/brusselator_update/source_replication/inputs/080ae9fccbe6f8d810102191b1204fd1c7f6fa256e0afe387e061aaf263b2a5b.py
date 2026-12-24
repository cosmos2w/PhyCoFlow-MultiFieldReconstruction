"""Ordered numerical confirmation gates; the caller must authenticate a frozen analysis lock."""

import math
from numbers import Integral, Real

from confirmation_statistics import paired_effect

MSE = "normalized_mse"
VORTICITY = "vorticity_relative_l2"
INTEGRALS = ("enstrophy_relative_error", "energy_dissipation_absolute_error")
COMPARATOR_ROLES = ("base", "data", "best_single", "best_pair", "abc", "pde_assisted", "pde_static")


def assess_confirmation(rows, *, arms, expected_cells, integral_margin, draws=20000):
    """Evaluate the approved claim sequence without selecting models or accessing datasets.

    Passing these numerical requirements alone does not authenticate evidence or
    establish a scientific claim. Production callers must bind this implementation,
    all inputs and margins to the pre-outcome lock. Smaller ``draws`` are for tests.
    """
    if (
        not isinstance(integral_margin, Real)
        or isinstance(integral_margin, bool)
        or not math.isfinite(integral_margin)
        or integral_margin < 0
    ):
        raise ValueError("explicit finite nonnegative integral-error margin required")
    if (
        not isinstance(arms, dict)
        or set(arms) != {*COMPARATOR_ROLES, "candidate"}
        or any(not isinstance(value, str) or not value for value in arms.values())
        or len({arms[key] for key in COMPARATOR_ROLES}) != len(COMPARATOR_ROLES)
        or arms["candidate"] not in {arms[key] for key in ("best_single", "best_pair", "abc")}
    ):
        raise ValueError("distinct complete comparator roles and selected coherence role required")
    rows, cells = list(rows), list(expected_cells)
    seeds = sorted({cell[0] for cell in cells})
    selected_steps, zero_steps = {}, {}
    for arm in sorted(set(arms.values())):
        selected_steps[arm] = {}
        for seed in seeds:
            steps = [
                r.get("selected_step")
                for r in rows
                if r.get("arm") == arm and r.get("seed") == seed
            ]
            if (
                not steps
                or any(not isinstance(s, Integral) or isinstance(s, bool) or s < 0 for s in steps)
                or len(set(steps)) != 1
            ):
                raise ValueError("one consistent nonnegative selected step per arm/source required")
            selected_steps[arm][str(seed)] = int(steps[0])
        zero_steps[arm] = [seed for seed in seeds if selected_steps[arm][str(seed)] == 0]
    claims = {}
    ordered = True
    for name, candidate, references, thresholds in (
        (
            "usefulness",
            arms["candidate"],
            [arms["data"]],
            {MSE: 0.05, VORTICITY: 0.0, **dict.fromkeys(INTEGRALS, integral_margin)},
        ),
        (
            "pde_comparability",
            arms["candidate"],
            [arms["pde_assisted"], arms["pde_static"]],
            {MSE: 0.05, VORTICITY: 0.1},
        ),
        (
            "abc_increment",
            arms["abc"],
            [arms["best_single"], arms["best_pair"]],
            {MSE: 0.05, VORTICITY: 0.0, **dict.fromkeys(INTEGRALS, integral_margin)},
        ),
    ):
        checks = []
        for reference in references:
            for metric, margin in thresholds.items():
                effect = paired_effect(
                    rows, candidate, reference, metric, expected_cells=cells, draws=draws
                )
                passed = effect["high"] is not None and effect["high"] < margin
                checks.append({"effect": effect, "margin": margin, "passed": passed})
        updated = not zero_steps[candidate] if name != "pde_comparability" else True
        passed = all(check["passed"] for check in checks) and updated
        claims[name] = {
            "checks": checks,
            "requirements_passed": passed,
            "required_nonzero_updates": updated,
            "prerequisites_passed": ordered,
            "passes_ordered_gate": ordered and passed,
        }
        ordered = ordered and passed
    controls = {}
    for candidate_role, reference_role in (
        ("candidate", "base"),
        ("pde_assisted", "data"),
        ("pde_assisted", "base"),
        ("pde_static", "data"),
        ("pde_static", "base"),
    ):
        controls[f"{candidate_role}_vs_{reference_role}"] = {
            metric: paired_effect(
                rows,
                arms[candidate_role],
                arms[reference_role],
                metric,
                expected_cells=cells,
                draws=draws,
            )
            for metric in (MSE, VORTICITY, *INTEGRALS)
        }
    sensitivity = []
    for mse_margin in (0.0, 0.02, 0.05):
        for vort_margin in (0.0, 0.05, 0.1):
            ordered = True
            gates = {}
            for name, claim in claims.items():
                passed = claim["required_nonzero_updates"]
                for check in claim["checks"]:
                    metric = check["effect"]["metric"]
                    margin = (
                        mse_margin
                        if metric == MSE
                        else vort_margin
                        if metric == VORTICITY and name == "pde_comparability"
                        else check["margin"]
                    )
                    high = check["effect"]["high"]
                    passed = passed and high is not None and high < margin
                ordered = ordered and passed
                gates[name] = ordered
            sensitivity.append(
                {
                    "mse_margin": mse_margin,
                    "pde_vorticity_margin": vort_margin,
                    "passes_ordered_gates": gates,
                }
            )
    return {
        "claims": claims,
        "control_contrasts": controls,
        "margin_sensitivity": sensitivity,
        "integral_margin": integral_margin,
        "selected_steps": selected_steps,
        "zero_step_sources": zero_steps,
        "bootstrap_draws": draws,
        "checkpoint_authentication_performed": False,
        "interpretation": "Numerical gates conditional on authenticated, prelocked evidence; not a model selection or lock validator.",
    }
