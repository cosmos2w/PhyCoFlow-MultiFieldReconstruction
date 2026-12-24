"""Fixed sampler-trial screens with paired IC uncertainty; no outcome-driven selection."""

import numpy as np

NATIVE = (
    "normalized_mse",
    "u_normalized_mse",
    "u_gradient_error",
    "u_laplacian_error",
    "v_normalized_mse",
    "v_gradient_error",
    "v_laplacian_error",
    "reaction_rate_error",
    "mean_concentration_error",
    "positivity_violation_fraction",
    "positivity_violation_mse",
    "paired_pde_residual_mse",
    "integral_balance_squared",
    "target_paired_pde_residual_mse",
    "target_integral_balance_squared",
    "integral_balance_error",
    "spectrum_relative_error",
)
METRICS = (
    NATIVE
    + tuple(f"common{n}_{m}" for n in (64, 128) for m in NATIVE)
    + tuple(
        f"{prefix}tail{n}_power_fraction"
        for n in (64, 128)
        for prefix in ("", "target_")
    )
)
ENDPOINTS = ("normalized_mse", "v_gradient_error")
ARMS = (
    "Frozen8",
    "Frozen8_replay",
    "Frozen32",
    "Align32",
    "Align8_updates",
    "Align8_calls",
    "Align32+Smoothing32",
    "Align8_updates+Smoothing32",
    "Align8_calls+Smoothing32",
    "ArchivedData+Smoothing32",
)


def analyze(records, expected):
    if (
        set(records) != set(ARMS)
        or expected["case"] != "brusselator"
        or expected["split"] != "validation"
        or expected["frames"] != [1, 120, 239]
        or expected["draws"] != 2
    ):
        raise ValueError("complete fixed validation comparison required")
    cells = {
        (i, f, d)
        for i in expected["trajectory_ids"]
        for f in expected["frames"]
        for d in (0, 1)
    }
    arrays = {}
    for arm, record in records.items():
        actual = [(r["trajectory_id"], r["frame"], r["draw"]) for r in record["rows"]]
        if (
            record.get("complete") is not True
            or set(actual) != cells
            or len(actual) != len(cells)
            or any(record["identity"].get(k) != v for k, v in expected.items())
        ):
            raise ValueError(f"{arm}: incomplete or mismatched cohort")
        for row in record["rows"]:
            if (
                row["source_seed"] != expected["source_seed"]
                or set(row["metrics"]) != set(METRICS)
                or not all(np.isfinite(v) and v >= 0 for v in row["metrics"].values())
            ):
                raise ValueError(f"{arm}: invalid source or metric payload")
        arrays[arm] = np.array(
            [
                np.mean(
                    [
                        [r["metrics"][m] for m in METRICS]
                        for r in record["rows"]
                        if r["trajectory_id"] == identifier
                    ],
                    axis=0,
                )
                for identifier in expected["trajectory_ids"]
            ]
        )
    frozen = [
        {
            (r["trajectory_id"], r["frame"], r["draw"]): r["metrics"]
            for r in records[arm]["rows"]
        }
        for arm in ("Frozen8", "Frozen8_replay")
    ]
    if frozen[0] != frozen[1]:
        raise ValueError("identical eight-step frozen imports must replay exactly")
    means = {arm: dict(zip(METRICS, a.mean(0).tolist())) for arm, a in arrays.items()}
    indices = np.random.default_rng(20260908).integers(
        len(expected["trajectory_ids"]), size=(10000, len(expected["trajectory_ids"]))
    )
    comparisons = {}
    for reference in (
        "Frozen32",
        "Align8_updates",
        "Align8_calls",
        "ArchivedData+Smoothing32",
    ):
        delta = arrays["Align32"] - arrays[reference]
        interval = np.quantile(delta[indices].mean(1), [0.025, 0.975], axis=0)
        comparisons[reference] = {
            m: {
                "difference": float(delta[:, j].mean()),
                "difference_ci95": interval[:, j].tolist(),
                "ratio": means["Align32"][m] / means[reference][m]
                if means[reference][m] > 0
                else None,
            }
            for j, m in enumerate(METRICS)
        }

    def screen(references, *, strict_physics):
        checks = {
            ref: {
                "normalized_mse": means["Align32"]["normalized_mse"]
                <= means[ref]["normalized_mse"],
                "v_gradient_error": means["Align32"]["v_gradient_error"]
                < means[ref]["v_gradient_error"]
                if strict_physics
                else means["Align32"]["v_gradient_error"]
                <= means[ref]["v_gradient_error"],
            }
            for ref in references
        }
        passed = all(v for row in checks.values() for v in row.values())
        crossing = [
            f"{ref}/{m}"
            for ref in references
            for m in ENDPOINTS
            if comparisons[ref][m]["difference_ci95"][0]
            <= 0
            <= comparisons[ref][m]["difference_ci95"][1]
        ]
        return {
            "mean_order_passed": passed,
            "checks": checks,
            "zero_in_descriptive_intervals": crossing,
            "apparent_advantage_uncertain": bool(passed and crossing),
        }

    return {
        "means": means,
        "comparisons": comparisons,
        "screens": {
            "alignment_mechanism": screen(
                ("Frozen32", "Align8_updates"), strict_physics=True
            ),
            "training_call_advantage": screen(("Align8_calls",), strict_physics=True),
            "competitive_raw_source": screen(
                ("ArchivedData+Smoothing32",), strict_physics=False
            ),
        },
        "bootstrap": {
            "resamples": 10000,
            "seed": 20260908,
            "unit": "paired IC after averaging frames/draws",
            "source_seeds": 1,
            "selection_uncertainty_included": False,
        },
        "confirmation_claim": False,
        "automatic_source_promotion": False,
    }
