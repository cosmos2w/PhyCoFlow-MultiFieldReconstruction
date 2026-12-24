"""Complete four-source development analysis; no method or seed selection."""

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
ARMS = (
    "Frozen8",
    "Frozen8+Filter",
    "Aligned8",
    "Filtered8",
    "ArchivedData",
    "ArchivedData+Filter",
)
PAIRS = (
    ("Filtered8", "Frozen8+Filter"),
    ("Filtered8", "ArchivedData+Filter"),
    ("Aligned8", "Frozen8"),
    ("Aligned8", "ArchivedData"),
    ("Filtered8", "Aligned8"),
    ("Frozen8+Filter", "Frozen8"),
    ("ArchivedData+Filter", "ArchivedData"),
)


def analyze(records, expected):
    seeds, ids = expected["seeds"], expected["trajectory_ids"]
    if (
        seeds != [143, 144, 145, 146]
        or set(records) != set(seeds)
        or not ids
        or len(set(ids)) != len(ids)
    ):
        raise ValueError("complete independent source cohort 143–146 required")
    if expected["frames"] != [1, 120, 239] or expected["draws"] != 2:
        raise ValueError("fixed frames and draws required")
    cells = {(ic, f, d) for ic in ids for f in expected["frames"] for d in range(2)}
    arrays = {arm: [] for arm in ARMS}
    for seed in seeds:
        if set(records[seed]) != set(ARMS):
            raise ValueError("complete six-arm cohort required")
        for arm, record in records[seed].items():
            identity = {
                "case": "brusselator",
                "split": "validation",
                "source_seed": seed,
                "trajectory_ids": ids,
                "frames": expected["frames"],
                "draws": 2,
            }
            rows = record["rows"]
            actual = [(r["trajectory_id"], r["frame"], r["draw"]) for r in rows]
            if (
                record.get("complete") is not True
                or len(actual) != len(cells)
                or set(actual) != cells
                or any(record["identity"].get(k) != v for k, v in identity.items())
            ):
                raise ValueError("incomplete or changed validation cohort")
            for row in rows:
                if (
                    row["source_seed"] != seed
                    or set(row["metrics"]) != set(METRICS)
                    or not all(
                        np.isfinite(v) and v >= 0 for v in row["metrics"].values()
                    )
                ):
                    raise ValueError("invalid source or metric payload")
            arrays[arm].append(
                [
                    [
                        np.mean(
                            [r["metrics"][m] for r in rows if r["trajectory_id"] == ic]
                        )
                        for m in METRICS
                    ]
                    for ic in ids
                ]
            )
    arrays = {arm: np.asarray(values) for arm, values in arrays.items()}
    rng = np.random.default_rng(20260908)
    source_draws = rng.integers(4, size=(10000, 4))
    ic_draws = rng.integers(len(ids), size=(10000, len(ids)))
    bootstrap = {}
    for arm, values in arrays.items():
        bootstrap[arm] = np.concatenate(
            [
                values[
                    source_draws[start : start + 128, :, None],
                    ic_draws[start : start + 128, None, :],
                ].mean(axis=(1, 2))
                for start in range(0, 10000, 128)
            ]
        )
    means = {
        arm: dict(zip(METRICS, values.mean(axis=(0, 1)).tolist(), strict=True))
        for arm, values in arrays.items()
    }
    per_source = {
        str(seed): {
            arm: dict(zip(METRICS, values[i].mean(axis=0).tolist(), strict=True))
            for arm, values in arrays.items()
        }
        for i, seed in enumerate(seeds)
    }
    contrasts = {}
    for candidate, reference in PAIRS:
        effects = {}
        for i, metric in enumerate(METRICS):
            cm, rm = means[candidate][metric], means[reference][metric]
            delta = bootstrap[candidate][:, i] - bootstrap[reference][:, i]
            denom = bootstrap[reference][:, i]
            per_seed = np.array(
                [
                    per_source[str(s)][candidate][metric]
                    - per_source[str(s)][reference][metric]
                    for s in seeds
                ]
            )
            effects[metric] = {
                "difference": cm - rm,
                "difference_ci95": np.quantile(delta, [0.025, 0.975]).tolist(),
                "relative_change_percent": 100 * (cm / rm - 1) if rm > 0 else None,
                "relative_ci95_percent": np.quantile(
                    100 * delta / denom, [0.025, 0.975]
                ).tolist()
                if np.all(denom > 0)
                else None,
                "per_source_difference": dict(
                    zip(map(str, seeds), per_seed.tolist(), strict=True)
                ),
                "worst_source_difference": float(per_seed.max()),
                "leave_one_source_out_difference": {
                    str(s): float(np.delete(per_seed, j).mean())
                    for j, s in enumerate(seeds)
                },
            }
        contrasts[f"{candidate} versus {reference}"] = effects
    checks, intervals = {}, {}
    for candidate, reference in PAIRS[:2]:
        key = f"{candidate} versus {reference}"
        checks[reference] = {
            "normalized_mse": contrasts[key]["normalized_mse"]["difference"] <= 0,
            "v_gradient_error": contrasts[key]["v_gradient_error"]["difference"] < 0,
        }
        intervals[reference] = {
            "normalized_mse": contrasts[key]["normalized_mse"]["difference_ci95"][1]
            <= 0,
            "v_gradient_error": contrasts[key]["v_gradient_error"]["difference_ci95"][1]
            < 0,
        }
    passed = all(v for part in checks.values() for v in part.values())
    confident = all(v for part in intervals.values() for v in part.values())
    return {
        "means": means,
        "per_source_means": per_source,
        "contrasts": contrasts,
        "screen": {
            "checks": checks,
            "favorable_interval_checks": intervals,
            "mean_order_passed": passed,
            "decision": "fail_development_ordering"
            if not passed
            else "pass_development_ordering"
            if confident
            else "uncertain_development_ordering",
        },
        "bootstrap": {
            "seed": 20260908,
            "draws": 10000,
            "units": "crossed source and IC, paired across methods",
        },
        "source142_included": False,
        "confirmation_claim": False,
        "limits": "Four-source validation development; limited seed precision and no selection-uncertainty correction.",
    }
