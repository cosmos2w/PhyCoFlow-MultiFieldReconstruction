"""Development selection with explicit constraints; never a confirmation verdict."""

from collections import defaultdict

import numpy as np

from cases.kolmogorov.confirmation_statistics import paired_effect


def trajectory_means(record):
    if not record.get("complete") or not record["rows"]:
        raise ValueError("complete nonempty evaluation required")
    grouped = defaultdict(list)
    for row in record["rows"]:
        grouped[(row["source_seed"], row["trajectory_id"])].append(row["metrics"])
    keys = tuple(record["rows"][0]["metrics"])
    return {
        cell: {key: float(np.mean([r[key] for r in rows])) for key in keys}
        for cell, rows in grouped.items()
    }


def evaluation_means(record):
    cells = trajectory_means(record)
    keys = next(iter(cells.values()))
    return {key: float(np.mean([cell[key] for cell in cells.values()])) for key in keys}


def select_weights(case, data_record, candidates, *, mse_tolerance=0.05):
    records = [data_record] + [record for values in candidates.values() for _, record in values]
    if any(r["identity"]["split"] != "validation" for r in records):
        raise ValueError("weight selection may read validation only")
    reference_cells = set(trajectory_means(data_record))
    if any(set(trajectory_means(r)) != reference_cells for r in records):
        raise ValueError("weight selection requires matched validation source/trajectory cells")
    if case not in {"ks", "brusselator"} or not np.isfinite(mse_tolerance) or mse_tolerance < 0:
        raise ValueError("explicit case and nonnegative development MSE tolerance required")
    primary = "derivative_composite_error" if case == "ks" else "v_gradient_error"
    control = evaluation_means(data_record)
    selected = {}
    for arm, values in candidates.items():
        choices = []
        for weight, record in values:
            means = evaluation_means(record)
            choices.append(
                {
                    "weight": weight,
                    "means": means,
                    "mse_guard_passed": means["normalized_mse"]
                    <= (1 + mse_tolerance) * control["normalized_mse"],
                }
            )
        if not choices:
            raise ValueError("each available arm needs at least one validation candidate")
        eligible = [r for r in choices if r["mse_guard_passed"]]
        # Preserve a failed arm for replication/reporting, rather than dropping it.
        chosen = (
            min(
                eligible,
                key=lambda r: (r["means"][primary], r["means"]["normalized_mse"], r["weight"]),
            )
            if eligible
            else min(choices, key=lambda r: (r["means"]["normalized_mse"], r["weight"]))
        )
        selected[arm] = {
            **chosen,
            "candidates": choices,
            "selection_status": "eligible_minimum_physical_error"
            if eligible
            else "all_MSE_guard_failed_minimum_MSE_preserved",
        }
    eligible_arms = [
        arm
        for arm, value in selected.items()
        if arm not in {"PDE", "B_SF_lag", "B_SF_band"} and value["mse_guard_passed"]
    ]

    def representative(arms):
        return (
            min(
                arms,
                key=lambda arm: (
                    selected[arm]["means"][primary],
                    selected[arm]["means"]["normalized_mse"],
                    arm,
                ),
            )
            if arms
            else None
        )

    full = "A+B_SF+C" if case == "ks" else "A+B+C"
    return {
        "case": case,
        "split": "validation",
        "primary_metric": primary,
        "development_mse_tolerance": mse_tolerance,
        "data_means": control,
        "arms": selected,
        "primary_candidate": representative(eligible_arms),
        "best_single": representative([arm for arm in eligible_arms if "+" not in arm]),
        "best_proper_subset": representative([arm for arm in eligible_arms if arm != full]),
        "full_combination": full if full in selected else None,
        "confirmation_claim": False,
        "policy": "choose minimum physical error among validation candidates within MSE tolerance; if none, retain minimum-MSE failed candidate; no test data or inferential non-inferiority claim",
    }


def contrast_records(records, candidate, reference, metric, *, draws=20000):
    rows, cells = [], set()
    for arm in (candidate, reference):
        for record in records[arm]:
            if not record.get("complete"):
                raise ValueError("complete evaluation records required for a contrast")
            for row in record["rows"]:
                cell = (
                    row["source_seed"],
                    int(row["trajectory_id"]),
                    0 if row["frame"] is None else row["frame"],
                    row["draw"],
                )
                if arm == reference:
                    cells.add(cell)
                rows.append(
                    {
                        "arm": arm,
                        "seed": cell[0],
                        "trajectory": cell[1],
                        "initial_seed": cell[1],
                        "frame": cell[2],
                        "draw": cell[3],
                        metric: row["metrics"][metric],
                    }
                )
    result = paired_effect(
        rows, candidate, reference, metric, expected_cells=sorted(cells), draws=draws
    )
    result["confirmation_claim"] = False
    result["scope"] = (
        "development descriptive contrast; weight selection occurred on validation from source 142"
    )
    return result
