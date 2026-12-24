"""Shared-candidate validation selection; not confirmation inference or a claim gate."""

import math
from collections import defaultdict
from numbers import Integral

from analyze_canonical import aggregate
from scale_family_run import candidate_grid


def select_validation_candidates(rows, b_definition, expected_cells):
    grid = candidate_grid(b_definition)
    inverse = {v["checkpoint"]: k for k, v in grid.items()}
    rows = list(rows)
    expected_cells = set(expected_cells)
    if not expected_cells:
        raise ValueError("complete nonempty validation cells are required")
    if any(len(cell) != 4 for cell in expected_cells) or len(expected_cells) != math.prod(
        len({cell[i] for cell in expected_cells}) for i in range(4)
    ):
        raise ValueError("validation requires a complete crossed seed/trajectory/frame/draw design")
    seeds = sorted({cell[0] for cell in expected_cells})
    blocks = defaultdict(list)
    for row in rows:
        if row["arm"] not in inverse:
            raise ValueError("selection accepts declared best checkpoints only")
        if any(
            not math.isfinite(row[m]) or row[m] < 0
            for m in ("normalized_mse", "vorticity_relative_l2")
        ):
            raise ValueError("selection requires finite nonnegative validation errors")
        blocks[row["arm"]].append(row)
    if set(blocks) != set(inverse):
        raise ValueError("selection requires the complete candidate matrix")
    steps_by_path = {}
    for path, block in blocks.items():
        cells = {(r["seed"], r["trajectory"], r["frame"], r["draw"]) for r in block}
        if cells != expected_cells or len(cells) != len(block):
            raise ValueError("selection requires complete, exactly paired validation cells")
        steps_by_path[path] = {}
        for seed in seeds:
            values = {r["selected_step"] for r in block if r["seed"] == seed}
            if len(values) != 1 or any(
                not isinstance(v, Integral) or isinstance(v, bool) or v < 0 for v in values
            ):
                raise ValueError("mixed or invalid checkpoint steps within a source seed")
            steps_by_path[path][str(seed)] = int(next(iter(values)))
    mse = aggregate(rows, "normalized_mse")
    vort = aggregate(rows, "vorticity_relative_l2")
    data_mse = mse[grid["Data"]["checkpoint"]]
    if data_mse <= 0:
        raise ValueError("positive Data MSE is required for the fidelity guardrail")
    maximum_mse = 1.05 * data_mse
    groups = defaultdict(list)
    eligible = []
    for candidate, entry in grid.items():
        if candidate == "Data":
            continue
        group = entry["arm"] if entry["regime"] == "coherence" else f"PDE_{entry['regime']}"
        groups[group]
        path = entry["checkpoint"]
        if mse[path] > maximum_mse + 1e-12 * data_mse:
            continue
        steps = steps_by_path[path]
        summary = {
            "candidate": candidate,
            "checkpoint": path,
            "weight": entry["weight"],
            "normalized_mse": mse[path],
            "vorticity_relative_l2": vort[path],
            "selected_steps": steps,
            "no_op_seeds": [seed for seed in seeds if steps[str(seed)] == 0],
        }
        groups[group].append(summary)
        eligible.append(candidate)

    def best(values):
        return (
            min(values, key=lambda v: (v["vorticity_relative_l2"], v["weight"], v["candidate"]))
            if values
            else None
        )

    selected = {name: best(values) for name, values in groups.items()}
    return {
        "status": "selected_on_validation_only",
        "b_definition": b_definition,
        "groups": selected,
        "best_single": best([selected[k] for k in ("A", "B", "C") if selected[k] is not None]),
        "best_coherence": best(
            [
                selected[k]
                for k in ("A", "B", "C", "AB", "AC", "BC", "ABC")
                if selected[k] is not None
            ]
        ),
        "data_mse": data_mse,
        "maximum_mse": maximum_mse,
        "eligible_candidates": sorted(eligible),
        "seeds": seeds,
        "cells_per_candidate": len(expected_cells),
        "rule": "minimum vorticity error within 5% Data MSE; lower lambda then lexical tie; retain no-ops",
        "numerical_guardrail_tolerance_relative": 1e-12,
    }
