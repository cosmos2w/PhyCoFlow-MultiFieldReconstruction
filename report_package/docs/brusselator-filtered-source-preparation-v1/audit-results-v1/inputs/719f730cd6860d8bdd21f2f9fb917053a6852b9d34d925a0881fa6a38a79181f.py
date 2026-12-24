"""Paired confirmation arithmetic; this module does not select models or grant claim gates."""

import math
from itertools import product
from numbers import Integral, Real

import numpy as np

BOOTSTRAP_SEED = 202709


def _paired_arrays(rows, candidate, reference, metric, expected_cells):
    if (
        any(not isinstance(arm, str) or not arm for arm in (candidate, reference))
        or candidate == reference
    ):
        raise ValueError("distinct named candidate and reference required")
    cells = [tuple(cell) for cell in expected_cells]
    if (
        not cells
        or any(len(cell) != 4 for cell in cells)
        or any(
            not isinstance(value, Integral) or isinstance(value, bool) or value < 0
            for cell in cells
            for value in cell
        )
    ):
        raise ValueError("nonempty integer seed/trajectory/frame/draw cells required")
    expected = set(cells)
    axes = [sorted({cell[i] for cell in expected}) for i in range(4)]
    if len(cells) != len(expected) or expected != set(product(*axes)):
        raise ValueError("expected cells must form a complete unique crossed design")
    blocks = {arm: {} for arm in (candidate, reference)}
    paired_rows = [row for row in rows if row.get("arm") in blocks]
    condition_keys = (
        "native_grid",
        "reynolds",
        "sensor_count",
        "sensor_layout",
        "noise_std_training_units",
        "layout_seed",
    )
    for key in condition_keys:
        if any(key in row for row in paired_rows):
            values = [row.get(key) for row in paired_rows]
            if any(
                value is None
                or isinstance(value, bool)
                or not isinstance(value, (str, Real))
                or (isinstance(value, Real) and not math.isfinite(value))
                for value in values
            ):
                raise ValueError("complete finite condition metadata required")
            if any(value != values[0] for value in values):
                raise ValueError("one matched evaluation condition required per contrast")
    has_initial = any("initial_seed" in row for row in paired_rows)
    initial_seeds = {}
    for row in paired_rows:
        cell = tuple(row.get(key) for key in ("seed", "trajectory", "frame", "draw"))
        if any(
            not isinstance(value, Integral) or isinstance(value, bool) or value < 0
            for value in cell
        ):
            raise ValueError("integer seed/trajectory/frame/draw metadata required")
        if cell not in expected or cell in blocks[row["arm"]]:
            raise ValueError("candidate and reference require unique exactly paired cells")
        if has_initial:
            initial = row.get("initial_seed")
            if not isinstance(initial, Integral) or isinstance(initial, bool) or initial < 0:
                raise ValueError("complete integer initial_seed metadata required")
            if cell[1] in initial_seeds and initial_seeds[cell[1]] != initial:
                raise ValueError("initial_seed must match across each paired trajectory")
            initial_seeds[cell[1]] = initial
        value = row.get(metric)
        if not isinstance(value, Real) or isinstance(value, bool) or not math.isfinite(value):
            raise ValueError("finite numerical metric values required")
        blocks[row["arm"]][cell] = float(value)
    if any(set(block) != expected for block in blocks.values()):
        raise ValueError("candidate and reference must cover every expected cell")
    if has_initial and len(set(initial_seeds.values())) != len(axes[1]):
        raise ValueError("distinct trajectories require distinct initial_seed values")
    arrays = [
        np.array(
            [
                [
                    np.mean(
                        [
                            blocks[arm][(seed, trajectory, frame, draw)]
                            for frame, draw in product(axes[2], axes[3])
                        ]
                    )
                    for trajectory in axes[1]
                ]
                for seed in axes[0]
            ]
        )
        for arm in (candidate, reference)
    ]
    if not all(np.isfinite(array).all() for array in arrays):
        raise ValueError("nonfinite source-trajectory aggregates")
    return arrays, axes


def paired_effect(
    rows, candidate, reference, metric, *, expected_cells, draws=20000, relative=True
):
    """Return signed differences in original metric units and optional error ratios.

    ``absolute_difference`` means candidate minus reference, not its absolute value.
    Signed diagnostics require explicit difference-only mode (``relative=False``).
    """
    if not isinstance(draws, Integral) or isinstance(draws, bool) or draws < 1:
        raise ValueError("positive integer bootstrap draw count required")
    if not isinstance(relative, bool):
        raise TypeError("explicit Boolean relative-error mode required")
    rows = list(rows)
    (a, b), axes = _paired_arrays(rows, candidate, reference, metric, expected_cells)
    if relative and any(row[metric] < 0 for row in rows if row["arm"] in {candidate, reference}):
        raise ValueError("relative error mode requires nonnegative metric values")
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    ss = rng.integers(len(axes[0]), size=(draws, len(axes[0])))
    tt = rng.integers(len(axes[1]), size=(draws, len(axes[1])))
    sampled_a = a[ss[:, :, None], tt[:, None, :]].mean((1, 2))
    sampled_b = b[ss[:, :, None], tt[:, None, :]].mean((1, 2))
    differences = sampled_a - sampled_b
    if not np.isfinite(differences).all() or not np.isfinite([a.mean(), b.mean()]).all():
        raise ValueError("nonfinite bootstrap effects")
    zeros = int(np.count_nonzero(sampled_b == 0))
    relative_change, low, high = None, None, None
    status = "not_requested"
    if relative:
        if b.mean() == 0:
            status = "zero_reference_mean"
        else:
            relative_change = float(a.mean() / b.mean() - 1)
            status = "zero_bootstrap_reference" if zeros else "defined"
            if not zeros:
                ratios = sampled_a / sampled_b - 1
                if not np.isfinite(ratios).all():
                    raise ValueError("nonfinite bootstrap ratios")
                low, high = map(float, np.quantile(ratios, [0.025, 0.975]))
            if not math.isfinite(relative_change):
                raise ValueError("nonfinite mean ratio")
    difference_low, difference_high = np.quantile(differences, [0.025, 0.975])
    return {
        "candidate": candidate,
        "reference": reference,
        "metric": metric,
        "candidate_mean": float(a.mean()),
        "reference_mean": float(b.mean()),
        "absolute_difference": float(a.mean() - b.mean()),
        "difference_low": float(difference_low),
        "difference_high": float(difference_high),
        "relative_change": relative_change,
        "low": low,
        "high": high,
        "relative_status": status,
        "zero_reference_bootstrap_draws": zeros,
        "source_seeds": list(map(int, axes[0])),
        "counts": {
            "sources": len(axes[0]),
            "trajectories": len(axes[1]),
            "frames": len(axes[2]),
            "diffusion_draws": len(axes[3]),
            "source_trajectory_cells": a.size,
            "rows_per_arm": math.prod(map(len, axes)),
        },
        "bootstrap_draws": int(draws),
        "bootstrap_seed": BOOTSTRAP_SEED,
        "method": "paired crossed source/trajectory percentile bootstrap; two-sided 95%",
        "interpretation": "approximate intervals, not exact finite-source coverage or a claim-gate decision",
    }


def paired_sensitivity(
    rows,
    candidate,
    reference,
    metric,
    *,
    expected_cells,
    source_cohorts,
    draws=20000,
    relative=True,
):
    """Retain the complete aggregate and every source sensitivity, including no-ops.

    Cohorts must be an explicit exhaustive disjoint partition. This function records
    selected steps but does not decide whether a zero-step selection passes a gate.
    """
    rows, cells = list(rows), [tuple(cell) for cell in expected_cells]
    aggregate = paired_effect(
        rows, candidate, reference, metric, expected_cells=cells, draws=draws, relative=relative
    )
    seeds = aggregate["source_seeds"]
    if not isinstance(source_cohorts, dict) or not source_cohorts:
        raise ValueError("source cohorts must partition the declared sources")
    cohorts = {}
    for name, members in source_cohorts.items():
        if (
            not isinstance(name, str)
            or not name
            or not isinstance(members, (list, tuple))
            or not members
        ):
            raise ValueError("named nonempty cohorts must partition the declared sources")
        if any(not isinstance(seed, Integral) or isinstance(seed, bool) for seed in members):
            raise ValueError("integer cohorts must partition the declared sources")
        cohorts[name] = list(members)
    flattened = [seed for members in cohorts.values() for seed in members]
    if sorted(flattened) != seeds:
        raise ValueError(
            "source cohorts must partition the declared sources without overlap or omission"
        )
    steps = {arm: {} for arm in (candidate, reference)}
    for row in rows:
        if row["arm"] not in steps:
            continue
        step = row.get("selected_step")
        if not isinstance(step, Integral) or isinstance(step, bool) or step < 0:
            raise ValueError("nonnegative integer selected_step required")
        block, seed = steps[row["arm"]], str(row["seed"])
        if seed in block and block[seed] != step:
            raise ValueError("selected_step must be constant within each arm/source")
        block[seed] = int(step)

    def subset(members):
        keep = set(members)
        return paired_effect(
            [row for row in rows if row["seed"] in keep],
            candidate,
            reference,
            metric,
            expected_cells=[cell for cell in cells if cell[0] in keep],
            draws=draws,
            relative=relative,
        )

    return {
        "aggregate": aggregate,
        "per_source": {str(seed): subset([seed]) for seed in seeds},
        "leave_one_source_out": {
            str(seed): subset([other for other in seeds if other != seed]) for seed in seeds
        }
        if len(seeds) > 1
        else {},
        "source_cohorts": {name: subset(members) for name, members in sorted(cohorts.items())},
        "selected_steps": steps,
        "zero_step_sources": {
            arm: sorted(int(seed) for seed, step in block.items() if step == 0)
            for arm, block in steps.items()
        },
        "interpretation": "descriptive sensitivities; no source deletion, model selection or claim gate",
    }
