"""Confirmation arithmetic must preserve pairing, source variation and undefined ratios."""

from itertools import product
from pathlib import Path

import numpy as np
import pytest
from test_kolmogorov_physics import load_case_module


def paired_fixture():
    cells = set(product(range(142, 147), range(2), (1, 30, 59), range(2)))
    rows = []
    for seed, trajectory, frame, draw in sorted(cells):
        reference = 0.5 + 0.2 * (seed - 142) + 2 * trajectory + 0.001 * frame + 0.03 * draw
        candidate = reference * (0.95 + 0.01 * (seed - 142) + 0.02 * trajectory) + 0.001 * frame
        for arm, value in (("Data", reference), ("Coherence", candidate)):
            rows.append(
                {
                    "arm": arm,
                    "seed": seed,
                    "trajectory": trajectory,
                    "frame": frame,
                    "draw": draw,
                    "selected_step": 150,
                    "error": value,
                }
            )
    return rows, cells


def test_paired_effect_matches_existing_crossed_bootstrap_and_ratio_of_cell_means(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "cases/kolmogorov"))
    rows, cells = paired_fixture()
    actual = load_case_module("confirmation_statistics").paired_effect(
        rows, "Coherence", "Data", "error", expected_cells=cells
    )
    old = load_case_module("analyze_canonical").paired_ratio_interval(
        rows, "Coherence", "Data", "error", draws=20000
    )
    a = np.array(
        [
            [
                np.mean(
                    [
                        r["error"]
                        for r in rows
                        if r["arm"] == "Coherence"
                        and r["seed"] == seed
                        and r["trajectory"] == trajectory
                    ]
                )
                for trajectory in range(2)
            ]
            for seed in range(142, 147)
        ]
    )
    b = np.array(
        [
            [
                np.mean(
                    [
                        r["error"]
                        for r in rows
                        if r["arm"] == "Data"
                        and r["seed"] == seed
                        and r["trajectory"] == trajectory
                    ]
                )
                for trajectory in range(2)
            ]
            for seed in range(142, 147)
        ]
    )
    assert actual["candidate_mean"] == pytest.approx(a.mean())
    assert actual["reference_mean"] == pytest.approx(b.mean())
    assert actual["absolute_difference"] == pytest.approx(a.mean() - b.mean())
    assert actual["relative_change"] != pytest.approx((a / b - 1).mean(), abs=1e-6)
    for key in ("relative_change", "low", "high"):
        assert actual[key] == pytest.approx(old[key], abs=1e-14)
    rng = np.random.default_rng(202709)
    ss = rng.integers(5, size=(20000, 5))
    tt = rng.integers(2, size=(20000, 2))
    differences = (a[ss[:, :, None], tt[:, None, :]] - b[ss[:, :, None], tt[:, None, :]]).mean(
        (1, 2)
    )
    assert [actual["difference_low"], actual["difference_high"]] == pytest.approx(
        np.quantile(differences, [0.025, 0.975]), abs=1e-14
    )
    assert actual["counts"] == {
        "sources": 5,
        "trajectories": 2,
        "frames": 3,
        "diffusion_draws": 2,
        "source_trajectory_cells": 10,
        "rows_per_arm": 60,
    }
    assert actual["bootstrap_draws"] == 20000
    shuffled = list(reversed(rows))
    assert (
        load_case_module("confirmation_statistics").paired_effect(
            shuffled, "Coherence", "Data", "error", expected_cells=cells
        )
        == actual
    )


def test_zero_reference_and_signed_diagnostics_keep_differences_without_invalid_ratios(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "cases/kolmogorov"))
    import json

    effect = load_case_module("confirmation_statistics").paired_effect
    rows, cells = paired_fixture()
    zero = [{**r, "error": 0.0 if r["arm"] == "Data" else r["error"]} for r in rows]
    result = effect(zero, "Coherence", "Data", "error", expected_cells=cells)
    assert result["absolute_difference"] == result["candidate_mean"]
    assert result["relative_status"] == "zero_reference_mean"
    assert result["relative_change"] is result["low"] is result["high"] is None
    assert result["zero_reference_bootstrap_draws"] == 20000
    assert np.isfinite([result["difference_low"], result["difference_high"]]).all()
    json.dumps(result, allow_nan=False)


def test_source_sensitivity_retains_all_sources_and_records_no_op_steps(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "cases/kolmogorov"))
    module = load_case_module("confirmation_statistics")
    rows, cells = paired_fixture()
    rows = [
        {**r, "selected_step": 0 if r["seed"] == 146 and r["arm"] == "Coherence" else 150}
        for r in rows
    ]
    cohorts = {"selection": [142, 143, 144], "additional": [145, 146]}
    result = module.paired_sensitivity(
        rows, "Coherence", "Data", "error", expected_cells=cells, source_cohorts=cohorts, draws=200
    )
    assert result["aggregate"] == module.paired_effect(
        rows, "Coherence", "Data", "error", expected_cells=cells, draws=200
    )
    assert set(result["per_source"]) == set(map(str, range(142, 147)))
    assert set(result["leave_one_source_out"]) == set(map(str, range(142, 147)))
    assert result["source_cohorts"]["additional"]["source_seeds"] == [145, 146]
    assert result["selected_steps"]["Coherence"]["146"] == 0
    assert result["zero_step_sources"] == {"Coherence": [146], "Data": []}
    for seed in range(142, 147):
        remaining = {cell for cell in cells if cell[0] != seed}
        assert result["leave_one_source_out"][str(seed)] == module.paired_effect(
            [r for r in rows if r["seed"] != seed],
            "Coherence",
            "Data",
            "error",
            expected_cells=remaining,
            draws=200,
        )
    for invalid in (
        {"selection": [142, 143, 144]},
        {"a": [142, 143, 144], "b": [144, 145, 146]},
        {"all": list(range(142, 147)), "empty": []},
    ):
        with pytest.raises(ValueError, match="partition"):
            module.paired_sensitivity(
                rows,
                "Coherence",
                "Data",
                "error",
                expected_cells=cells,
                source_cohorts=invalid,
                draws=200,
            )
    rows[0]["selected_step"] = 50
    with pytest.raises(ValueError, match="selected_step"):
        module.paired_sensitivity(
            rows,
            "Coherence",
            "Data",
            "error",
            expected_cells=cells,
            source_cohorts=cohorts,
            draws=200,
        )


def test_zero_bootstrap_reference_and_signed_diagnostics(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "cases/kolmogorov"))
    import json

    effect = load_case_module("confirmation_statistics").paired_effect
    rows, cells = paired_fixture()
    sparse = [
        {**r, "error": float(r["trajectory"]) if r["arm"] == "Data" else r["error"]} for r in rows
    ]
    result = effect(sparse, "Coherence", "Data", "error", expected_cells=cells)
    assert result["reference_mean"] == 0.5
    assert result["relative_change"] == result["candidate_mean"] / 0.5 - 1
    assert result["relative_status"] == "zero_bootstrap_reference"
    assert result["low"] is result["high"] is None
    assert 0 < result["zero_reference_bootstrap_draws"] < 20000
    signed = [{**r, "error": -1.0 if r["arm"] == "Data" else -0.8} for r in rows]
    with pytest.raises(ValueError, match="nonnegative"):
        effect(signed, "Coherence", "Data", "error", expected_cells=cells)
    result = effect(signed, "Coherence", "Data", "error", expected_cells=cells, relative=False)
    assert result["relative_status"] == "not_requested"
    assert result["reference_mean"] == -1.0
    assert result["absolute_difference"] == pytest.approx(0.2)
    assert result["relative_change"] is result["low"] is result["high"] is None
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize(
    "corruption",
    [
        "missing",
        "duplicate",
        "float_id",
        "bool_id",
        "missing_metric",
        "infinite",
        "condition",
        "initial_seed",
    ],
)
def test_rejects_incomplete_or_mixed_evidence(monkeypatch, corruption):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "cases/kolmogorov"))
    effect = load_case_module("confirmation_statistics").paired_effect
    rows, cells = paired_fixture()
    rows = [
        {
            **r,
            "native_grid": 256,
            "reynolds": 40,
            "sensor_count": 32,
            "sensor_layout": "on_reference",
            "noise_std_training_units": 0.0,
            "layout_seed": 2027,
            "initial_seed": 60000 + r["trajectory"],
        }
        for r in rows
    ]
    if corruption == "missing":
        rows.pop()
    elif corruption == "duplicate":
        rows.append(dict(rows[0]))
    elif corruption == "float_id":
        rows[0]["seed"] = float(rows[0]["seed"])
    elif corruption == "bool_id":
        rows[0]["draw"] = False
    elif corruption == "missing_metric":
        del rows[0]["error"]
    elif corruption == "infinite":
        rows[0]["error"] = float("inf")
    elif corruption == "condition":
        rows[0]["sensor_count"] = 64
    else:
        rows[0]["initial_seed"] += 1
    with pytest.raises(ValueError):
        effect(rows, "Coherence", "Data", "error", expected_cells=cells, draws=200)


def test_repeated_frames_and_draws_do_not_create_independent_samples(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "cases/kolmogorov"))
    effect = load_case_module("confirmation_statistics").paired_effect
    rows, cells = paired_fixture()
    expected = effect(rows, "Coherence", "Data", "error", expected_cells=cells, draws=1000)
    repeated = [
        {**row, "frame": row["frame"] + 100 * frame_copy, "draw": row["draw"] + 2 * draw_copy}
        for row in rows
        for frame_copy, draw_copy in product(range(2), repeat=2)
    ]
    expanded = {
        tuple(row[key] for key in ("seed", "trajectory", "frame", "draw")) for row in repeated
    }
    actual = effect(repeated, "Coherence", "Data", "error", expected_cells=expanded, draws=1000)
    for key in (
        "candidate_mean",
        "reference_mean",
        "absolute_difference",
        "difference_low",
        "difference_high",
        "relative_change",
        "low",
        "high",
    ):
        assert actual[key] == pytest.approx(expected[key], abs=1e-14)
    assert (
        actual["counts"]["source_trajectory_cells"] == expected["counts"]["source_trajectory_cells"]
    )
    assert actual["counts"]["rows_per_arm"] == 4 * expected["counts"]["rows_per_arm"]
