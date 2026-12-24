"""Candidate selection uses the full validation panel, fidelity guardrail and fixed ties."""

from itertools import product
from pathlib import Path

import pytest
from test_kolmogorov_physics import load_case_module


def selection_panel(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "cases/kolmogorov"))
    grid = load_case_module("scale_family_run").candidate_grid("full_complex_p0_b0")
    cells = set(product((142, 143, 144), (128, 129), (1, 30), (0, 1)))
    rows = []
    for candidate, config in grid.items():
        mse, vort = 1.0, 1.0
        if config["arm"] == "A":
            vort = 0.8
        if candidate == "coherence/B_w0.1":
            mse, vort = 1.04, 0.7
        if candidate == "coherence/B_w1":
            mse, vort = 1.06, 0.5
        if config["arm"] == "C":
            mse = 1.07
        if candidate == "static_balanced_equal/PDE_w0.1":
            mse, vort = 1.049, 0.6
        for seed, trajectory, frame, draw in cells:
            rows.append(
                {
                    "arm": config["checkpoint"],
                    "seed": seed,
                    "trajectory": trajectory,
                    "frame": frame,
                    "draw": draw,
                    "normalized_mse": mse,
                    "vorticity_relative_l2": vort,
                    "selected_step": 0
                    if candidate == "coherence/BC_w0.01" and seed == 143
                    else 150,
                }
            )
    return rows, cells


def test_validation_selection_applies_guardrail_lower_weight_tie_and_records_noops(monkeypatch):
    rows, cells = selection_panel(monkeypatch)
    selection = load_case_module("scale_family_selection").select_validation_candidates(
        rows, "full_complex_p0_b0", cells
    )
    assert selection["groups"]["B"]["candidate"] == "coherence/B_w0.1"
    assert selection["groups"]["A"]["candidate"] == "coherence/A_w0.01"
    assert selection["groups"]["C"] is None
    assert selection["groups"]["PDE_static"]["candidate"] == "static_balanced_equal/PDE_w0.1"
    assert selection["groups"]["BC"]["no_op_seeds"] == [143]
    assert selection["best_single"]["candidate"] == "coherence/B_w0.1"
    assert selection["best_coherence"]["candidate"] == "coherence/B_w0.1"
    assert selection["status"] == "selected_on_validation_only"


def test_selection_rejects_incomplete_duplicate_nonfinite_or_mixed_checkpoint_panels(monkeypatch):
    rows, cells = selection_panel(monkeypatch)
    select = load_case_module("scale_family_selection").select_validation_candidates
    bad_metric = [dict(r) for r in rows]
    bad_metric[0]["normalized_mse"] = float("nan")
    bad_step = [dict(r) for r in rows]
    next(r for r in bad_step if r["arm"].endswith("/C_w0.01/best.pt"))["selected_step"] = 50
    for invalid in (rows[:-1], rows + [rows[0]], bad_metric, bad_step):
        with pytest.raises(ValueError):
            select(invalid, "full_complex_p0_b0", cells)
    missing = next(iter(cells))
    partial = [r for r in rows if (r["seed"], r["trajectory"], r["frame"], r["draw"]) != missing]
    with pytest.raises(ValueError, match="crossed"):
        select(partial, "full_complex_p0_b0", cells - {missing})
