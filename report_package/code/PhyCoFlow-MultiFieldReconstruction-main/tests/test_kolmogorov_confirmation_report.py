"""Confirmation presentation preserves authenticated numerical decisions and every comparison."""

from pathlib import Path

import pytest
from test_kolmogorov_confirmation_decisions import ARMS, METRICS, gate_fixture
from test_kolmogorov_physics import load_case_module


def report_fixture(tmp_path, monkeypatch, *, no_op=False, zero_integral=False):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "cases/kolmogorov"))
    rows, cells = gate_fixture()
    for row in rows:
        if no_op and row["arm"] == "B":
            row["selected_step"] = 0
        if zero_integral and row["arm"] == "Data":
            row["enstrophy_relative_error"] = 0.0
    canonical = load_case_module("canonical_benchmark")
    stats = load_case_module("confirmation_statistics")
    decisions = load_case_module("confirmation_decisions").assess_confirmation(
        rows, arms=ARMS, expected_cells=cells, integral_margin=0.1, draws=100
    )
    labels = list(dict.fromkeys(ARMS.values()))
    contrasts = {
        label: {
            metric: stats.paired_effect(
                rows, label, "Data", metric, expected_cells=cells, draws=100
            )
            for metric in METRICS
        }
        for label in labels
        if label != "Data"
    }
    cohorts = {"selection": [142, 143, 144], "additional": [145, 146]}
    result = {
        "status": "completed_locked_numerical_analysis",
        "engineering_only": True,
        "main_confirmation_evaluated": False,
        "scientific_goal_complete": False,
        "dataset": "confirmation",
        "condition": "canonical",
        "decisions": decisions,
        "source_seeds": list(range(142, 147)),
        "source_cohorts": cohorts,
        "expected_cells": sorted(cells),
        "metrics": list(METRICS),
        "arms": ARMS,
        "checkpoint_stages": {
            "selected": {label: label for label in labels},
            "final": {label: label for label in labels},
        },
        "contrasts": {"selected": contrasts, "final": contrasts},
        "source_sensitivity": {
            metric: stats.paired_sensitivity(
                rows, "B", "Data", metric, expected_cells=cells, source_cohorts=cohorts, draws=100
            )
            for metric in METRICS
        },
        "means": {
            metric: load_case_module("analyze_canonical").aggregate(rows, metric)
            for metric in METRICS
        },
        "selected_steps": {
            label: {str(seed): [0 if no_op and label == "B" else 150] for seed in range(142, 147)}
            for label in labels
        },
        "bootstrap_draws": 100,
        "bootstrap_seed": 202709,
        "lock_sha256": "engineering_fixture",
        "interpretation": "Engineering fixture only; not fresh scientific evidence",
    }
    path = tmp_path / "analysis.json"
    canonical.write_json(path, result)
    return path, canonical.file_sha256(path)


def test_report_renders_engineering_gates_and_sensitivities_without_changing_analysis(
    tmp_path, monkeypatch
):
    path, digest = report_fixture(tmp_path, monkeypatch)
    module = load_case_module("confirmation_report")
    before = path.read_bytes()
    output = tmp_path / "paper"
    module.render_confirmation_report(path, output, analysis_sha256=digest)
    assert (output / "manuscript.pdf").read_bytes().startswith(b"%PDF-")
    text = (output / "manuscript.md").read_text()
    assert "Engineering fixture" in text and "not fresh scientific evidence" in text
    assert all(name in text for name in ("usefulness", "pde_comparability", "abc_increment"))
    assert all(
        (output / f"{name}.png").exists()
        for name in (
            "ordered_checks",
            "selected_physics",
            "stopping_sensitivity",
            "source_sensitivity",
        )
    )
    assert path.read_bytes() == before and (output / "analysis.json").read_bytes() == before
    with pytest.raises(FileExistsError):
        module.render_confirmation_report(path, output, analysis_sha256=digest)


def test_report_preserves_blocked_later_gates_and_undefined_ratios(tmp_path, monkeypatch):
    path, digest = report_fixture(tmp_path, monkeypatch, no_op=True, zero_integral=True)
    module = load_case_module("confirmation_report")
    module.render_confirmation_report(path, tmp_path / "paper", analysis_sha256=digest)
    text = (tmp_path / "paper/manuscript.md").read_text()
    assert "pde_comparability: NOT PASSED" in text and "abc_increment: NOT PASSED" in text
    assert "undefined ratio; difference" in text


def test_report_rejects_changed_input_before_creating_output(tmp_path, monkeypatch):
    path, digest = report_fixture(tmp_path, monkeypatch)
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="checksum"):
        load_case_module("confirmation_report").render_confirmation_report(
            path, tmp_path / "forbidden", analysis_sha256=digest
        )
    assert not (tmp_path / "forbidden").exists()
