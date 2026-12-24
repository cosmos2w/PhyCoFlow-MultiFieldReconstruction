"""Selected-method reports preserve complete cohorts, no-ops and matched stopping controls."""

from itertools import product
from pathlib import Path

import pytest
from test_kolmogorov_physics import load_case_module


def selected_fixture(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "cases/kolmogorov"))
    grid = load_case_module("scale_family_run").candidate_grid("full_complex_p0_b1")
    groups = {
        name: None
        for name in ("A", "B", "C", "AB", "AC", "BC", "ABC", "PDE_assisted", "PDE_static")
    }
    groups["B"] = {"candidate": "coherence/B_w0.1", **grid["coherence/B_w0.1"]}
    groups["ABC"] = {"candidate": "coherence/ABC_w0.1", **grid["coherence/ABC_w0.1"]}
    selection = {
        "status": "selected_on_validation_only",
        "groups": groups,
        "seeds": [142, 143, 144],
        "b_definition": "full_complex_p0_b1",
        "best_coherence": groups["B"],
    }
    cells = set(product(range(142, 147), range(2), (1,), (0,)))
    metrics = (
        "normalized_mse",
        "vorticity_relative_l2",
        "common64_vorticity_relative_l2",
        "enstrophy_relative_error",
        "energy_dissipation_absolute_error",
        "vortex_overlap_error_2sigma",
        "vorticity_tail_contribution_relative_l2",
    )
    rows = []
    for seed, trajectory, frame, draw in sorted(cells):
        for label, path in {
            "Base": "Base/best.pt",
            "Data": grid["Data"]["checkpoint"],
            **{name: row["checkpoint"] for name, row in groups.items() if row},
        }.items():
            for stage in ("best.pt",) if label == "Base" else ("best.pt", "last.pt"):
                value = {"Base": 1.2, "Data": 1.0, "B": 0.95, "ABC": 0.98}[label]
                if label == "B" and seed == 146:
                    value = 1.1
                if stage == "last.pt":
                    value *= 1.02 if label == "Data" else 1.03
                rows.append(
                    {
                        "arm": str(Path(path).with_name(stage)),
                        "seed": seed,
                        "trajectory": trajectory,
                        "frame": frame,
                        "draw": draw,
                        "selected_step": 0
                        if label == "B" and seed == 146 and stage == "best.pt"
                        else 200,
                        "control": "identity",
                        **{metric: value for metric in metrics},
                    }
                )
    return rows, selection, cells


def test_selected_summary_keeps_source_cohorts_no_ops_and_matched_final_Data(monkeypatch):
    rows, selection, cells = selected_fixture(monkeypatch)
    module = load_case_module("scale_selected_report")
    result = module.summarize_selected(rows, selection, expected_cells=cells, draws=200)
    assert result["source_seeds"] == [142, 143, 144, 145, 146]
    assert result["source_cohorts"] == {"selection": [142, 143, 144], "additional": [145, 146]}
    assert result["contrasts"]["selected"]["B"]["normalized_mse"][
        "relative_change"
    ] == pytest.approx(-0.02)
    assert result["contrasts"]["final"]["B"]["normalized_mse"]["relative_change"] == pytest.approx(
        0.98 * 1.03 / 1.02 - 1
    )
    assert result["steps"]["selected"]["B"]["146"] == 0
    assert result["focus_sensitivity"]["normalized_mse"]["zero_step_sources"][
        selection["groups"]["B"]["checkpoint"]
    ] == [146]
    assert result["withheld_groups"] == ["A", "C", "AB", "AC", "BC", "PDE_assisted", "PDE_static"]
    assert result["fresh_confirmation_evaluated"] is False
    with pytest.raises(ValueError, match="every expected cell"):
        module.summarize_selected(rows[:-1], selection, expected_cells=cells, draws=200)


def test_selected_report_renders_labeled_engineering_figures_and_preserves_existing_output(
    tmp_path, monkeypatch
):
    import json

    rows, selection, cells = selected_fixture(monkeypatch)
    module = load_case_module("scale_selected_report")
    summary = module.summarize_selected(rows, selection, expected_cells=cells, draws=200)
    module.render_selected_report(summary, selection, tmp_path / "paper", engineering_only=True)
    output = tmp_path / "paper"
    assert (output / "manuscript.pdf").read_bytes().startswith(b"%PDF-")
    text = (output / "manuscript.md").read_text()
    assert "Engineering fixture" in text and "not fresh confirmation" in text
    report = json.loads((output / "report.json").read_text())
    assert report["engineering_only"] is True and report["scientific_goal_complete"] is False
    assert report["steps"]["selected"]["B"]["146"] == 0
    assert all(
        (output / f"{name}.png").exists()
        for name in (
            "selected_physics",
            "stopping_sensitivity",
            "source_effects",
            "focus_sensitivity",
        )
    )
    with pytest.raises(FileExistsError):
        module.render_selected_report(summary, selection, output, engineering_only=True)


def test_selected_collector_requires_verified_development_selection_before_output(
    tmp_path, monkeypatch
):
    import json

    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "cases/kolmogorov"))
    selection_path = tmp_path / "selection.json"
    selection_path.write_text(
        json.dumps({"selection": {"status": "incomplete"}, "fresh_confirmation_evaluated": False})
    )
    module = load_case_module("scale_selected_run")
    with pytest.raises(ValueError, match="development"):
        module.run_selected_report([tmp_path / "missing"], selection_path, tmp_path / "report")
    assert not (tmp_path / "report").exists()


def test_report_retains_absolute_effects_when_relative_error_is_undefined(tmp_path, monkeypatch):
    rows, selection, cells = selected_fixture(monkeypatch)
    module = load_case_module("scale_selected_report")
    for row in rows:
        if "/Data/" in row["arm"]:
            row["enstrophy_relative_error"] = 0.0
    summary = module.summarize_selected(rows, selection, expected_cells=cells, draws=200)
    effect = summary["contrasts"]["selected"]["B"]["enstrophy_relative_error"]
    assert effect["relative_change"] is effect["low"] is effect["high"] is None
    assert effect["absolute_difference"] == pytest.approx(0.98)
    module.render_selected_report(summary, selection, tmp_path / "undefined", engineering_only=True)
    assert (tmp_path / "undefined/manuscript.pdf").exists()
