"""Grouping effects must use the exposure-matched Data control, not old anchors."""

from itertools import product
from pathlib import Path

import pytest
from test_kolmogorov_physics import load_case_module


def ensemble_fixture(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "cases/kolmogorov"))
    children = {
        "Data": {"arm": "Data", "ensemble_size": 16, "checkpoint": "ensemble/group16/Data/best.pt"}
    }
    for arm in ("B", "ABC"):
        for size in (4, 8, 16):
            children[f"{arm}_g{size}"] = {
                "arm": arm,
                "ensemble_size": size,
                "checkpoint": f"ensemble/group{size}/{arm}/best.pt",
            }
    anchors = {
        "Base": "Base/best.pt",
        "MainData": "main/Data/best.pt",
        "MainB": "main/B/best.pt",
        "MainABC": "main/ABC/best.pt",
    }
    design = {
        "children": children,
        "anchors": anchors,
        "steps": 200,
        "optimizer_batch_size": 16,
        "ensemble_sizes": [4, 8, 16],
        "main_optimizer_batch_size": 4,
        "weights": {"Data": 0, "B": 0.1, "ABC": 0.1},
    }
    cells = set(product(range(142, 147), range(2), (1,), (0,)))
    metrics = (
        "normalized_mse",
        "vorticity_relative_l2",
        "enstrophy_relative_error",
        "energy_dissipation_absolute_error",
        "common64_vorticity_relative_l2",
        "vortex_overlap_error_2sigma",
        "vorticity_tail_contribution_relative_l2",
    )
    values = {
        "Base": 1.2,
        "MainData": 0.5,
        "MainB": 0.6,
        "MainABC": 0.65,
        "Data": 1.0,
        "B_g4": 0.9,
        "B_g8": 0.8,
        "B_g16": 0.7,
        "ABC_g4": 0.95,
        "ABC_g8": 0.85,
        "ABC_g16": 0.75,
    }
    rows = []
    for seed, trajectory, frame, draw in sorted(cells):
        for label, path in {**anchors, **{k: v["checkpoint"] for k, v in children.items()}}.items():
            for which in ("best.pt",) if label == "Base" else ("best.pt", "last.pt"):
                value = values[label] * (
                    1
                    if which == "last.pt" or label == "Base"
                    else 0.95
                    if label == "Data"
                    else 0.98
                )
                step = 1500 if label == "Base" else 200
                if label == "B_g4" and seed == 146 and which == "best.pt":
                    value, step = 1.2, 0
                rows.append(
                    {
                        "arm": str(Path(path).with_name(which)),
                        "seed": seed,
                        "trajectory": trajectory,
                        "frame": frame,
                        "draw": draw,
                        "selected_step": step,
                        "control": "identity",
                        **dict.fromkeys(metrics, value),
                    }
                )
    return rows, design, cells


def test_ensemble_summary_matches_exposure_and_retains_every_group(monkeypatch):
    rows, design, cells = ensemble_fixture(monkeypatch)
    module = load_case_module("scale_ensemble_report")
    result = module.summarize_ensemble(
        rows, design, expected_cells=cells, selection_seeds=[142, 143, 144], draws=100
    )
    assert result["contrasts"]["final"]["B_g4"]["normalized_mse"][
        "relative_change"
    ] == pytest.approx(-0.1)
    assert result["grouping_contrasts"]["B"]["8_vs_4"]["normalized_mse"][
        "relative_change"
    ] == pytest.approx(0.8 / 0.9 - 1)
    assert result["grouping_contrasts"]["B"]["16_vs_4"]["normalized_mse"][
        "relative_change"
    ] == pytest.approx(0.7 / 0.9 - 1)
    assert set(result["contrasts"]["final"]) == {
        f"{arm}_g{size}" for arm in ("B", "ABC") for size in (4, 8, 16)
    }
    assert result["examples_per_sensitivity_child"] == 3200
    assert result["examples_per_main_child"] == 800
    assert result["steps"]["selected"]["B_g4"]["146"] == 0
    assert result["source_cohorts"] == {"selection": [142, 143, 144], "additional": [145, 146]}
    assert (
        result["fresh_confirmation_evaluated"] is False and result["selected_replacement"] is None
    )
    with pytest.raises(ValueError, match="every expected cell"):
        module.summarize_ensemble(
            rows[:-1], design, expected_cells=cells, selection_seeds=[142, 143, 144], draws=100
        )


def test_ensemble_report_labels_unmatched_context_and_preserves_output(monkeypatch, tmp_path):
    import json

    rows, design, cells = ensemble_fixture(monkeypatch)
    module = load_case_module("scale_ensemble_report")
    summary = module.summarize_ensemble(
        rows, design, expected_cells=cells, selection_seeds=[142, 143, 144], draws=100
    )
    module.render_ensemble_report(summary, tmp_path / "paper", engineering_only=True)
    output = tmp_path / "paper"
    assert (output / "manuscript.pdf").read_bytes().startswith(b"%PDF-")
    prose = (output / "manuscript.md").read_text()
    assert (
        "Engineering fixture" in prose
        and "unmatched context" in prose
        and "not fresh confirmation" in prose
    )
    record = json.loads((output / "report.json").read_text())
    assert record["engineering_only"] and record["selected_replacement"] is None
    assert all(
        (output / (name + ".png")).exists()
        for name in ("matched_physics", "grouping_effects", "grouping_sources")
    )
    assert "vorticity_tail_contribution_relative_l2" in (output / "all_metrics.csv").read_text()
    with pytest.raises(FileExistsError):
        module.render_ensemble_report(summary, output, engineering_only=True)


def test_ensemble_summary_preserves_undefined_ratios_and_rejects_mixed_final_steps(monkeypatch):
    rows, design, cells = ensemble_fixture(monkeypatch)
    module = load_case_module("scale_ensemble_report")
    final_data = str(Path(design["children"]["Data"]["checkpoint"]).with_name("last.pt"))
    for row in rows:
        if row["arm"] == final_data:
            row["enstrophy_relative_error"] = 0.0
    result = module.summarize_ensemble(
        rows, design, expected_cells=cells, selection_seeds=[142, 143, 144], draws=100
    )
    effect = result["contrasts"]["final"]["B_g4"]["enstrophy_relative_error"]
    assert effect["relative_change"] is None and effect["high"] is None
    assert effect["absolute_difference"] == pytest.approx(0.9)
    for row in rows:
        if row["arm"] == final_data:
            row["selected_step"] = 150
    with pytest.raises(ValueError, match="matched update counts"):
        module.summarize_ensemble(
            rows, design, expected_cells=cells, selection_seeds=[142, 143, 144], draws=100
        )
