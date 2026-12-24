"""Fixed-coefficient diagnostics retain every deletion and matched stopping controls."""

from itertools import product
from pathlib import Path

import pytest
from test_kolmogorov_physics import load_case_module


def deletion_fixture(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "cases/kolmogorov"))
    names = {
        name: f"fixture/{name}/best.pt" for name in ("Data", "ABC", "A", "B", "C", "AB", "AC", "BC")
    }
    names["Base"] = "Base/best.pt"
    cells = set(product(range(142, 147), range(2), (1,), (0,)))
    rows = []
    metrics = (
        "normalized_mse",
        "vorticity_relative_l2",
        "enstrophy_relative_error",
        "energy_dissipation_absolute_error",
        "common64_vorticity_relative_l2",
    )
    for seed, trajectory, frame, draw in sorted(cells):
        for label, path in names.items():
            for stage in ("best.pt",) if label == "Base" else ("best.pt", "last.pt"):
                value = {"ABC": 0.9, "AB": 0.95, "AC": 1.05, "BC": 1.1}.get(label, 1.0)
                if stage == "best.pt" and label == "ABC":
                    value = 1.0
                rows.append(
                    {
                        "arm": str(Path(path).with_name(stage)),
                        "seed": seed,
                        "trajectory": trajectory,
                        "frame": frame,
                        "draw": draw,
                        "selected_step": 0
                        if label == "ABC" and stage == "best.pt" and seed == 146
                        else 200,
                        "native_grid": 256,
                        **dict.fromkeys(metrics, value),
                    }
                )
    return rows, names, cells


def test_deletion_summary_uses_final_ABC_and_retains_selected_no_op(monkeypatch):
    rows, names, cells = deletion_fixture(monkeypatch)
    report = load_case_module("scale_deletion_report").summarize_deletions(
        rows,
        names,
        expected_cells=cells,
        selection_seeds=[142, 143, 144],
        final_step=200,
        draws=100,
    )
    assert report["primary_checkpoint"] == "last.pt"
    assert set(report["contrasts"]["final"]) == {"Data", "Base", "A", "B", "C", "AB", "AC", "BC"}
    assert report["contrasts"]["final"]["AB"]["normalized_mse"]["relative_change"] == pytest.approx(
        0.9 / 0.95 - 1
    )
    assert report["contrasts"]["selected"]["AB"]["normalized_mse"][
        "relative_change"
    ] == pytest.approx(1 / 0.95 - 1)
    assert report["removed_families"] == {"A": "BC", "B": "AC", "C": "AB"}
    assert report["steps"]["selected"]["ABC"]["146"] == 0
    assert report["source_cohorts"] == {"selection": [142, 143, 144], "additional": [145, 146]}
    assert report["necessity_claim_established"] is False
    with pytest.raises(ValueError, match="every expected cell"):
        load_case_module("scale_deletion_report").summarize_deletions(
            rows[:-1],
            names,
            expected_cells=cells,
            selection_seeds=[142, 143, 144],
            final_step=200,
            draws=100,
        )


def test_deletion_paper_labels_engineering_and_exports_every_metric(monkeypatch, tmp_path):
    import json

    rows, names, cells = deletion_fixture(monkeypatch)
    module = load_case_module("scale_deletion_report")
    summary = module.summarize_deletions(
        rows,
        names,
        expected_cells=cells,
        selection_seeds=[142, 143, 144],
        final_step=200,
        draws=100,
    )
    module.render_deletion_report(
        summary, tmp_path / "paper", abc_weight=0.1, engineering_only=True
    )
    output = tmp_path / "paper"
    assert (output / "manuscript.pdf").read_bytes().startswith(b"%PDF-")
    prose = (output / "manuscript.md").read_text()
    assert "Engineering fixture" in prose and "not a necessity claim" in prose
    saved = json.loads((output / "report.json").read_text())
    assert saved["engineering_only"] and saved["abc_weight"] == 0.1
    assert "common64_vorticity_relative_l2" in (output / "all_metrics.csv").read_text()
    assert all(
        (output / (name + ".png")).exists()
        for name in ("final_deletions", "deletion_stopping", "removal_sources")
    )
    with pytest.raises(FileExistsError):
        module.render_deletion_report(summary, output, abc_weight=0.1, engineering_only=True)


def test_deletion_summary_rejects_mixed_final_budget_and_keeps_zero_reference(monkeypatch):
    rows, names, cells = deletion_fixture(monkeypatch)
    module = load_case_module("scale_deletion_report")
    final_ab = str(Path(names["AB"]).with_name("last.pt"))
    for row in rows:
        if row["arm"] == final_ab:
            row["enstrophy_relative_error"] = 0.0
    summary = module.summarize_deletions(
        rows,
        names,
        expected_cells=cells,
        selection_seeds=[142, 143, 144],
        final_step=200,
        draws=100,
    )
    effect = summary["contrasts"]["final"]["AB"]["enstrophy_relative_error"]
    assert effect["relative_change"] is None and effect["high"] is None
    assert effect["absolute_difference"] == pytest.approx(0.9)
    for row in rows:
        if row["arm"] == final_ab:
            row["selected_step"] = 150
    with pytest.raises(ValueError, match="fixed final step"):
        module.summarize_deletions(
            rows,
            names,
            expected_cells=cells,
            selection_seeds=[142, 143, 144],
            final_step=200,
            draws=100,
        )
