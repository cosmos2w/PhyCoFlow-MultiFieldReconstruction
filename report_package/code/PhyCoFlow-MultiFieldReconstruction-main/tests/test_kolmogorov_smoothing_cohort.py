"""Cohort smoothing comparisons require complete paired cells, not pooled fragments."""

import json
from copy import deepcopy

import pytest
from test_kolmogorov_family_posttrain import tiny_experiment
from test_kolmogorov_physics import load_case_module


def two_sources(tmp_path, monkeypatch):
    exp, canonical, _ = tiny_experiment(tmp_path, monkeypatch)
    canonical.write_json(tmp_path / "dns_audit.json", {"vorticity_train_rms": 1.0})
    second = load_case_module("scale_experiment").ScaleExperiment(
        {**exp.cfg, "seed": exp.cfg["seed"] + 1}, exp.data, tmp_path / "second"
    )
    (second.output / "Base").mkdir()
    canonical.save_checkpoint(
        second.output / "Base/best.pt",
        second.make_model(),
        step=1,
        config_hash=second.config_hash,
    )
    canonical.write_json(second.output / "Base/complete.json", {"fixture": True})
    return [exp, second], canonical


def test_cohort_reader_accepts_real_paired_controls_from_two_source_models(tmp_path, monkeypatch):
    experiments, _ = two_sources(tmp_path, monkeypatch)
    evaluator = load_case_module("scale_structure_evaluate")
    expected = []
    for exp in experiments:
        expected.extend(evaluator.evaluate_controls(exp.output, ["Base/best.pt"], smoothing=True))
    reader = load_case_module("scale_smoothing_cohort").verified_structure_rows
    rows, provenance, cells = reader([e.output for e in experiments], {"Base/best.pt": True})
    assert rows == expected
    assert len(rows) == 12 and len(cells) == 4
    assert {r["seed"] for r in rows} == {142, 143}
    assert len(provenance) == 2
    assert all(p["audit_sha256"] and p["evaluation_sha256"] for p in provenance)
    assert all(p["reference_grid"] == 16 and p["reynolds"] == 40 for p in provenance)
    assert {r["control"] for r in rows} == {"identity", "lp8_free", "lp8_clamped"}
    for record in provenance:
        saved = json.loads((experiments[0].output.parent / record["evaluation"]).read_text())
        assert saved["identity"]["checkpoint_hash"] == record["checkpoint_sha256"]


def test_cohort_reader_rejects_partial_metrics_and_changed_reference_targets(tmp_path, monkeypatch):
    experiments, _ = two_sources(tmp_path, monkeypatch)
    for exp in experiments:
        load_case_module("scale_structure_evaluate").evaluate_controls(exp.output, ["Base/best.pt"])
    reader = load_case_module("scale_smoothing_cohort").verified_structure_rows
    runs = [e.output for e in experiments]
    cache = next((runs[0] / "structure_evaluation").glob("*.json"))
    original = json.loads(cache.read_text())
    for kind in ("missing_row", "missing_metric", "nan", "step", "source", "reference"):
        changed = deepcopy(original)
        if kind == "missing_row":
            changed["rows"].pop()
        elif kind == "missing_metric":
            changed["rows"][0].pop("energy_dissipation_absolute_error")
        elif kind == "nan":
            changed["rows"][0]["vorticity_relative_l2"] = float("nan")
        elif kind == "step":
            changed["rows"][0]["selected_step"] = 999
        elif kind == "source":
            changed["identity"]["source_files"] = {}
        else:
            changed["rows"][0]["reference_vorticity_tail_fraction"] += 0.1
        cache.write_text(json.dumps(changed))
        with pytest.raises(ValueError):
            reader(runs, {"Base/best.pt": True})
    cache.write_text(json.dumps(original))
    with pytest.raises(ValueError, match="distinct"):
        reader([runs[0], runs[0]], {"Base/best.pt": True})


def test_cohort_report_generates_figures_and_paired_effects_without_claiming_confirmation(
    tmp_path, monkeypatch
):
    experiments, _ = two_sources(tmp_path, monkeypatch)
    data_arm = "smoothing_fixture/Data/best.pt"
    b_arm = "smoothing_fixture/B_w0.1/best.pt"
    for exp in experiments:
        post = load_case_module("scale_family").FamilyExperiment(
            exp,
            {
                "steps": 2,
                "validate_every": 1,
                "lr": 1e-5,
                "calibration_batches": 1,
                "coherence_grid": 8,
                "vorticity_scale": 1.0,
            },
            regime="coherence",
            profile="smoothing_fixture",
            factors={"support": "full", "coherence": "complex", "power": False, "bands": True},
        )
        post.train_child("Data", 0)
        post.train_child("B", 0.1)
        evaluate = load_case_module("scale_structure_evaluate").evaluate_controls
        evaluate(exp.output, ["Base/best.pt", data_arm], smoothing=True)
        evaluate(exp.output, [b_arm], smoothing=False)
    module = load_case_module("scale_smoothing_cohort")
    output = tmp_path / "report"
    result = module.build_cohort_report(
        [exp.output for exp in experiments],
        output,
        data_arm=data_arm,
        trained={"B_relF_v1 (GN)": b_arm},
    )
    assert result["source_seeds"] == [142, 143]
    assert result["cells_per_method"] == 4
    assert result["fresh_confirmation_evaluated"] is False
    assert (output / "manuscript.pdf").read_bytes().startswith(b"%PDF")
    prose = (output / "manuscript.md").read_text()
    assert "142, 143" in prose and "not fresh-test confirmation" in prose
    assert len((output / "validation_rows.csv").read_text().splitlines()) == 29
    assert (output / "cohort_error_tradeoffs.pdf").exists()
    assert (output / "selected_B_contrasts.pdf").exists()
    comparisons = json.loads((output / "comparisons.json").read_text())
    summary = json.loads((output / "summary.json").read_text())
    metric = "vorticity_relative_l2"
    expected = summary[metric][b_arm + "::identity"] / summary[metric][data_arm + "::identity"] - 1
    assert comparisons["B_relF_v1 (GN)"]["Data"][metric]["relative_change"] == pytest.approx(
        expected
    )
