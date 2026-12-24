"""Family evidence is accepted only with matching operators and complete sampling."""

import json
from copy import deepcopy

import pytest
from test_kolmogorov_family_posttrain import tiny_experiment
from test_kolmogorov_physics import load_case_module


def test_verified_validation_reader_accepts_real_base_metrics_and_rejects_stale_operator(
    tmp_path, monkeypatch
):
    exp, _, _ = tiny_experiment(tmp_path, monkeypatch)
    evaluator = load_case_module("scale_evaluate")
    generated = evaluator.evaluate(exp.output, ["Base/best.pt"], cpu_storage=True)
    read = load_case_module("scale_family_report").verified_validation_rows
    rows, provenance, cells = read([exp.output], ["Base/best.pt"])
    assert rows == generated
    assert len(cells) == len(rows) == 2
    assert len(provenance) == 1
    assert provenance[0]["evaluation_sha256"]
    cache = next((exp.output / "static_evaluation").glob("*.json"))
    payload = json.loads(cache.read_text())
    payload["identity"]["source_hash"] = "not-the-evaluated-operator"
    cache.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="identity"):
        read([exp.output], ["Base/best.pt"])


def test_validation_reader_checks_real_child_steps_finite_metrics_and_complete_samples(
    tmp_path, monkeypatch
):
    exp, canonical, _ = tiny_experiment(tmp_path, monkeypatch)
    canonical.write_json(tmp_path / "dns_audit.json", {"vorticity_train_rms": 1.0})
    load_case_module("scale_family_run").run_suite(
        exp.output,
        "full_complex_p0_b1",
        candidates=["Data"],
        cpu_storage=True,
        evaluate_validation=True,
    )
    names = ["post_family_v1/coherence/Data/best.pt", "post_family_v1/coherence/Data/last.pt"]
    read = load_case_module("scale_family_report").verified_validation_rows
    rows, provenance, cells = read([exp.output], names)
    assert len(rows) == 2 * len(cells)
    assert len(provenance) == 2
    cache = next((exp.output / "static_evaluation").glob("*last.pt*.json"))
    original = json.loads(cache.read_text())
    for key, value in (
        ("selected_step", 999),
        ("normalized_mse", float("nan")),
        ("trajectory", 999),
    ):
        corrupted = deepcopy(original)
        corrupted["rows"][0][key] = value
        cache.write_text(json.dumps(corrupted))
        with pytest.raises(ValueError):
            read([exp.output], names)
    cache.write_text(json.dumps(original))
    complete = exp.output / "post_family_v1/coherence/Data/complete.json"
    record = json.loads(complete.read_text())
    record["post_hash"] = "changed-protocol"
    complete.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="protocol"):
        read([exp.output], names)


def test_family_selection_requires_full_real_matrix_and_freezes_exact_evidence(
    tmp_path, monkeypatch
):
    exp, canonical, _ = tiny_experiment(tmp_path, monkeypatch)
    canonical.write_json(tmp_path / "dns_audit.json", {"vorticity_train_rms": 1.0})
    runner = load_case_module("scale_family_run")
    runner.run_suite(
        exp.output,
        "full_complex_p0_b1",
        candidates=["Data"],
        cpu_storage=True,
        evaluate_validation=True,
    )
    load_case_module("scale_evaluate").evaluate(exp.output, ["Base/best.pt"], cpu_storage=True)
    freeze = load_case_module("scale_family_report").freeze_validation_selection
    output = tmp_path / "report"
    with pytest.raises((ValueError, FileNotFoundError)):
        freeze([exp.output], output, "full_complex_p0_b1")
    assert not (output / "selection.json").exists()
    runner.run_suite(exp.output, "full_complex_p0_b1", cpu_storage=True, evaluate_validation=True)
    result = freeze([exp.output], output, "full_complex_p0_b1")
    assert set(result["selection"]["groups"]) == {
        "A",
        "B",
        "C",
        "AB",
        "AC",
        "BC",
        "ABC",
        "PDE_assisted",
        "PDE_static",
    }
    assert result["scientific_goal_complete"] is False
    assert len(result["provenance"]) == 129
    assert freeze([exp.output], output, "full_complex_p0_b1") == result
    deletion = load_case_module("scale_family_deletion")
    first = deletion.run_deletions(
        exp.output, output / "selection.json", max_updates=1, cpu_storage=True
    )
    assert first["A"]["complete"] is False
    deleted = deletion.run_deletions(
        exp.output, output / "selection.json", cpu_storage=True, evaluate_validation=True
    )
    assert set(deleted) == {"A", "B", "C", "AB", "AC", "BC"}
    assert all(row["steps"] == 2 for row in deleted.values())
    plan = json.loads((exp.output / "post_family_deletion_v1/manifest.json").read_text())
    assert plan["selection_sha256"] == canonical.file_sha256(output / "selection.json")
    assert plan["abc_candidate"] == result["selection"]["groups"]["ABC"]["candidate"]
    evaluations = json.loads((exp.output / "post_family_deletion_v1/validation.json").read_text())
    assert len(evaluations["rows"]) == 34  # six best/final deletions plus ABC/Data and Base
    assert evaluations["fresh_confirmation_evaluated"] is False
    ensemble = load_case_module("scale_ensemble_run")
    engineering = {"optimizer_batch_size": 8, "ensemble_sizes": [4, 8]}
    with pytest.raises(ValueError, match="three-source"):
        ensemble.run_ensemble_suite(exp.output, output / "selection.json", cpu_storage=True)
    first = ensemble.run_ensemble_suite(
        exp.output,
        output / "selection.json",
        max_updates=1,
        cpu_storage=True,
        engineering_design=engineering,
    )
    assert first["Data"]["complete"] is False and first["Data"]["examples_seen"] == 8
    grouped = ensemble.run_ensemble_suite(
        exp.output,
        output / "selection.json",
        cpu_storage=True,
        evaluate_validation=True,
        engineering_design=engineering,
    )
    choices = {
        name: result["selection"]["groups"][name]
        for name in ("B", "ABC")
        if result["selection"]["groups"][name] is not None
    }
    assert set(grouped) == {"Data"} | {f"{name}_g{size}" for name in choices for size in (4, 8)}
    assert all(row["steps"] == 2 and row["examples_seen"] == 16 for row in grouped.values())
    ensemble_dir = exp.output / "post_ensemble_engineering_run_v1"
    plan = json.loads((ensemble_dir / "manifest.json").read_text())
    assert plan["selection_sha256"] == canonical.file_sha256(output / "selection.json")
    assert plan["engineering_only"] is True
    assert plan["weights"] == {"Data": 0, **{name: row["weight"] for name, row in choices.items()}}
    evals = json.loads((ensemble_dir / "validation.json").read_text())
    assert len(evals["rows"]) == 2 * len(evals["checkpoints"])
    assert evals["fresh_confirmation_evaluated"] is False and evals["engineering_only"] is True
    assert all(
        {
            "vortex_overlap_error_2sigma",
            "vorticity_tail_contribution_relative_l2",
            "enstrophy_relative_error",
            "energy_dissipation_absolute_error",
        }
        <= row.keys()
        for row in evals["rows"]
    )
    assert all(row["observation_rms_model_units"] == 0 for row in evals["rows"])
    ensemble_report = load_case_module("scale_ensemble_report")
    ensemble_rows, ensemble_design, ensemble_cells, ensemble_evidence = (
        ensemble_report.collect_ensemble_rows(
            [exp.output], output / "selection.json", engineering_only=True
        )
    )
    assert len(ensemble_rows) == 34 and len(ensemble_cells) == 2
    assert ensemble_design["optimizer_batch_size"] == 8 and ensemble_design["ensemble_sizes"] == [
        4,
        8,
    ]
    assert ensemble_evidence["fresh_confirmation_evaluated"] is False
    selected_report = load_case_module("scale_selected_run")
    selected_output = tmp_path / "selected_paper"
    report = selected_report.run_selected_report(
        [exp.output],
        output / "selection.json",
        selected_output,
        evaluate_validation=True,
        cpu_storage=True,
        engineering_only=True,
    )
    assert report["source_seeds"] == [exp.cfg["seed"]] and report["rows_per_checkpoint"] == 2
    assert len(report["metrics"]) == 61
    verified = json.loads((selected_output / "verified_evidence.json").read_text())
    assert verified["selection_sha256"] == canonical.file_sha256(output / "selection.json")
    assert (
        verified["engineering_only"] is True and verified["fresh_confirmation_evaluated"] is False
    )
    assert (selected_output / "manuscript.pdf").read_bytes().startswith(b"%PDF-")
    deletion_report = load_case_module("scale_deletion_report")
    deletion_rows, deletion_names, deletion_cells, deletion_evidence = (
        deletion_report.collect_deletion_rows(
            [exp.output], output / "selection.json", engineering_only=True
        )
    )
    assert len(deletion_rows) == 34 and len(deletion_cells) == 2
    assert set(deletion_names) == {"Base", "Data", "ABC", "A", "B", "C", "AB", "AC", "BC"}
    assert deletion_evidence["fresh_confirmation_evaluated"] is False
    calibration_path = exp.output / "post_family_deletion_v1/calibration.json"
    original_calibration = calibration_path.read_text()
    altered = json.loads(original_calibration)
    altered["scales"]["B"] *= 2
    calibration_path.write_text(json.dumps(altered))
    with pytest.raises(ValueError, match="calibration"):
        deletion_report.collect_deletion_rows(
            [exp.output], output / "selection.json", engineering_only=True
        )
    calibration_path.write_text(original_calibration)
    history_path = ensemble_dir / "group8/Data/history.json"
    original_history = history_path.read_text()
    corrupted = json.loads(original_history)
    corrupted[0]["examples_seen"] += 1
    history_path.write_text(json.dumps(corrupted))
    with pytest.raises(ValueError, match="exposure"):
        ensemble_report.collect_ensemble_rows(
            [exp.output], output / "selection.json", engineering_only=True
        )
    with pytest.raises(ValueError, match="exposure"):
        ensemble.run_ensemble_suite(
            exp.output, output / "selection.json", cpu_storage=True, engineering_design=engineering
        )
    history_path.write_text(original_history)
    saved = json.loads((output / "selection.json").read_text())
    saved["selection"]["best_single"] = None
    (output / "selection.json").write_text(json.dumps(saved))
    with pytest.raises(ValueError, match="frozen"):
        freeze([exp.output], output, "full_complex_p0_b1")
