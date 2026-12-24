"""The cohort runner binds analysis code before opening model outcomes."""

import json
import shutil
from pathlib import Path

import pytest
from test_kolmogorov_heldout_evaluate import heldout_fixture
from test_kolmogorov_physics import load_case_module


def bound_fixture(tmp_path, monkeypatch):
    exp, evaluator, path, lock, canonical = heldout_fixture(tmp_path, monkeypatch)
    module = load_case_module("confirmation_run")
    analysis_path = Path(lock["analysis"]["path"])
    analysis = json.loads(analysis_path.read_text())
    approval_path = tmp_path / "approval.json"
    canonical.write_json(
        approval_path,
        {
            "status": "user_approved_analysis_plan_not_yet_locked",
            "integral_guardrail": {"relative_margin": 0.1},
            "unchanged_primary_margins": {
                "normalized_mse": 0.05,
                "native_vorticity_superiority": 0.0,
                "native_vorticity_pde_noninferiority": 0.1,
            },
        },
    )
    analysis.update(
        {
            "approval": {
                "path": str(approval_path),
                "sha256": canonical.file_sha256(approval_path),
            },
            "implementation_sha256": module.implementation_sources(),
            "decision_parameters": module.APPROVED_DECISION_PARAMETERS,
            "evaluation_tasks": [{"dataset": "confirmation", "condition": "canonical"}],
            "engineering_only": True,
        }
    )
    canonical.write_json(analysis_path, analysis)
    lock["analysis"]["sha256"] = canonical.file_sha256(analysis_path)
    canonical.write_json(path, lock)
    return exp, evaluator, module, path, lock, canonical


def test_bound_runner_evaluates_complete_tiny_cohort_and_reuses_exact_output(tmp_path, monkeypatch):
    exp, _, module, path, _, canonical = bound_fixture(tmp_path, monkeypatch)
    digest = canonical.file_sha256(path)
    output = tmp_path / "cohort"
    first = module.run_confirmation_cohort(path, lock_sha256=digest, output=output)
    assert first["status"] == "completed_locked_cohort_evaluation"
    assert first["rows"] == 2 and first["engineering_only"] is True
    assert first["main_confirmation_evaluated"] is False
    assert first["scientific_goal_complete"] is False
    cache = output / "seed142/Base.json"
    before = cache.read_bytes()
    second = module.run_confirmation_cohort(path, lock_sha256=digest, output=output)
    assert second == first and cache.read_bytes() == before
    assert exp.output.exists()


@pytest.mark.parametrize(
    "change", ["margin", "order", "code", "missing_code", "task", "production_label"]
)
def test_runner_refuses_changed_analysis_contract_before_output(tmp_path, monkeypatch, change):
    _, _, module, path, lock, canonical = bound_fixture(tmp_path, monkeypatch)
    analysis_path = Path(lock["analysis"]["path"])
    analysis = json.loads(analysis_path.read_text())
    if change == "margin":
        analysis["decision_parameters"]["integral_margin"] = 0.5
    elif change == "order":
        analysis["decision_parameters"]["claim_order"].reverse()
    elif change == "code":
        analysis["implementation_sha256"]["confirmation_decisions.py"] = "0" * 64
    elif change == "missing_code":
        analysis["implementation_sha256"].pop("confirmation_statistics.py")
    elif change == "task":
        analysis["evaluation_tasks"] = [{"dataset": "confirmation", "condition": "not_canonical"}]
    else:
        analysis["engineering_only"] = False
    canonical.write_json(analysis_path, analysis)
    lock["analysis"]["sha256"] = canonical.file_sha256(analysis_path)
    canonical.write_json(path, lock)
    with pytest.raises(ValueError, match="confirmation"):
        module.run_confirmation_cohort(
            path, lock_sha256=canonical.file_sha256(path), output=tmp_path / "forbidden"
        )
    assert not (tmp_path / "forbidden").exists()


def test_runner_authenticates_approved_guardrail_document(tmp_path, monkeypatch):
    _, _, module, path, lock, canonical = bound_fixture(tmp_path, monkeypatch)
    analysis = json.loads(Path(lock["analysis"]["path"]).read_text())
    approval_path = Path(analysis["approval"]["path"])
    approval_path.write_bytes(approval_path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="approval"):
        module.run_confirmation_cohort(
            path, lock_sha256=canonical.file_sha256(path), output=tmp_path / "forbidden"
        )
    assert not (tmp_path / "forbidden").exists()


@pytest.mark.parametrize("change", ["changed_lock", "changed_analysis", "changed_checkpoint"])
def test_external_pin_and_checkpoint_changes_are_rejected_before_output(
    tmp_path, monkeypatch, change
):
    _, _, module, path, lock, canonical = bound_fixture(tmp_path, monkeypatch)
    digest = canonical.file_sha256(path)
    target = {
        "changed_lock": path,
        "changed_analysis": Path(lock["analysis"]["path"]),
        "changed_checkpoint": Path(lock["runs"][0]["checkpoints"]["Base"]["path"]),
    }[change]
    target.write_bytes(target.read_bytes() + b" ")
    with pytest.raises(ValueError, match="checksum"):
        module.run_confirmation_cohort(path, lock_sha256=digest, output=tmp_path / "forbidden")
    assert not (tmp_path / "forbidden").exists()


def test_completed_cohort_collection_is_read_only_and_never_fills_missing_cache(
    tmp_path, monkeypatch
):
    _, _, module, path, _, canonical = bound_fixture(tmp_path, monkeypatch)
    output = tmp_path / "cohort"
    digest = canonical.file_sha256(path)
    module.run_confirmation_cohort(path, lock_sha256=digest, output=output)
    completion_digest = canonical.file_sha256(output / "complete.json")
    evidence = module.collect_confirmation(
        path, lock_sha256=digest, output=output, completion_sha256=completion_digest
    )
    assert len(evidence["rows"]) == 2
    assert evidence["expected_cells"] == [(142, 0, 1, 0), (142, 1, 1, 0)]
    assert evidence["rows"][0]["initial_seed"] == 60000
    cache = output / "seed142/Base.json"
    cache.unlink()
    with pytest.raises(FileNotFoundError):
        module.collect_confirmation(
            path, lock_sha256=digest, output=output, completion_sha256=completion_digest
        )
    assert not cache.exists()


@pytest.mark.parametrize("change", ["grid", "initial_seed", "missing_metric", "duplicate"])
def test_collector_validates_newly_hashed_cache_semantics(tmp_path, monkeypatch, change):
    _, _, module, path, _, canonical = bound_fixture(tmp_path, monkeypatch)
    output = tmp_path / "cohort"
    digest = canonical.file_sha256(path)
    module.run_confirmation_cohort(path, lock_sha256=digest, output=output)
    cache = output / "seed142/Base.json"
    content = json.loads(cache.read_text())
    if change == "grid":
        for row in content["rows"]:
            row["native_grid"] = 999
    elif change == "initial_seed":
        content["rows"][0]["initial_seed"] = 1234
    elif change == "missing_metric":
        content["rows"][0].pop("enstrophy_relative_error")
    else:
        content["rows"][1] = dict(content["rows"][0])
    canonical.write_json(cache, content)
    complete = json.loads((output / "complete.json").read_text())
    complete["completed_sources"][0]["artifacts"]["Base.json"] = canonical.file_sha256(cache)
    canonical.write_json(output / "complete.json", complete)
    with pytest.raises(ValueError, match="confirmation"):
        module.collect_confirmation(
            path,
            lock_sha256=digest,
            output=output,
            completion_sha256=canonical.file_sha256(output / "complete.json"),
        )


def test_locked_analysis_retains_all_methods_final_sensitivity_and_failed_gates(
    tmp_path, monkeypatch
):
    exp, _, module, path, lock, canonical = bound_fixture(tmp_path, monkeypatch)
    labels = ["Base", "Data", "A", "B", "C", "AB", "AC", "BC", "ABC", "PDE_assisted", "PDE_static"]
    stages = {
        "selected": {label: label for label in labels},
        "final": {label: label if label == "Base" else label + "_final" for label in labels},
    }
    original = lock["runs"][0]["checkpoints"]["Base"]
    for label in sorted(
        {value for stage in stages.values() for value in stage.values()} - {"Base"}
    ):
        checkpoint = exp.output / "Base" / f"{label}.pt"
        shutil.copyfile(original["path"], checkpoint)
        lock["runs"][0]["checkpoints"][label] = {
            **original,
            "path": str(checkpoint),
            "sha256": canonical.file_sha256(checkpoint),
        }
    analysis_path = Path(lock["analysis"]["path"])
    analysis = json.loads(analysis_path.read_text())
    analysis.update(
        {
            "checkpoint_stages": stages,
            "arms": {
                "candidate": "B",
                "best_single": "B",
                "best_pair": "AB",
                "abc": "ABC",
                "data": "Data",
                "base": "Base",
                "pde_assisted": "PDE_assisted",
                "pde_static": "PDE_static",
            },
            "source_cohorts": {"engineering": [142]},
            "engineering_bootstrap_draws": 100,
        }
    )
    canonical.write_json(analysis_path, analysis)
    lock["analysis"]["sha256"] = canonical.file_sha256(analysis_path)
    canonical.write_json(path, lock)
    digest = canonical.file_sha256(path)
    output = tmp_path / "cohort"
    module.run_confirmation_cohort(path, lock_sha256=digest, output=output)
    report_path = tmp_path / "analysis_results.json"
    result = module.analyze_confirmation_cohort(
        path,
        lock_sha256=digest,
        output=output,
        completion_sha256=canonical.file_sha256(output / "complete.json"),
        analysis_output=report_path,
    )
    assert len(result["metrics"]) == 67 and len(result["means"]["normalized_mse"]) == 21
    assert result["decisions"]["claims"]["usefulness"]["passes_ordered_gate"] is False
    assert result["decisions"]["claims"]["pde_comparability"]["requirements_passed"] is True
    assert result["decisions"]["claims"]["pde_comparability"]["passes_ordered_gate"] is False
    assert result["contrasts"]["final"]["B"]["normalized_mse"]["reference"] == "Data_final"
    assert (
        result["contrasts"]["selected"]["B"]["vorticity_correlation"]["relative_status"]
        == "not_requested"
    )
    assert result["main_confirmation_evaluated"] is result["scientific_goal_complete"] is False
    assert report_path.exists() and "engineering" in result["interpretation"].lower()
    with pytest.raises(FileExistsError):
        module.analyze_confirmation_cohort(
            path,
            lock_sha256=digest,
            output=output,
            completion_sha256=canonical.file_sha256(output / "complete.json"),
            analysis_output=report_path,
        )
