"""Collection requires the complete cohort before opening scientific outcomes."""

import json
from pathlib import Path

import pytest
from collect_replication import collect, write_report
from engineering_artifacts import fixture, sha, write


def test_missing_fourth_source_stops_before_any_outcome_or_model_metadata(tmp_path):
    for seed in (143, 144, 145):
        folder = tmp_path / f"seed{seed}"
        folder.mkdir()
        (folder / "source_status.json").write_text(
            json.dumps({"complete": True, "source_seed": seed})
        )
    plan = {
        "output": str(tmp_path),
        "sources": [{"seed": s} for s in (143, 144, 145, 146)],
    }
    with pytest.raises(FileNotFoundError, match="seed146/source_status.json"):
        collect(plan, [])


def test_collects_complete_synthetic_artifacts_and_keeps_spent_selected_costs(tmp_path):
    plan, imports = fixture(tmp_path)
    result = collect(plan, imports)
    assert result["analysis"]["screen"]["decision"] == "pass_development_ordering"
    assert len(result["records"]) == 4
    assert sum(c["spent_updates"] for c in result["costs"].values()) == 22000
    assert all(c["selected_step"] == 3250 for c in result["costs"].values())
    assert result["row_count"] == 288


def test_collection_rejects_an_execution_release_for_a_different_plan(tmp_path):
    plan, imports = fixture(tmp_path)
    write(
        Path(plan["output"]) / "execution-release.json",
        {"plan_digest": "different", "imports_digest": "different", "files": {}},
    )
    with pytest.raises(ValueError, match="execution release"):
        collect(plan, imports)


@pytest.mark.parametrize(
    "fault",
    [
        "budget",
        "selection",
        "filter_grid",
        "filter_weights",
        "wrong_checkpoint",
        "normalizer",
        "sensors",
        "sampler",
        "wrong_mode",
        "duplicate_row",
        "examples",
        "missing_arm",
    ],
)
def test_corrupt_or_relabelled_artifacts_do_not_become_scientific_results(
    tmp_path, fault
):
    import torch

    plan, imports = fixture(tmp_path)
    folder = Path(plan["output"]) / "seed143"
    status_path = folder / "source_status.json"
    status = json.loads(status_path.read_text())
    if fault == "budget":
        path = folder / "raw/alignment_v1/Data/complete.json"
        value = json.loads(path.read_text())
        value["steps"] = 3250
        write(path, value)
    elif fault == "selection":
        path = folder / "raw/alignment_v1/Data/history.json"
        value = json.loads(path.read_text())
        value[0]["validation_mse"] = 0.5
        write(path, value)
    elif fault == "filter_grid":
        path = folder / "filtered/resolved_config.json"
        value = json.loads(path.read_text())
        value["config"]["filtered_source"]["endpoint"]["grid"] = 64
        write(path, value)
    elif fault == "filter_weights":
        path = folder / "filtered/Base/best.pt"
        value = torch.load(path, weights_only=False)
        value["model_state"]["weight"] += 1
        torch.save(value, path)
        complete = json.loads(path.with_name("complete.json").read_text())
        complete["best_sha256"] = sha(path)
        status["filtered_import_sha256"] = write(
            path.with_name("complete.json"), complete
        )
        write(status_path, status)
    elif fault == "missing_arm":
        del status["evaluations"]["ArchivedData+Filter"]
        write(status_path, status)
    elif fault == "examples":
        (folder / "validation/Filtered8.examples.npz").write_bytes(b"corrupted")
    else:
        path = folder / "validation/Filtered8.json"
        value = json.loads(path.read_text())
        if fault == "duplicate_row":
            value["rows"][-1] = value["rows"][0]
        else:
            key, changed = {
                "wrong_checkpoint": ("checkpoint", "alignment_v1/Data/best.pt"),
                "normalizer": ("normalization_sha256", "different"),
                "sensors": ("sensor_protocol", {"sensors": 256}),
                "sampler": ("sampling_steps", 32),
                "wrong_mode": ("mode", "smooth"),
            }[fault]
            value["identity"][key] = changed
        status["evaluations"]["Filtered8"]["sha256"] = write(path, value)
        write(path.with_suffix(".sha256.json"), {"sha256": sha(path)})
        write(status_path, status)
    run_receipt = json.loads((folder / "execution.json").read_text())
    run_receipt["source_status_sha256"] = sha(status_path)
    write(folder / "execution.json", run_receipt)
    with pytest.raises(ValueError):
        collect(plan, imports)


def test_archived_report_independently_replays_and_failed_collection_creates_nothing(
    tmp_path,
):
    from verify_replication import verify_report

    plan, imports = fixture(tmp_path)
    plan_path, imports_path = tmp_path / "plan.json", tmp_path / "imports.json"
    write(plan_path, plan)
    write(imports_path, imports)
    source_status = Path(plan["output"]) / "seed146/source_status.json"
    original = source_status.read_bytes()
    source_status.unlink()
    with pytest.raises(FileNotFoundError):
        write_report(
            plan_path,
            imports_path,
            tmp_path / "blocked_report",
            plan_sha256=sha(plan_path),
            imports_sha256=sha(imports_path),
        )
    assert not (tmp_path / "blocked_report").exists()
    source_status.write_bytes(original)
    out = tmp_path / "report"
    receipt = write_report(
        plan_path,
        imports_path,
        out,
        plan_sha256=sha(plan_path),
        imports_sha256=sha(imports_path),
    )
    result = verify_report(out, receipt["analysis_sha256"])
    assert result["means"] == 1650 and result["contrasts_with_intervals"] == 385
    assert result["raw_rows"] == 288 and result["cost_sources"] == 4
