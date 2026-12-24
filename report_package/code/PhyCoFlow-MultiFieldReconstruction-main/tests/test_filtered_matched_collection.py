"""A complete synthetic file cohort verifies reporting and corrupt-input rejection."""

import json

import pytest
import torch

from cases.filtered_matched.collection import collect_validation
from cases.filtered_matched.engineering import fixture
from cases.filtered_matched.report import finish_report, sha


def test_complete_report_reconciles_49_candidates_and_9600_native_rows(tmp_path):
    output, lock = fixture(tmp_path / "source")
    report = finish_report(output, lock)
    assert report["row_count"] == 9600
    assert report["means"] == 850 and report["contrasts_and_intervals"] == 153
    assert (output / "report-v1/physical-effects.png").exists()


@pytest.mark.parametrize("fault", ["incomplete", "optimizer", "evaluation", "memory", "receipt"])
def test_semantic_artifact_corruption_stops_collection(tmp_path, fault):
    output, lock = fixture(tmp_path / "source")
    c = lock["plan"]["candidates"][0]
    child = output / f"lr{c['lr']:g}/Data"
    if fault == "optimizer":
        path = child / "resume.pt"
        state = torch.load(path, weights_only=False)
        state["optimizer_state"]["state"][0]["step"] = torch.tensor(299.0)
        torch.save(state, path)
    elif fault == "evaluation":
        path = output / "validation" / f"{c['id']}.json"
        value = json.loads(path.read_text())
        value["rows"].pop()
        path.write_text(json.dumps(value))
        path.with_suffix(".sha256.json").write_text(json.dumps({"sha256": sha(path)}))
    else:
        path = child / ("complete.json" if fault == "incomplete" else "memory_gate.json")
        if fault == "receipt":
            path = output / "execution-completion.json"
        value = json.loads(path.read_text())
        if fault == "incomplete":
            value["complete"] = False
        elif fault == "memory":
            value["peak_allocated_bytes"] = value["total_device_bytes"]
        else:
            value["completed_candidates"].pop(c["id"])
        path.write_text(json.dumps(value))
    with pytest.raises(ValueError):
        finish_report(output, lock)
    assert not (output / "report-v1").exists()


def test_missing_last_budget_is_checked_before_evaluation(tmp_path):
    output, lock = fixture(tmp_path / "source")
    last = lock["plan"]["candidates"][-1]
    path = output / f"lr{last['lr']:g}/PDE_w{last['weight']:g}/complete.json"
    value = json.loads(path.read_text())
    value["steps"] = 299
    path.write_text(json.dumps(value))
    for p in (output / "validation").glob("*.json"):
        p.unlink()
    with pytest.raises(ValueError, match="completed candidate budget"):
        collect_validation(lock)
