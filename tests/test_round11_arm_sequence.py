"""Narrow launch-fence, active-result adoption and per-arm exclusion checks."""
import json
import os
import subprocess
import sys
import time
from copy import deepcopy
from pathlib import Path

import pytest

from scripts.posttraining import sequence_car_round11_arm as arm_sequence


@pytest.fixture
def handoff(tmp_path):
    campaign = tmp_path / "round_11"
    (campaign / "operations/completions").mkdir(parents=True)
    (campaign / "configs").mkdir()
    code = campaign / "sources/code/qualified"
    code.mkdir(parents=True)
    code_receipt = code / "execution_receipt.json"; code_receipt.write_text("{}")
    arm = arm_sequence.ARMS[0]
    config = campaign / "configs" / f"{arm}.yaml"; config.write_text("frozen: science\n")
    matrix = campaign / "configs/run_matrix.json"
    matrix.write_text(json.dumps({"arms": {arm: {"config": arm_sequence.reference(config)}}}))
    run = campaign / "runs/formal" / arm / "original_attempt"
    (run / "checkpoints").mkdir(parents=True)
    saved = run / "resolved_config.yaml"; saved.write_bytes(config.read_bytes())
    rolling = run / "checkpoints/last.pt"; rolling.write_bytes(b"literal epoch100 state")
    preserved = run / "checkpoints/round11_epoch_100_rolling.pt"; preserved.write_bytes(rolling.read_bytes())
    stage = {"arm": arm, "epoch": 100, "lease_pid": 123, "start_time_ticks": 456, "lease_token": "original-token",
        "training_result": str(campaign / "operations/original100.json")}
    result = {"schema": "car_round11_training_result_v1", "arm": arm, "target_epoch": 100, "reporting_epoch": 100,
        "global_step": 1200, "target_reached": True, "test_locked": True, "lease_token": stage["lease_token"],
        "matrix": arm_sequence.reference(matrix), "prepared_config": arm_sequence.reference(config),
        "run_dir": str(run), "checkpoint": arm_sequence.reference(preserved), "saved_config": arm_sequence.reference(saved)}
    Path(stage["training_result"]).write_text(json.dumps(result))
    command = [sys.executable, str(code / "scripts/posttraining/run_car_round11.py"), "--arm", arm,
        "--stop-epoch", "100", "--result", stage["training_result"], "--resume", str(run)]
    completion = {"token": stage["lease_token"], "status": "completed", "exit_code": 0, "command": command}
    (campaign / "operations/completions/original-token.json").write_text(json.dumps(completion))
    (campaign / "operations/gpu_ledger.json").write_text(json.dumps({"active": {}, "closed": [
        {"token": stage["lease_token"], "status": "completed", "seconds": 4500}]}))
    previous = campaign / "operations/serial_snapshot.json"
    previous.write_text(json.dumps({"schema": "car_round11_initial_sequence_v1", "matrix": arm_sequence.reference(matrix),
        "code_receipt": arm_sequence.reference(code_receipt), "arms": {arm: {"run_dir": str(run),
            "milestones": {"50": {"startup": {"path": "retained_original50", "sha256": "retained"}}}}}}))
    value = {"schema": "car_round11_serial_coordinator_launch_fence_v1", "status": "launch_fenced", "test_locked": True,
        "old_coordinator": {"pid": 789, "start_time_ticks": 321}, "launch_fence": {"resource": "RLIMIT_NPROC", "soft": 0, "hard": 10000},
        "matrix": arm_sequence.reference(matrix), "code_receipt": arm_sequence.reference(code_receipt),
        "previous_sequence": arm_sequence.reference(previous), "active_stage": stage}
    return campaign, code, matrix, code_receipt, arm, value


def test_handoff_preserves_original50_and_leaves_unstarted_arm_empty(handoff):
    campaign, _, matrix, code_receipt, arm, value = handoff
    state = arm_sequence.handoff_state(value, campaign, arm, matrix, code_receipt)
    assert state["milestones"]["50"]["startup"]["path"] == "retained_original50"
    assert arm_sequence.handoff_state(value, campaign, arm_sequence.ARMS[1], matrix, code_receipt) == {"milestones": {}, "run_dir": None}
    altered = deepcopy(value); altered["code_receipt"]["sha256"] = "different"
    with pytest.raises(ValueError, match="preserve matrix and frozen code"):
        arm_sequence.handoff_state(altered, campaign, arm, matrix, code_receipt)


def test_adoption_waits_for_closed_successful_lease_and_literal_checkpoint(handoff):
    campaign, code, matrix, _, arm, value = handoff
    result, evidence = arm_sequence.adopt_completed_stage(value, campaign, arm, matrix, code)
    assert result["global_step"] == 1200
    assert evidence["cost_charge"] == "existing closed lease only"
    assert evidence["training_result"] == arm_sequence.reference(Path(value["active_stage"]["training_result"]))
    ledger = campaign / "operations/gpu_ledger.json"
    saved = ledger.read_text()
    ledger.write_text(json.dumps({"active": {"original-token": {}}, "closed": []}))
    with pytest.raises(ValueError, match="closed shared-ledger"):
        arm_sequence.adopt_completed_stage(value, campaign, arm, matrix, code)
    ledger.write_text(saved)
    rolling = Path(result["run_dir"]) / "checkpoints/last.pt"
    rolling.write_bytes(b"another age")
    with pytest.raises(ValueError, match="rolling checkpoint content"):
        arm_sequence.adopt_completed_stage(value, campaign, arm, matrix, code)


def test_adoption_rejects_changed_config_or_preserved_file(handoff):
    campaign, code, matrix, _, arm, value = handoff
    path = Path(value["active_stage"]["training_result"])
    result = json.loads(path.read_text())
    result["prepared_config"] = {"path": "different", "sha256": "different"}
    path.write_text(json.dumps(result))
    with pytest.raises(ValueError, match="same-arm epoch100"):
        arm_sequence.adopt_completed_stage(value, campaign, arm, matrix, code)
    result["prepared_config"] = json.loads(matrix.read_text())["arms"][arm]["config"]
    path.write_text(json.dumps(result))
    Path(result["checkpoint"]["path"]).write_bytes(b"changed preserved checkpoint")
    with pytest.raises(ValueError, match="immutable input changed"):
        arm_sequence.adopt_completed_stage(value, campaign, arm, matrix, code)


def test_fence_requires_exact_process_identity_and_soft_zero(monkeypatch):
    value = {"old_coordinator": {"pid": 123, "start_time_ticks": 456}, "launch_fence": {"hard": 1000}}
    monkeypatch.setattr(arm_sequence, "process_identity", lambda _: {"pid": 123, "state": "S", "start_time_ticks": "456"})
    monkeypatch.setattr(arm_sequence.resource, "prlimit", lambda *_: (0, 1000))
    assert arm_sequence.require_launch_fence(value)["status"] == "old_coordinator_launch_fenced"
    monkeypatch.setattr(arm_sequence.resource, "prlimit", lambda *_: (1000, 1000))
    with pytest.raises(ValueError, match="soft-zero"):
        arm_sequence.require_launch_fence(value)
    monkeypatch.setattr(arm_sequence, "process_identity", lambda _: {"pid": 123, "state": "S", "start_time_ticks": "457"})
    with pytest.raises(ValueError, match="PID was reused"):
        arm_sequence.require_launch_fence(value)


def test_lifetime_orchestration_lock_excludes_duplicate_cpu_and_gpu_owners(tmp_path):
    with arm_sequence.coordinator_lock(tmp_path, arm_sequence.ARMS[0]):
        with (pytest.raises(ValueError, match="lifetime orchestration owner"),
              arm_sequence.coordinator_lock(tmp_path, arm_sequence.ARMS[0])):
            pass
        with arm_sequence.coordinator_lock(tmp_path, arm_sequence.ARMS[1]):
            pass
    with arm_sequence.coordinator_lock(tmp_path, arm_sequence.ARMS[0]):
        pass


def test_pidfd_fallback_waits_for_real_fresh_process_without_polling(monkeypatch, tmp_path):
    if sys.platform != "linux" or arm_sequence.platform.machine() != "x86_64":
        pytest.skip("host-specific pidfd fallback")
    marker = tmp_path / "child_completed"
    child = subprocess.Popen([sys.executable, "-c", "import pathlib,time;time.sleep(.15);pathlib.Path(__import__('sys').argv[1]).write_text('completed')", str(marker)])
    try:
        identity = arm_sequence.process_identity(child.pid)
        monkeypatch.delattr(os, "pidfd_open", raising=False)
        result = arm_sequence.wait_for_exit(identity, deadline_unix=time.time()+5)
        assert result["wait"] == "pidfd_exit_event"
        assert marker.read_text() == "completed"
        assert child.wait(timeout=1) == 0
    finally:
        if child.poll() is None:
            child.kill(); child.wait()
