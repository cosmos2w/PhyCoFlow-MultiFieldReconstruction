"""Lineage and recovery checks for the authorized Round 10 continuation."""

import json
from pathlib import Path

import pytest
import yaml

from scripts.posttraining import car_round10_extension as extension
from scripts.posttraining import run_car_round10 as runner


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")
    return path


@pytest.fixture
def frozen_parent(tmp_path, monkeypatch):
    campaign = tmp_path / "campaign"
    arm = "Progressive100_BaseShape"
    run = campaign / "runs/formal" / arm / "original_run"
    run.mkdir(parents=True)
    config_path = campaign / "configs" / f"{arm}.yaml"
    config_path.parent.mkdir(parents=True)
    config_text = yaml.safe_dump({"optimization": {"epochs": 500},
                                 "runtime": {"device": "cuda:0", "plot_every_steps": 10}})
    config_path.write_text(config_text)
    (run / "resolved_config.yaml").write_text(config_text)
    checkpoints = run / "checkpoints"
    checkpoints.mkdir()
    (checkpoints / "last.pt").write_bytes(b"original 500 state")
    checkpoint = checkpoints / "round10_epoch_500_rolling.pt"
    checkpoint.write_bytes(b"original 500 state")
    matrix_path = write(campaign / "configs/run_matrix_base.json", {
        "schema": "car_round10_run_matrix_v1", "test_locked": True, "steps_per_epoch": 12,
        "validation_count": 100, "validation_members": 4, "checkpoint_ages": [100, 300, 500],
        "arms": {arm: {"config": extension.ref(config_path), "initial_age": 0,
                       "final_age": 500, "shape": "BaseShape"}},
    })
    write(campaign / "configs" / f"{arm}.json", {
        "schema": "car_round10_recipe_v1", "name": arm, "config": extension.ref(config_path),
        "test_locked": True, "maximum_authorized_endpoint_epoch": 1000,
    })
    result_path = write(campaign / "operations/trajectories" / arm / "Primary_v1/training_epoch_500.json", {
        "schema": "car_round10_training_result_v1", "arm": arm, "target_epoch": 500,
        "global_step": 6000, "target_reached": True, "test_locked": True, "run_dir": str(run),
        "matrix": extension.ref(matrix_path), "prepared_config": extension.ref(config_path),
        "checkpoint": extension.ref(checkpoint), "saved_config": extension.ref(run / "resolved_config.yaml"),
    })
    trajectory = write(result_path.parent / "receipt.json", {
        "schema": "car_round10_trajectory_v1", "arm": arm, "status": "completed", "completed_age": 500,
        "test_locked": True, "run_dir": str(run), "matrix": extension.ref(matrix_path),
        "latest_checkpoint": extension.ref(checkpoints / "last.pt"),
        "milestones": {"500": {"checkpoint": extension.ref(checkpoint),
                               "training_result": extension.ref(result_path)}},
    })
    note = campaign / "operations/authorization.md"
    note.write_text("both continuations authorized\n")
    parent = {"training_result": extension.ref(result_path), "checkpoint": extension.ref(checkpoint),
        "saved_config": extension.ref(run / "resolved_config.yaml"), "original_matrix": extension.ref(matrix_path),
        "run_dir": str(run), "start_epoch": 500, "target_epoch": 1000,
        "start_global_step": 6000, "target_global_step": 12000}
    authorization = write(campaign / "operations/authorization.json", {
        "schema": "car_round10_user_authorized_dual_extension_v1", "test_locked": True,
        "scientific_definitions_changed": False, "inclusive_gpu_hour_cap": 64,
        "authorization": extension.ref(note), "parents": {arm: parent},
    })
    prefix = write(campaign / "assessment/prefix/receipt.json", {"status": "completed"})
    preserved_dir = campaign / "operations/preservation" / arm
    copies = []
    for relative in ("run_manifest.json", "resolved_config.yaml", "artifacts/global_distribution_family.pt",
                     "artifacts/multiscale_spectrum_family.pt", "artifacts/topology_family.pt"):
        original = run / relative
        original.parent.mkdir(parents=True, exist_ok=True)
        if not original.exists():
            original.write_text(relative)
        saved = preserved_dir / relative
        saved.parent.mkdir(parents=True, exist_ok=True)
        saved.write_bytes(original.read_bytes())
        copies.append({"relative_path": relative, "source": extension.ref(original),
                       "preserved": extension.ref(saved)})
    preservation = write(preserved_dir / "preservation_receipt.json", {
        "schema": "car_round10_epoch500_preresume_preservation_v1", "status": "completed", "test_locked": True,
        "arm": arm, "run_dir": str(run), "training_result": parent["training_result"],
        "literal_checkpoint": parent["checkpoint"], "saved_config": parent["saved_config"],
        "last_checkpoint_before_resume": extension.ref(checkpoints / "last.pt"),
        "closed_500_history": extension.ref(prefix), "copies": copies,
    })
    code = campaign / "sources/code/test_snapshot"
    code.mkdir(parents=True)
    write(code / "execution_receipt.json", {"test": "capsule"})
    inventory = {name: "fixture" for name in (
        "scripts/posttraining/run_car_round10.py", "scripts/posttraining/car_round10_extension.py",
        "scripts/posttraining/lease_car_round10.py", "scripts/posttraining/assess_car_round10.py",
        "src/phycoflow_reconstruction/training/post_training.py")}
    monkeypatch.setattr(extension, "_capsule_inventory", lambda root: inventory)
    monkeypatch.setattr(runner, "validate_extension", lambda c, a, m, r: extension.validate(c, a, m, r, code_root=code))
    return campaign, arm, run, authorization, trajectory, preservation, code


def prepare(frozen_parent):
    campaign, arm, run, authorization, trajectory, preservation, code = frozen_parent
    receipt = extension.prepare(campaign, arm, authorization, trajectory, preservation, code)
    matrix = campaign / "configs" / f"run_matrix_Extension1000_{arm}.json"
    return campaign, arm, run, receipt, matrix, code


def test_extension_preserves_the_parent_and_accepts_only_the_literal_start(frozen_parent):
    campaign, arm, run, receipt, matrix, code = prepare(frozen_parent)
    value = extension.validate(campaign, arm, matrix, receipt, code_root=code)
    old_matrix = json.loads(Path(value["original_matrix"]["path"]).read_text())
    new_matrix = json.loads(matrix.read_text())
    assert old_matrix["arms"][arm]["final_age"] == 500
    assert new_matrix["arms"][arm]["final_age"] == 1000
    assert old_matrix["arms"][arm]["config"] == new_matrix["arms"][arm]["config"]
    bound, start, previous = runner.extension_start(campaign, arm, receipt, matrix, run, None, 6000)
    assert bound == value and start == value["original_checkpoint"] and previous is None
    with pytest.raises(ValueError, match="rolling checkpoint"):
        runner.extension_start(campaign, arm, receipt, matrix, run, None, 6001)
    (run / "checkpoints/last.pt").write_bytes(b"not the immutable 500 state")
    with pytest.raises(ValueError, match="rolling checkpoint"):
        runner.extension_start(campaign, arm, receipt, matrix, run, None, 6000)


def test_partial_recovery_requires_the_recorded_extension_checkpoint(frozen_parent):
    campaign, arm, run, receipt, matrix, _ = prepare(frozen_parent)
    (run / "checkpoints/last.pt").write_bytes(b"partial state")
    partial = run / "checkpoints/partial.pt"
    partial.write_bytes(b"partial state")
    original = json.loads(Path(json.loads(receipt.read_text())["original_training_result"]["path"]).read_text())
    recovery = write(campaign / "operations/paused_extension.json", {
        "schema": "car_round10_training_result_v1", "arm": arm, "run_dir": str(run), "target_epoch": 1000,
        "target_reached": False, "disposition": "budget_paused", "global_step": 6100, "test_locked": True,
        "matrix": extension.ref(matrix), "extension_receipt": extension.ref(receipt),
        "prepared_config": original["prepared_config"], "saved_config": original["saved_config"],
        "checkpoint": extension.ref(partial),
    })
    _, start, previous = runner.extension_start(campaign, arm, receipt, matrix, run, recovery, 6100)
    assert start == extension.ref(partial) and previous == extension.ref(recovery)
    with pytest.raises(ValueError, match="rolling checkpoint"):
        runner.extension_start(campaign, arm, receipt, matrix, run, None, 6100)
    partial.write_bytes(b"changed partial")
    with pytest.raises(ValueError, match="partial checkpoint"):
        runner.extension_start(campaign, arm, receipt, matrix, run, recovery, 6100)


def test_changed_parent_preservation_or_matrix_is_rejected(frozen_parent):
    campaign, arm, _, receipt, matrix, code = prepare(frozen_parent)
    modified = json.loads(matrix.read_text())
    modified["validation_count"] = 99
    matrix.write_text(json.dumps(modified))
    with pytest.raises(ValueError, match="matrix differs"):
        extension.validate(campaign, arm, matrix, receipt, code_root=code)
