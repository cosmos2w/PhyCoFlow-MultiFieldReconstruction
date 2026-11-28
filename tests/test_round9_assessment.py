"""Round 9 bindings reuse the existing assessment methods and cached evidence."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from scripts.posttraining import assess_car_round9 as adapter


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))
    return adapter.ref(path)


@pytest.mark.parametrize("arm", adapter.ARMS)
@pytest.mark.parametrize(("checkpoint_name", "explicit"), [
    ("last.pt", False), ("epoch_200.pt", False), ("epoch_200.pt", True),
    ("round9_epoch_200_rolling.pt", False), ("round9_epoch_200_rolling.pt", True),
])
def test_prepare_binds_one_immutable_epoch_to_the_existing_panel(tmp_path, monkeypatch, arm, checkpoint_name, explicit):
    import phycoflow_reconstruction.training.run_store as run_store

    campaign = tmp_path / "round_9"
    run = campaign / "runs/formal" / arm / "run"
    (run / "checkpoints").mkdir(parents=True)
    config = {"runtime": {"device": "cpu"}, "optimization": {"multitask": {
        "external_policy": {"method": "lagrangian"}}}}
    saved = run / "resolved_config.yaml"
    saved.write_text(yaml.safe_dump(config))
    prepared = campaign / "configs/prepared.yaml"
    prepared.parent.mkdir(parents=True)
    prepared.write_text(yaml.safe_dump(config))
    checkpoint = run / "checkpoints" / checkpoint_name
    checkpoint.write_bytes(b"immutable model state")
    matrix_name = "run_matrix_second_seed_v2.json" if arm.startswith("SecondSeed_") else "run_matrix.json"
    matrix_path = campaign / "configs" / matrix_name
    declaration = {"config": adapter.ref(prepared), "shape": "BaseShape", "initial_age": 0, "final_age": 500}
    matrix = {"schema": "car_round9_run_matrix_v1", "test_locked": True, "validation_count": 100,
              "validation_members": 4, "arms": {arm: declaration}, "steps_per_epoch": 12,
              "checkpoint_ages": [100, 200, 300, 400, 500]}
    matrix_path.write_text(json.dumps(matrix))
    result = {"schema": "car_round9_training_result_v1", "arm": arm, "target_epoch": 200,
        "reporting_epoch": 200.0, "target_reached": True, "disposition": "target_reached",
        "test_locked": True, "prepared_config": declaration["config"], "matrix": adapter.ref(matrix_path),
        "run_dir": str(run), "saved_config": adapter.ref(saved), "checkpoint": adapter.ref(checkpoint)}
    result_path = campaign / "operations/result.json"
    _write(result_path, result)
    baseline = _write(tmp_path / "source/baseline.json", {"status": "completed", "binding": {},
        "sample_ids": list(range(100)), "source_native": {"sha256": "native"}})
    selected = _write(tmp_path / "source/selected.json", {})
    fit = _write(tmp_path / "source/position.json", {})
    old_plan = {"source_baseline": baseline, "source_selected": selected, "position_fit": fit}
    old_spec = {"split": "validation", "source_checkpoint": {"sha256": "source"},
                "source_native_receipt": {"sha256": "native"}}
    panel = {"sample_ids": list(range(100))}
    monkeypatch.setattr(adapter, "_validate_observer_binding", lambda *_: None)
    monkeypatch.setattr(adapter, "_source_observers", lambda *_: {})
    monkeypatch.setattr(adapter.previous, "context", lambda *_: (old_plan, old_spec, panel, {}))
    monkeypatch.setattr(adapter.previous, "validate_spec", lambda *_: None)
    monkeypatch.setattr(adapter.previous, "verify_bank", lambda *_: None)
    monkeypatch.setattr(adapter.previous, "baseline_binding", lambda *_: {})
    monkeypatch.setattr(run_store, "load_project_checkpoint", lambda *_: {
        "global_step": 2400, "source_hashes": {"checkpoint": "source"},
        "external_policy": {"settings": {"method": "lagrangian"}}})
    attempt = campaign / "assessment/endpoint"
    adapter.prepare(SimpleNamespace(campaign=campaign, training_result=result_path,
        attempt=attempt, epoch=None, checkpoint=checkpoint if explicit else None))
    plan = adapter.load(attempt / "plan.json")
    spec = adapter.load(attempt / "validation_spec.json")
    assert plan["arm"] == arm and plan["epoch"] == 200
    assert plan["prepared"] == adapter.ref(matrix_path)
    assert plan["checkpoint"]["sha256"] == adapter.ref(checkpoint)["sha256"]
    assert spec["checkpoint"] == plan["checkpoint"] and spec["run_config"] == adapter.ref(saved)
    assert spec["campaign_root"] == str(campaign)
    if arm == "SecondSeed_ProgressiveBudget_BaseShape" and checkpoint_name == "epoch_200.pt" and not explicit:
        wrong_matrix = campaign / "configs/run_matrix_second_seed.json"
        wrong_matrix.write_text(json.dumps({**matrix, "arms": {arm: {**declaration, "config": adapter.ref(saved)}}}))
        wrong_result = {**result, "matrix": adapter.ref(wrong_matrix)}
        wrong_result_path = campaign / "operations/wrong_matrix.json"
        _write(wrong_result_path, wrong_result)
        with pytest.raises(ValueError, match="completed, prepared"):
            adapter.prepare(SimpleNamespace(campaign=campaign, training_result=wrong_result_path,
                attempt=campaign / "assessment/wrong_matrix", epoch=None, checkpoint=None))
        wrong_result["matrix"] = {**result["matrix"], "sha256": "f" * 64}
        _write(wrong_result_path, wrong_result)
        with pytest.raises(ValueError, match="hash mismatch"):
            adapter.prepare(SimpleNamespace(campaign=campaign, training_result=wrong_result_path,
                attempt=campaign / "assessment/changed_matrix", epoch=None, checkpoint=None))
    checkpoint.write_bytes(b"later rolling checkpoint")
    assert adapter.checked(plan["checkpoint"]).read_bytes() == b"immutable model state"
    if explicit:
        with pytest.raises(ValueError, match="differs from the bound target endpoint"):
            adapter.prepare(SimpleNamespace(campaign=campaign, training_result=result_path,
                attempt=campaign / "assessment/mismatched", epoch=None, checkpoint=checkpoint))


def test_generation_bridges_only_the_enclosing_round9_lease(tmp_path, monkeypatch):
    monkeypatch.delenv("CAR_ROUND9_LEASE_TOKEN", raising=False)
    monkeypatch.delenv("CAR_ROUND8_LEASE_TOKEN", raising=False)
    with pytest.raises(ValueError, match="Round 9 GPU lease"):
        adapter.generate(SimpleNamespace(attempt=tmp_path, device="cuda:0"))
    monkeypatch.setenv("CAR_ROUND9_LEASE_TOKEN", "lease")
    seen = []
    monkeypatch.setattr(adapter.previous, "generate", lambda _args: seen.append(__import__("os").environ["CAR_ROUND8_LEASE_TOKEN"]))
    adapter.generate(SimpleNamespace(attempt=tmp_path, device="cuda:0"))
    assert seen == ["lease"]
    assert "CAR_ROUND8_LEASE_TOKEN" not in __import__("os").environ


def test_enclosed_cpu_requires_explicit_flag_and_hidden_cuda(monkeypatch):
    monkeypatch.setenv("CAR_ROUND9_LEASE_TOKEN", "lease")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    with pytest.raises(ValueError, match="CUDA_VISIBLE_DEVICES"):
        adapter._cpu_lease(SimpleNamespace(allow_enclosed_cpu=True))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    with pytest.raises(ValueError, match="allow-enclosed-cpu"):
        adapter._cpu_lease(SimpleNamespace(allow_enclosed_cpu=False))
    assert adapter._cpu_lease(SimpleNamespace(allow_enclosed_cpu=True)) == "lease"
    monkeypatch.delenv("CAR_ROUND9_LEASE_TOKEN")
    assert adapter._cpu_lease(SimpleNamespace(allow_enclosed_cpu=False)) is None


def test_enclosed_cpu_score_records_cost_and_lease(tmp_path, monkeypatch):
    monkeypatch.setenv("CAR_ROUND9_LEASE_TOKEN", "lease")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    plan = {"arm": "ProgressiveBudget_BaseShape", "epoch": 200}
    monkeypatch.setattr(adapter.previous, "context", lambda *_: (plan, {"campaign_root": str(tmp_path)}, {}, {}))
    monkeypatch.setattr(adapter, "_source_observers", lambda *_: {"position": tmp_path, "relation": tmp_path, "direct": tmp_path})
    def fake_score(_args):
        _write(tmp_path / "assessment_result.json", {"member_mse_summary": "fields", "assessment": "state",
            "scale_summary": "scale", "position_readout": "position", "relation_context": "relations",
            "sample_ids": ["condition"], "cpu_seconds": 3.0, "wall_seconds": 2.0})
    monkeypatch.setattr(adapter.previous, "score", fake_score)
    monkeypatch.setattr(adapter, "_scored_result", lambda *_: adapter.load(tmp_path / "assessment_result.json"))
    adapter.score(SimpleNamespace(attempt=tmp_path, threads=2, allow_enclosed_cpu=True))
    result = adapter.load(tmp_path / "round9_assessment.json")
    assert result["cpu_inside_gpu_lease"] and result["lease_token"] == "lease"
    assert result["cpu_seconds"] == 3.0 and result["wall_seconds"] == 2.0
    (tmp_path / "round9_assessment.json").unlink()
    monkeypatch.delenv("CAR_ROUND9_LEASE_TOKEN")
    monkeypatch.setattr(adapter.previous, "score", lambda *_: pytest.fail("completed score was recomputed"))
    adapter.score(SimpleNamespace(attempt=tmp_path, threads=2, allow_enclosed_cpu=False))
    resumed = adapter.load(tmp_path / "round9_assessment.json")
    assert resumed == result


@pytest.mark.parametrize("has_failure_receipt", [True, False])
def test_partial_generation_reuses_native_bank_in_new_attempt(tmp_path, monkeypatch, has_failure_receipt):
    import os

    monkeypatch.setenv("CAR_ROUND9_LEASE_TOKEN", "lease")
    monkeypatch.delenv("CAR_ROUND7_LEASE_TOKEN", raising=False)
    monkeypatch.delenv("CAR_ROUND8_LEASE_TOKEN", raising=False)
    campaign = tmp_path / "campaign"
    failed = campaign / "assessment/failed"
    failed.mkdir(parents=True)
    spec_ref = _write(tmp_path / "spec.json", {})
    plan = {"checkpoint": {"sha256": "checkpoint"}, "spec": spec_ref}
    _write(failed / "plan.json", plan)
    spec = {"campaign_root": str(campaign), "run_config": {"sha256": "config"}}
    native = _write(failed / "native_bank/receipt.json", {"status": "completed", "support": "native",
        "checkpoint_sha256": "checkpoint", "spec_sha256": spec_ref["sha256"], "run_config_sha256": "config"})
    failed_receipt = {"schema": "car_round8_validation_generation_v1", "status": "failed",
                      "plan": adapter.ref(failed / "plan.json"), "banks": {"native": native}}
    if has_failure_receipt:
        _write(failed / "generation_result.json", failed_receipt)
    before = (failed / "generation_result.json").read_bytes() if has_failure_receipt else None
    monkeypatch.setattr(adapter.previous, "context", lambda *_: (plan, spec, {}, {}))
    monkeypatch.setattr(adapter.previous, "verify_bank", lambda path, *_: (path, adapter.load(path)))
    calls = []
    def fake_generate(args, *_):
        calls.append((args.support, os.environ.get("CAR_ROUND7_LEASE_TOKEN")))
        _write(args.output / "receipt.json", {"status": "completed", "support": args.support,
            "checkpoint_sha256": "checkpoint", "spec_sha256": spec_ref["sha256"], "run_config_sha256": "config"})
    monkeypatch.setattr(adapter.previous, "generate_round7", fake_generate)
    recovered = campaign / "assessment/recovered"
    adapter.recover_generation(SimpleNamespace(attempt=failed, recovery_attempt=recovered, device="cuda:0"))
    receipt = adapter.load(recovered / "generation_result.json")
    assert calls == [("selected", "lease")]
    assert receipt["status"] == "completed" and receipt["banks"]["native"] == native
    assert receipt["generated_supports"] == ["selected"] and receipt["reused_supports"] == ["native"]
    assert receipt["plan"] == adapter.ref(recovered / "plan.json")
    assert ((failed / "generation_result.json").read_bytes() if has_failure_receipt else None) == before
    assert "CAR_ROUND7_LEASE_TOKEN" not in os.environ


def test_partial_generation_rejects_changed_completed_bank(tmp_path, monkeypatch):
    campaign = tmp_path / "campaign"
    failed = campaign / "assessment/failed"
    failed.mkdir(parents=True)
    spec_ref = _write(tmp_path / "spec.json", {})
    plan = {"checkpoint": {"sha256": "checkpoint"}, "spec": spec_ref}
    _write(failed / "plan.json", plan)
    spec = {"campaign_root": str(campaign), "run_config": {"sha256": "config"}}
    _write(failed / "native_bank/receipt.json", {"status": "completed", "support": "native",
        "checkpoint_sha256": "different", "spec_sha256": spec_ref["sha256"], "run_config_sha256": "config"})
    monkeypatch.setattr(adapter.previous, "context", lambda *_: (plan, spec, {}, {}))
    monkeypatch.setattr(adapter.previous, "verify_bank", lambda path, *_: (path, adapter.load(path)))
    with pytest.raises(ValueError, match="completed bank differs"):
        adapter.recover_generation(SimpleNamespace(attempt=failed, recovery_attempt=campaign / "assessment/recovery", device="cuda:0"))
    assert not (campaign / "assessment/recovery").exists()


def test_tasks_are_bound_automatically_to_the_authorized_seed_endpoint(tmp_path, monkeypatch):
    monkeypatch.delenv("CAR_ROUND9_LEASE_TOKEN", raising=False)
    checkpoint = _write(tmp_path / "checkpoint", {})
    native = _write(tmp_path / "native.json", {})
    _write(tmp_path / "generation_result.json", {"banks": {"native": native}})
    _write(tmp_path / "plan.json", {})
    spec = _write(tmp_path / "spec.json", {})
    plan = {"arm": "SecondSeed_ProgressiveBudget_BaseShape", "epoch": 300, "checkpoint": checkpoint, "spec": spec}
    monkeypatch.setattr(adapter.previous, "context", lambda *_: (plan, {"source_native_receipt": native}, {"sample_ids": ["one"]}, {}))
    def fake_tasks(args):
        release = adapter.load(args.decision)
        assert release["status"] == "sealed" and release["child_checkpoint_sha256"] == checkpoint["sha256"]
        assert release["child_native_receipt_sha256"] == native["sha256"]
        task = _write(tmp_path / "tasks.json", {"sample_ids": ["one"], "members": 4,
            "spec": spec, "child_native": native, "source_native": native})
        _write(tmp_path / "task_result.json", {"schema": "car_round8_validation_task_assessment_v1",
            "status": "completed", "arm": plan["arm"], "epoch": 300, "plan": adapter.ref(tmp_path / "plan.json"),
            "generation": adapter.ref(tmp_path / "generation_result.json"), "checkpoint": checkpoint,
            "release": adapter.ref(args.decision), "tasks": task, "native_bank": native})
    monkeypatch.setattr(adapter.previous, "tasks", fake_tasks)
    adapter.tasks(SimpleNamespace(attempt=tmp_path, threads=2, role="seed_300"))
    result = adapter.load(tmp_path / "round9_tasks.json")
    assert result["status"] == "completed" and result["additional_inference"] is False
    assert result["role"] == "seed_300" and result["tasks"] == adapter.ref(tmp_path / "tasks.json")
    (tmp_path / "round9_tasks.json").unlink()
    monkeypatch.setattr(adapter.previous, "tasks", lambda *_: pytest.fail("completed tasks were recomputed"))
    adapter.tasks(SimpleNamespace(attempt=tmp_path, threads=2, role="seed_300"))
    assert adapter.load(tmp_path / "round9_tasks.json") == result


@pytest.mark.parametrize("arm", ["StaticBudget_BaseShape", "StaticBudget_SpatialShape"])
def test_actual_round8_age100_control_is_reused_without_inference(tmp_path, monkeypatch, arm):
    campaign = Path("cases/turbulent_combustion/runs/coherence_adaptive_repair/round_9")
    if not campaign.exists():
        pytest.skip("optional local campaign evidence unavailable")
    def scratch_attempt(_campaign, destination):
        destination.mkdir()
        return destination
    monkeypatch.setattr(adapter, "_attempt", scratch_attempt)
    attempt = tmp_path / arm
    adapter.reuse_control(SimpleNamespace(campaign=campaign, arm=arm, attempt=attempt))
    result = adapter.load(attempt / "reused_control.json")
    assert result["arm"] == arm and result["epoch"] == 100
    assert result["additional_inference"] is False and len(result["sample_ids"]) == 100
    assert set(result["banks"]) == {"native", "selected"}
    for key in ("field", "state_and_ph", "scale", "location", "relations"):
        assert adapter.checked(result[key]).is_file()
