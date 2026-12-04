"""Affected admission and recording seams for the bounded R11 extension.

Late-clock fixtures exercise real process saves and ordered append, not mature
model learning. Unchanged production action/gradient qualifications are reused.
"""

import json
from argparse import Namespace
from copy import deepcopy
from pathlib import Path

import pytest

from scripts.posttraining import car_round11_extension as extension


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")
    return path


@pytest.fixture
def authorized(tmp_path):
    campaign = tmp_path / "round_11"
    run = campaign / "runs/formal" / extension.ARM / "retained_run"
    checkpoint = run / "checkpoints/round11_epoch_1000_rolling.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"literal last epoch1000 state")
    (run / "checkpoints/last.pt").write_bytes(checkpoint.read_bytes())
    saved = run / "resolved_config.yaml"
    saved.write_text("optimization: {epochs: 300}\nruntime: {plot_every_steps: 10}\n")
    prepared = campaign / "configs/selected03.yaml"
    prepared.parent.mkdir(parents=True)
    prepared.write_bytes(saved.read_bytes())
    original = {"schema": "car_round11_run_matrix_v1", "test_locked": True,
        "steps_per_epoch": 12, "validation_count": 100, "validation_members": 4,
        "checkpoint_ages": [100, 300, 500, 1000], "maximum_selected_endpoint_epoch": 1000,
        "arms": {extension.ARM: {"config": extension.reference(prepared),
            "relative_member_mse_allowance": .03, "maximum_selected_age": 1000},
            "Progressive100_MemberMSE05_BaseShape": {"relative_member_mse_allowance": .05}}}
    matrix = write(campaign / "configs/run_matrix.json", original)
    extended = write(campaign / "configs/extension_matrix.json", extension.extension_matrix(original))
    selected = write(campaign / "operations/selected_continuation.json", {
        "selected_arm": extension.ARM, "run_dir": str(run), "matrix": extension.reference(matrix), "test_locked": True})
    source = {"schema": "car_round11_training_result_v1", "arm": extension.ARM,
        "run_dir": str(run), "target_epoch": 1000, "reporting_epoch": 1000, "global_step": 12000,
        "target_reached": True, "disposition": "target_reached", "test_locked": True,
        "checkpoint": extension.reference(checkpoint), "saved_config": extension.reference(saved),
        "prepared_config": extension.reference(prepared), "matrix": extension.reference(matrix)}
    source_path = write(campaign / "operations/completed1000.json", source)
    code = campaign / "sources/code/Qualified_InitialComparison_v1"
    code.mkdir(parents=True)
    science = code / "scientific_trainer.py"
    science.write_text("# unchanged qualified scientific implementation\n")
    capsule = write(code / "execution_receipt.json", {"status": "frozen", "code_root": str(code),
        "files": [{"path": science.name, "sha256": extension.reference(science)["sha256"]}]})
    operations = campaign / "operations/Extension1500_v1/frozen_operations"
    operations.mkdir(parents=True)
    for name in extension.FILES:
        (operations / name).write_text("# bounded operational adapter " + name + "\n")
    evidence = write(campaign / "operations/authorization_evidence.json", {"user_authorized": True})
    authorization = write(campaign / "operations/Extension1500_v1/authorization.json", {
        "schema": "car_round11_extension1500_authorization_v1", "status": "authorized",
        "selected_arm": extension.ARM, "start_epoch": 1000, "review_epoch": 1250, "through_epoch": 1500,
        "run_dir": str(run), "training_result": extension.reference(source_path),
        "start_checkpoint": source["checkpoint"], "saved_config": source["saved_config"],
        "original_matrix": extension.reference(matrix), "extension_matrix": extension.reference(extended),
        "selected_continuation": extension.reference(selected), "code_receipt": extension.reference(capsule),
        "operational_root": str(operations), "operational_code": {name: extension.reference(operations / name)
                                                         for name in extension.FILES},
        "reason": "User-authorized unchanged last1000 continuation, bounded at1500.",
        "evidence": [extension.reference(evidence)], "reservations_seconds": extension.RESERVATIONS,
        "test_locked": True})
    return {"campaign": campaign, "run": run, "source": source, "source_path": source_path,
        "authorization": authorization, "original": original,
        "contract": extension.validate_extension(campaign, authorization)}


def completed(fixture, epoch):
    contract = fixture["contract"]
    checkpoint = fixture["run"] / f"checkpoints/epoch_{epoch}.pt"
    checkpoint.write_bytes(f"literal completed state at{epoch}".encode())
    return dict(fixture["source"], target_epoch=epoch, reporting_epoch=epoch,
        global_step=epoch * 12, checkpoint=extension.reference(checkpoint),
        matrix=contract["extension_matrix"], extension_authorization=contract["authorization"])


def test_extension_preserves_original_matrix_configuration_and_exact_start(authorized):
    contract = authorized["contract"]
    matrix = extension.load(extension.checked(contract["extension_matrix"]))
    assert extension.load(extension.checked(contract["original_matrix"])) == authorized["original"]
    assert set(matrix["arms"]) == {extension.ARM}
    assert matrix["arms"][extension.ARM]["config"] == authorized["source"]["prepared_config"]
    assert matrix["checkpoint_ages"] == [100, 300, 500, 1000, 1250, 1500]
    assert extension.validate_segment(contract, authorized["source"], 1250,
        checkpoint_ref=extension.reference(authorized["run"] / "checkpoints/last.pt")) == 1000
    with pytest.raises(ValueError, match="preceding milestone"):
        extension.validate_segment(contract, authorized["source"], 1500)


@pytest.mark.parametrize("mutation", ["through_epoch", "matched_panel", "scientific_capsule", "operational_adapter"])
def test_changed_authorization_panel_or_code_is_refused(authorized, mutation):
    path = authorized["authorization"]
    value = extension.load(path)
    if mutation == "through_epoch":
        value["through_epoch"] = 1501
    elif mutation == "matched_panel":
        matrix = Path(value["extension_matrix"]["path"])
        changed = extension.load(matrix)
        changed["validation_count"] = 99
        write(matrix, changed)
        value["extension_matrix"] = extension.reference(matrix)
    elif mutation == "scientific_capsule":
        (Path(authorized["contract"]["code_root"]) / "scientific_trainer.py").write_text("changed science")
    else:
        Path(next(iter(value["operational_code"].values()))["path"]).write_text("changed adapter")
    write(path, value)
    with pytest.raises(ValueError):
        extension.validate_extension(authorized["campaign"], path)


def test_both_new_milestones_require_literal_age_arm_checkpoint_and_authorization(authorized):
    contract = authorized["contract"]
    first, terminal = completed(authorized, 1250), completed(authorized, 1500)
    assert extension.validate_segment(contract, first, 1500) == 1250
    extension.validate_endpoint(contract, first, 1250)
    extension.validate_endpoint(contract, terminal, 1500)
    for altered in (dict(first, arm="Progressive100_MemberMSE05_BaseShape"),
                    dict(first, global_step=14999), dict(first, target_reached=False),
                    dict(first, extension_authorization={"path": "other", "sha256": "other"}),
                    dict(first, checkpoint=authorized["source"]["checkpoint"], target_epoch=300)):
        with pytest.raises(ValueError):
            extension.validate_endpoint(contract, altered, 1250)
    with pytest.raises(ValueError, match="preceding milestone"):
        extension.validate_segment(contract, dict(authorized["source"], target_epoch=300), 1250)
    (authorized["run"] / "checkpoints/last.pt").write_bytes(b"different current partial state")
    with pytest.raises(ValueError, match="current checkpoint differs"):
        extension.validate_segment(contract, authorized["source"], 1250,
            checkpoint_ref=extension.reference(authorized["run"] / "checkpoints/last.pt"))


@pytest.mark.parametrize("epoch", [True, False, 1000, 1249, 1501, 2000])
def test_unsupported_horizons_are_refused_before_admission_or_scientific_import(monkeypatch, epoch):
    from scripts.posttraining import run_car_round11_extension as runner
    monkeypatch.setattr(runner, "validate_extension", lambda *_: pytest.fail("admission reached"))
    with pytest.raises(ValueError, match="hard stop at 1500"):
        runner.run(Namespace(stop_epoch=epoch))


def test_explicit_partial_recovery_admits_exact_step_and_refuses_changed_current_or_rewind(authorized):
    contract = authorized["contract"]
    checkpoint = authorized["run"] / "checkpoints/partial_extension.pt"
    checkpoint.write_bytes(b"current exact partial state12007")
    rolling = authorized["run"] / "checkpoints/last.pt"
    rolling.write_bytes(checkpoint.read_bytes())
    retained = dict(authorized["source"], target_epoch=1250, target_reached=False,
        disposition="budget_paused", global_step=12007, reporting_epoch=12007 / 12,
        checkpoint=extension.reference(checkpoint), matrix=contract["extension_matrix"])
    state_path = write(authorized["campaign"] / "operations/Extension1500_v1/retained.json", retained)
    decision = {"schema": "car_round11_extension1500_recovery_decision_v1",
        "authorization": contract["authorization"], "previous_training_result": extension.reference(authorized["source_path"]),
        "retained_state": extension.reference(state_path), "checkpoint": retained["checkpoint"],
        "run_dir": contract["run_dir"], "target_epoch": 1250, "reason": "Diagnosed interruption; exact retained state.",
        "evidence": [contract["authorization"]], "test_locked": True}
    path = write(authorized["authorization"].parent / "recovery.json", decision)
    assert extension.validate_recovery(contract, path, extension.reference(authorized["source_path"]), 1250) == 12007
    rolling.write_bytes(b"a later current state; do not rewind")
    with pytest.raises(ValueError, match="never rewind"):
        extension.validate_recovery(contract, path, extension.reference(authorized["source_path"]), 1250)
    rolling.write_bytes(checkpoint.read_bytes())
    retained.update(global_step=11999, reporting_epoch=11999 / 12)
    write(state_path, retained)
    decision["retained_state"] = extension.reference(state_path)
    write(path, decision)
    with pytest.raises(ValueError, match="authorized segment"):
        extension.validate_recovery(contract, path, extension.reference(authorized["source_path"]), 1250)


def test_validation_prepare_reuses_frozen_prepare_without_age_aliases(monkeypatch, authorized):
    from scripts.posttraining import assess_car_round11 as frozen
    from scripts.posttraining import assess_car_round11_extension as adapter
    args = Namespace(campaign=authorized["campaign"], training_result=authorized["source_path"],
                     attempt=authorized["campaign"] / "assessment/new1250")
    monkeypatch.setattr(adapter, "admission", lambda value: (authorized["contract"], completed(authorized, 1250)))
    seen = []
    monkeypatch.setattr(frozen, "prepare", lambda value: seen.append(vars(value)))
    adapter.prepare(args)
    assert seen == [{"campaign": args.campaign, "training_result": args.training_result,
                         "attempt": args.attempt, "epoch": None, "checkpoint": None}]


def test_terminal_adapter_admits1500_and_refuses1250_before_bootstrap(monkeypatch, authorized):
    from scripts.posttraining import assess_car_round11_extension as adapter
    contract = deepcopy(authorized["contract"])
    contract["operational_code"][Path(adapter.__file__).name] = extension.reference(adapter.__file__)
    monkeypatch.setattr(adapter, "validate_extension", lambda *_: contract)
    calls = []
    monkeypatch.setattr(adapter, "bootstrap", lambda value: calls.append(value))
    result = write(authorized["authorization"].parent / "endpoint.json", completed(authorized, 1250))
    args = Namespace(campaign=authorized["campaign"], authorization=authorized["authorization"], training_result=result)
    with pytest.raises(ValueError, match="only to epoch 1500"):
        adapter.admission(args, terminal=True)
    assert not calls
    write(result, completed(authorized, 1500))
    assert adapter.admission(args, terminal=True)[1]["target_epoch"] == 1500
    assert calls == [contract]


def test_completed_recovery_is_reused_once_by_replay_and_remaining_reservations(authorized):
    from scripts.posttraining import sequence_car_round11_extension as sequence
    output = authorized["authorization"].parent / "retained_pipeline"
    name = "Selected03_Last1000_Through1500_fixture"
    prefix = f"{extension.ARM}_Epoch1250_{name}"
    write(output / f"{prefix}_training.json", dict(authorized["source"],
        target_epoch=1250, global_step=12007, target_reached=False))
    recovery = write(output / f"{prefix}_Recovery_previous_diagnosis_training.json",
                     completed(authorized, 1250))
    assert sequence.completed_training(output, prefix, 1250) == recovery
    generation = authorized["campaign"] / "assessment" / f"{prefix}_VALIDATION100/generation_result.json"
    write(generation, {"status": "completed"})
    assert sequence.remaining_reservation(output, authorized["campaign"], name) == (
        extension.RESERVATIONS["learning_each"] + extension.RESERVATIONS["validation_each"]
        + extension.RESERVATIONS["terminal_train"])
    marker = write(output / "epoch_1250_validation_completed.json", {
        "status": "completed", "epoch": 1250, "training_result": extension.reference(recovery)})
    duplicate = write(output / f"{prefix}_Recovery_other_diagnosis_training.json",
                      completed(authorized, 1250))
    assert sequence.completed_training(output, prefix, 1250) == recovery
    recovery.write_text(recovery.read_text() + " ")
    with pytest.raises(ValueError, match="immutable extension input"):
        sequence.completed_training(output, prefix, 1250)
    marker.unlink()
    with pytest.raises(ValueError, match="multiple completed"):
        sequence.completed_training(output, prefix, 1250)
    assert duplicate.exists()


def test_cached_task_adapter_reuses_same_native_bank_and_rejects_mismatched_result(monkeypatch, authorized):
    from scripts.posttraining import assess_car_round11 as frozen
    from scripts.posttraining import assess_car_round11_extension as adapter
    contract = deepcopy(authorized["contract"])
    contract["operational_code"][Path(adapter.__file__).name] = extension.reference(adapter.__file__)
    monkeypatch.setattr(adapter, "validate_extension", lambda *_: contract)
    monkeypatch.setattr(adapter, "bootstrap", lambda *_: None)
    monkeypatch.setattr(frozen, "_cpu_lease", lambda *_: None)
    monkeypatch.setattr(frozen.engine, "tasks", lambda *_: pytest.fail("cached task engine rerun"))
    attempt = authorized["campaign"] / "assessment/cached1250"
    attempt.mkdir(parents=True)
    endpoint = completed(authorized, 1250)
    result_path = write(attempt / "training.json", endpoint)
    native = write(attempt / "native_receipt.json", {"status": "completed"})
    plan = {"campaign_round": 11, "arm": extension.ARM, "epoch": 1250,
                "checkpoint": endpoint["checkpoint"], "round11_training_result": extension.reference(result_path)}
    write(attempt / "plan.json", plan)
    source = {"path": "immutable_source", "sha256": "source_hash"}
    monkeypatch.setattr(frozen.engine, "context", lambda *_: (plan, {"source_native_receipt": source}, {}, {}))
    write(attempt / "generation_result.json", {"status": "completed", "banks": {"native": extension.reference(native)}})
    tasks = {"status": "completed", "plan": extension.reference(attempt / "plan.json"),
                 "native_bank": extension.reference(native), "tasks": {"event": {"mean": .1}}}
    write(attempt / "task_result.json", tasks)
    args = Namespace(campaign=authorized["campaign"], authorization=authorized["authorization"],
                     attempt=attempt, threads=2, allow_enclosed_cpu=False)
    adapter.tasks(args)
    wrapper = extension.load(attempt / "round11_tasks.json")
    assert wrapper["epoch"] == 1250 and wrapper["members"] == 4
    assert wrapper["child_native"] == extension.reference(native)
    assert wrapper["source_native"] == source and wrapper["additional_inference"] is False
    tasks["native_bank"] = source
    write(attempt / "task_result.json", tasks)
    with pytest.raises(ValueError, match="matched cached extension endpoint"):
        adapter.tasks(args)


@pytest.mark.parametrize("boundary", [1000, 1250])
def test_late_extension_clock_preserves_saved_pi_lr_and_ordered_append(tmp_path, boundary):
    from test_round10_fidelity_schedule import (
        test_combined_schedules_fresh_process_save_reload_and_append,
    )

    # Reuse the real Adam/PI/RNG/typed recorder process fixture rather than
    # duplicate its state and accumulation comparisons. The cursor shift is
    # explicit; this is neither an R11 checkpoint nor a learning assessment.
    test_combined_schedules_fresh_process_save_reload_and_append(
        tmp_path, boundary, split_actions=7
    )
