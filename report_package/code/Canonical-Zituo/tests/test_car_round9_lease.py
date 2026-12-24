"""Round 9 reserves concurrent work against both explicit resource ceilings."""
import json
from copy import deepcopy

import pytest

from scripts.posttraining.lease_car_round9 import acquire, exposure_closeout
from scripts.posttraining.run_car_round9 import ref


def reserve(state, **changes):
    args={"token": "trajectory","device": {"uuid":"runtime-device"},"phase": "learning",
              "duration": 3600,"epochs": 100,"now": 0}
    args.update(changes)
    acquire(state, **args)


def test_active_gpu_reservations_count_in_full():
    state={"closed":[],"active":{}}
    reserve(state,duration=71*3600)
    before=deepcopy(state)
    with pytest.raises(ValueError,match="72 GPU-hour"):
        reserve(state,token="another",device={"uuid":"second-device"},duration=7200)
    assert state == before


def test_failed_jobs_still_count_epoch_reservations():
    state={"closed":[{"token": "failed","phase": "learning","seconds": 1,"epoch_exposures": 2600}],"active":{}}
    with pytest.raises(ValueError,match="2,630"):
        reserve(state,epochs=31)


def test_preparation_has_separate_time_and_exposure_caps():
    state={"closed":[],"active":{}}
    with pytest.raises(ValueError,match="six GPU-hour"):
        reserve(state,phase="preparation",duration=7*3600,epochs=0)
    with pytest.raises(ValueError,match="30-epoch"):
        reserve(state,phase="preparation",epochs=31)


def test_same_device_cannot_have_two_writers():
    state={"closed":[],"active":{}}
    reserve(state)
    with pytest.raises(ValueError,match="owned lease"):
        reserve(state,token="duplicate")


def exposure_fixture(tmp_path, monkeypatch, *, start=0, end=1200, target=500):
    from phycoflow_reconstruction.training import run_store

    monkeypatch.setattr(run_store, "load_project_checkpoint", lambda path: json.loads(path.read_text()))
    campaign = tmp_path / "round_9"
    arm = "ProgressiveBudget_BaseShape"
    run = campaign / f"runs/formal/{arm}/run"
    output = campaign / f"operations/trajectories/{arm}/Attempt"
    for path in (run / "checkpoints", output, campaign / "configs"):
        path.mkdir(parents=True, exist_ok=True)
    def write(path, payload):
        path.write_text(json.dumps(payload))
    matrix = campaign / "configs/run_matrix.json"
    write(matrix, {"schema": "car_round9_run_matrix_v1", "test_locked": True, "steps_per_epoch": 12,
                   "arms": {arm: {"initial_age": 0, "final_age": 500}}})
    last = run / "checkpoints/last.pt"
    snapshot = run / "checkpoints/round9_epoch_100_rolling.pt"
    write(last, {"global_step": end})
    snapshot.write_bytes(last.read_bytes())
    segment = output / "training_epoch_100.json"
    write(segment, {"schema": "car_round9_training_result_v1", "lease_token": "lease-id",
                    "arm": arm, "test_locked": True, "run_dir": str(run), "start_step": start,
                    "global_step": end, "checkpoint": ref(snapshot)})
    path = output / "receipt.json"
    record = {"schema": "car_round9_trajectory_v2", "arm": arm, "lease_token": "lease-id",
              "status": "failed_or_paused", "test_locked": True, "training_in_flight": False,
              "start_step": start, "start_age": start / 12, "target_age": target,
              "steps_per_epoch": 12, "matrix": ref(matrix), "run_dir": str(run),
              "latest_checkpoint": ref(last), "training_segments": [ref(segment)]}
    write(path, record)
    return campaign, path, record, segment, last


def test_interrupted_trajectory_charges_saved_progress_and_leaves_resume_budget(tmp_path, monkeypatch):
    campaign, path, _record, _segment, _last = exposure_fixture(tmp_path, monkeypatch)
    closeout = exposure_closeout(campaign, path, token="lease-id", reservation=500)
    assert closeout["charged_epoch_exposures"] == 100
    assert closeout["exposure_accounting"] == "validated saved-step actual"
    state = {"closed": [{"token": "first", "phase": "learning", "seconds": 1,
                         "epoch_exposures": closeout["charged_epoch_exposures"]},
                        {"token": "other", "phase": "learning", "seconds": 1, "epoch_exposures": 1900}],
             "active": {}}
    reserve(state, epochs=400)
    assert sum(row["epoch_exposures"] for row in state["closed"]) + 400 == 2400


def test_partial_epoch_is_charged_exactly_and_replayed_steps_charge_again(tmp_path, monkeypatch):
    campaign, path, _record, _segment, _last = exposure_fixture(tmp_path, monkeypatch, start=1200, end=1323)
    first = exposure_closeout(campaign, path, token="lease-id", reservation=400)
    second = exposure_closeout(campaign, path, token="lease-id", reservation=400)
    assert first["charged_epoch_exposures"] == pytest.approx(123 / 12)
    assert first["charged_epoch_exposures"] + second["charged_epoch_exposures"] == pytest.approx(246 / 12)


def test_versioned_seed_matrix_retains_exact_saved_exposure_accounting(tmp_path, monkeypatch):
    campaign, path, record, segment, _last = exposure_fixture(tmp_path, monkeypatch)
    old_arm = record["arm"]
    seed_arm = "SecondSeed_ProgressiveBudget_BaseShape"
    old_run = campaign / f"runs/formal/{old_arm}"
    new_run = campaign / f"runs/formal/{seed_arm}"
    old_run.rename(new_run)
    output = campaign / f"operations/trajectories/{seed_arm}/Attempt"
    output.parent.mkdir()
    path.parent.rename(output)
    path, segment = output / path.name, output / segment.name
    run = new_run / "run"
    matrix = campaign / "configs/run_matrix_second_seed_v2.json"
    matrix.write_text(json.dumps({"schema": "car_round9_run_matrix_v1", "test_locked": True,
                                 "steps_per_epoch": 12,
                                 "arms": {seed_arm: {"initial_age": 0, "final_age": 300}}}))
    value = json.loads(segment.read_text())
    value.update(arm=seed_arm, run_dir=str(run),
                 checkpoint=ref(run / "checkpoints/round9_epoch_100_rolling.pt"))
    segment.write_text(json.dumps(value))
    record.update(arm=seed_arm, run_dir=str(run), target_age=300, matrix=ref(matrix),
                  latest_checkpoint=ref(run / "checkpoints/last.pt"), training_segments=[ref(segment)])
    path.write_text(json.dumps(record))
    result = exposure_closeout(campaign, path, token="lease-id", reservation=300)
    assert result["charged_epoch_exposures"] == 100
    assert result["exposure_accounting"] == "validated saved-step actual"

    outside = campaign / "operations/run_matrix_second_seed_v2.json"
    outside.write_bytes(matrix.read_bytes())
    record["matrix"] = ref(outside)
    path.write_text(json.dumps(record))
    result = exposure_closeout(campaign, path, token="lease-id", reservation=300)
    assert result["charged_epoch_exposures"] == 300
    assert "frozen matrix" in result["exposure_validation_error"]


@pytest.mark.parametrize("failure", ["wrong_token", "in_flight", "changed_checkpoint", "missing_segment",
                                      "changed_start", "too_small_reservation", "wrong_arm", "running",
                                      "unfrozen_segment"])
def test_unknown_or_mismatched_progress_keeps_full_reservation(tmp_path, monkeypatch, failure):
    campaign, path, record, segment, last = exposure_fixture(tmp_path, monkeypatch)
    token, reservation = "lease-id", 500
    if failure == "wrong_token":
        token = "other"
    elif failure == "in_flight":
        record["training_in_flight"] = True
    elif failure == "changed_checkpoint":
        last.write_text(json.dumps({"global_step": 1201}))
    elif failure == "missing_segment":
        segment.unlink()
    elif failure == "changed_start":
        record["start_age"] = 10
    elif failure == "too_small_reservation":
        reservation = 99
    elif failure == "wrong_arm":
        record["arm"] = "ProgressiveBudget_SpatialShape"
    elif failure == "running":
        record["status"] = "running"
    elif failure == "unfrozen_segment":
        result = json.loads(segment.read_text())
        result["checkpoint"] = ref(last)
        segment.write_text(json.dumps(result))
        record["training_segments"] = [ref(segment)]
    path.write_text(json.dumps(record))
    result = exposure_closeout(campaign, path, token=token, reservation=reservation)
    assert result["charged_epoch_exposures"] == reservation
    assert result["exposure_accounting"] == "conservative full reservation"
    assert result.get("exposure_validation_error")
