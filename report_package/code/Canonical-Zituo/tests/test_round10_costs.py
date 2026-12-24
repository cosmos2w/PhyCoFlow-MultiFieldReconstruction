"""Small accounting fixtures for GPU leases and CPU-only transfer work."""

import json

import pytest

from scripts.analysis.car_round10_learning_readout import costs


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))
    return path


def fixture_campaign(tmp_path, *, core_reused=False):
    campaign = tmp_path / "campaign"
    save(campaign / "operations/gpu_ledger.json", {
        "closed": [{"token": "one", "phase": "learning", "seconds": 100., "status": "completed"}],
        "active": {"two": {"max_seconds": 300.}},
    })
    save(campaign / "operations/completions/one.json", {
        "status": "completed", "seconds": 100., "child_user_cpu_seconds": 5., "child_system_cpu_seconds": 1.,
    })
    inside = save(campaign / "assessment/inside.json", {
        "schema": "car_round10_validation_assessment_v1", "status": "completed", "cpu_seconds": 2.,
        "wall_seconds": 4., "cpu_inside_gpu_lease": True, "lease_token": "one",
    })
    outside = save(campaign / "assessment/outside.json", {
        "schema": "car_round10_validation_assessment_v1", "status": "completed", "cpu_seconds": 3.,
        "wall_seconds": 6., "cpu_inside_gpu_lease": False,
    })
    unknown = save(campaign / "assessment/unknown_task.json", {
        "schema": "car_round10_validation_tasks_v1", "status": "completed", "cpu_seconds": 7.,
        "wall_seconds": 8.,
    })
    save(campaign / "operations/Source_TRAIN800_Transfer_Cache_v1/receipt.json", {
        "schema": "car_round10_cpu_job_result_v1", "status": "completed", "cpu_seconds": 11., "wall_seconds": 9.,
    })
    cache = save(campaign / "cache/source/manifest.json", {"timing": {"cpu_seconds": 100., "wall_seconds": 90.}})
    save(cache.parent / "state_ars_train800_v1.json", {"status": "completed"})
    attempt = campaign / "assessment/transfer"
    core = save(attempt / "result/receipt.json", {"status": "completed", "cpu_seconds": 23., "wall_seconds": 20.})
    transfer = save(attempt / "transfer_result.json", {
        "schema": "car_round10_transfer_result_v1", "status": "completed", "cpu_seconds": 13., "wall_seconds": 12.,
        "core_reused": core_reused, "core_receipt": {"path": str(core)},
    })
    save(attempt / "position_readout.json", {
        "status": "completed", "source_cache_created": False, "inputs": {"source_cache": {"path": str(cache)}},
        "timing": {"cpu_seconds": 17., "wall_seconds": 15.},
    })
    save(attempt / "state_readout_timings/first.json", {
        "status": "completed", "requested": ["candidate"], "cpu_seconds": 19., "wall_seconds": 16.,
        "cpu_inside_gpu_lease": False,
    })
    return campaign, inside, outside, unknown, transfer


def test_costs_count_nonoverlapping_processes_and_separate_gpu_occupation(tmp_path):
    campaign, inside, outside, unknown, transfer = fixture_campaign(tmp_path)
    result = costs(campaign, [inside, outside], [unknown], [transfer, transfer])
    assert result["occupied_gpu_seconds"] == 100.
    assert result["active_reserved_seconds"] == 300.
    assert result["cpu_gpu_enclosed_seconds_known"] == 6.  # Includes the two-second inside assessment.
    assert result["cpu_only_seconds_known"] == 3. + 11. + 13. + 17. + 19.
    assert result["cpu_process_seconds_known"] == 69.
    assert result["cpu_unknown_scope_seconds_known"] == 7.
    assert result["cpu_scope_unknown_receipts"] == 1 and result["cpu_missing_receipts"] == 0
    assert not any(row["kind"] == "transfer_source_position_partial" for row in result["cpu_timings"])
    assert len([row for row in result["cpu_timings"] if row["kind"] == "transfer_core_and_summary"]) == 1
    assert next(row for row in result["cpu_timings"] if row["receipt"] == str(inside))["covered_by_lease"]


def test_reused_core_and_failed_or_missing_state_costs_remain_visible(tmp_path):
    campaign, inside, outside, unknown, transfer = fixture_campaign(tmp_path, core_reused=True)
    timing_path = transfer.parent / "state_readout_timings/first.json"
    save(timing_path, {"status": "failed", "cpu_seconds": 19., "wall_seconds": 16., "cpu_inside_gpu_lease": False})
    source_job = campaign / "operations/Source_TRAIN800_Transfer_Cache_v1/receipt.json"
    source_job.unlink()
    result = costs(campaign, [inside, outside], [unknown], [transfer])
    assert result["cpu_process_seconds_known"] == 6. + 3. + 13. + 23. + 17. + 19. + 100.
    assert result["cpu_missing_receipts"] == 2  # Missing whole SOURCE job and independently untimed SOURCE State.
    assert any(row["kind"] == "transfer_state" and row["status"] == "failed" for row in result["cpu_timings"])
    assert any(row["kind"] == "transfer_reused_core" and row["cpu_seconds"] == 23. for row in result["cpu_timings"])

    position = transfer.parent / "position_readout.json"
    item = json.loads(position.read_text())
    item["source_cache_created"] = True
    save(position, item)
    result = costs(campaign, [inside, outside], [unknown], [transfer])
    assert result["cpu_process_seconds_known"] == pytest.approx(6. + 3. + 13. + 23. + 17. + 19.)
    assert not any(row["kind"] == "transfer_source_position_partial" for row in result["cpu_timings"])


def test_missing_ledger_and_legacy_core_flag_do_not_hide_other_known_costs(tmp_path):
    campaign, inside, outside, unknown, transfer = fixture_campaign(tmp_path)
    (campaign / "operations/gpu_ledger.json").unlink()
    data = json.loads(transfer.read_text())
    del data["core_reused"]
    save(transfer, data)
    result = costs(campaign, [inside, outside], [unknown], [transfer])
    assert result["status"] == "unavailable" and result["occupied_gpu_seconds"] is None
    assert result["cpu_gpu_enclosed_seconds_known"] == 2.  # Partial observed stage; lease total unavailable.
    assert result["cpu_only_seconds_known"] == 63.
    assert result["transfer_core_reuse_unknown"] == [str(transfer)]
