"""Terminal checkpoint binding and recorded cost scopes do not invent evidence."""
import json
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from scripts.analysis import car_round11_closeout_readout as closeout


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))
    return path


def test_terminal_transfer_requires_literal_age_checkpoint_and_real_r11():
    terminal = {"kind": "round11", "arm": "recipe", "epoch": 1000,
                "checkpoint": {"sha256": "terminal"}}
    nominated = {**terminal, "epoch": 300, "checkpoint": {"sha256": "nominee"}}
    data = {"schema": "car_round11_learning_readout_v1", "status": "completed", "test_locked": True,
            "mode": "round11_development_review", "endpoints": [nominated, terminal]}
    assert closeout.terminal_validation(data, arm="recipe", epoch=1000,
                                        checkpoint={"sha256": "terminal"}) is terminal
    with pytest.raises(ValueError, match="literal age and checkpoint"):
        closeout.terminal_validation(data, arm="recipe", epoch=1000, checkpoint={"sha256": "nominee"})
    with pytest.raises(ValueError, match="literal age and checkpoint"):
        closeout.terminal_validation(data, arm="recipe", epoch=500, checkpoint={"sha256": "terminal"})
    with pytest.raises(ValueError, match="real R11"):
        closeout.terminal_validation({**data, "mode": "historical_qualification"}, arm="recipe", epoch=1000,
                                     checkpoint={"sha256": "terminal"})


def test_transfer_field_decisions_replace_legacy_ten_percent_limit():
    assessment = {"status": "completed", "members": 4, "split": "train", "field_order": ["field"],
                  "field_units": ["unknown"], "sample_ids": [f"train:{i}" for i in range(4)],
                  "per_condition_fields": {}}
    for side, ratio in (("SOURCE", 1.), ("candidate", 1.04)):
        assessment["per_condition_fields"][side] = [{"member_mse": [ratio],
            "ensemble_mean_mse": [.7*ratio], "unbiased_member_variance": [.4*ratio]} for _ in range(4)]
    field = closeout.summarize_member_fields(assessment, epsilon=.03)
    rows, decisions = closeout.member_decisions({"assessment": assessment}, field, allowance=.03)
    assert decisions["declared"]["point_limit"] == 1.03
    assert decisions["1.03"]["all_fields_pass"] is False
    assert decisions["1.05"]["all_fields_pass"] is True
    assert rows[0]["member_point_pass"] is False
    assert rows[0]["source"]["population_spread"] == pytest.approx(.3)
    assert rows[0]["candidate"]["member_rmse"] == pytest.approx(1.04**.5)
    changed = deepcopy(field)
    changed["fields"][0]["member_point_pass"] = True
    with pytest.raises(ValueError, match="cached TRAIN risk"):
        closeout.member_decisions({"assessment": assessment}, changed, allowance=.03)


def test_closed_costs_count_process_trees_once_and_exclude_inherited_source(tmp_path):
    campaign = tmp_path / "round11"
    ledger = write(campaign / "operations/gpu_ledger.json", {"schema": "car_gpu_ledger_v1", "active": {},
        "closed": [{"token": "failed_preparation", "seconds": 80., "phase": "preparation", "status": "failed"},
                   {"token": "learning", "seconds": 120., "phase": "learning", "status": "completed"}]})
    for token, user, system, status in (("failed_preparation", 2., 3., "failed"), ("learning", 20., 30., "completed")):
        write(campaign / f"operations/completions/{token}.json", {"schema": "car_round11_gpu_lease_v1",
            "token": token, "status": status, "child_user_cpu_seconds": user,
            "child_system_cpu_seconds": system, "seconds": 80. if status == "failed" else 120.})
    assessment = write(campaign / "assessment/validation/round11_assessment.json", {
        "schema": "car_round11_validation_assessment_v1", "status": "completed", "cpu_seconds": 90.,
        "cpu_inside_gpu_lease": True, "lease_token": "learning"})
    tasks = write(assessment.parent / "round11_tasks.json", {"schema": "car_round11_validation_tasks_v1",
        "status": "completed", "cpu_inside_gpu_lease": False, "cpu_seconds": None})
    write(tasks.parent / "task_result.json", {"cpu_seconds": 8., "wall_seconds": 4.})
    core = write(campaign / "assessment/transfer/result/receipt.json", {"status": "completed", "cpu_seconds": 10.})
    result = write(core.parent.parent / "transfer_result.json", {"schema": "car_round10_transfer_result_v1",
        "status": "completed", "cpu_seconds": 12., "cpu_inside_gpu_lease": False,
        "core_reused": False, "core_receipt": closeout.ref(core)})
    wrapper = write(result.parent / "round11_transfer.json", {"legacy_engine_result": closeout.ref(result)})
    position = write(result.parent / "position_readout.json", {"status": "completed", "cpu_inside_gpu_lease": False,
        "timing": {"cpu_seconds": 4.}})
    state = write(result.parent / "state_readout_timings/child.json", {"status": "completed",
        "cpu_inside_gpu_lease": False, "cpu_seconds": 6.})
    enclosing = write(campaign / "assessment/analysis/closeout/transfer_timing.json", {
        "status": "completed", "cpu_inside_gpu_lease": False, "cpu_seconds": 10.,
        "covers": [closeout.ref(position), closeout.ref(state)]})
    failed_cpu = write(campaign / "operations/preparation_failed.json", {"status": "failed",
        "cpu_seconds": 3., "cpu_inside_gpu_lease": False})
    inherited = write(tmp_path / "round10/cache/source/manifest.json", {"status": "completed",
        "cpu_seconds": 1000., "cpu_inside_gpu_lease": False})
    sequences = [write(campaign / f"operations/sequence{index}.json", {
        "schema": "car_round11_initial_sequence_v1", "status": "completed", "end_unix": end,
        "cpu_queue_tail_seconds": tail, "cpu_jobs": []}) for index, end, tail in ((1, 100., 40.), (2, 200., 5.))]
    cost = closeout.closed_costs(campaign, ledger, assessments=[assessment], tasks=[tasks], transfers=[wrapper],
        sequences=sequences, cpu_receipts=[enclosing, failed_cpu, inherited])
    assert cost["occupied_gpu_seconds"] == 200.
    assert cost["failed_preparation_seconds_known"] == 80.
    assert cost["cpu_gpu_enclosed_seconds_known"] == 55.
    assert cost["cpu_only_seconds_known"] == 33.
    assert cost["cpu_process_seconds_known"] == 88.
    assert cost["cpu_queue_tail_seconds"] is None and len(cost["initial_sequence_tails"]) == 2
    assert cost["excluded_historical_costs"][0]["receipt"] == closeout.ref(inherited)
    enclosed_assessment = next(row for row in cost["cpu_timings"] if row["kind"] == "validation_assessment")
    assert enclosed_assessment["covered_by_enclosing_timer"] and not enclosed_assessment["included"]
    legacy_clock = next(row for row in cost["cpu_timings"] if row["kind"] == "validation_tasks")
    assert legacy_clock["clock_source"] == closeout.ref(tasks.parent / "task_result.json")
    terminal = {"arm": "recipe", "epoch": 1000, "checkpoint": {"sha256": "terminal"}}
    tail = write(campaign / "operations/final_tail.json", {"schema": "car_round11_final_cpu_tail_v1",
        "status": "completed", "test_locked": True, "cpu_inside_gpu_lease": False,
        "terminal": terminal, "cpu_queue_tail_seconds": 13.5})
    final = closeout.closed_costs(campaign, ledger, sequences=sequences, final_cpu_tail=tail, terminal=terminal)
    assert final["cpu_queue_tail_seconds"] == 13.5
    assert final["final_cpu_tail"]["receipt"] == closeout.ref(tail)
    with pytest.raises(ValueError, match="same literal terminal"):
        closeout.closed_costs(campaign, ledger, final_cpu_tail=tail, terminal={**terminal, "epoch": 300})


def test_unknown_cost_clocks_remain_unknown_and_active_ledgers_are_rejected(tmp_path):
    campaign = tmp_path / "round11"
    ledger = write(campaign / "operations/ledger.json", {"schema": "car_gpu_ledger_v1", "active": {},
        "closed": [{"token": "unknown", "seconds": None, "phase": "preparation", "status": "failed"}]})
    unknown_cpu = write(campaign / "operations/unknown.json", {"status": "failed", "cpu_seconds": 7.})
    cost = closeout.closed_costs(campaign, ledger, cpu_receipts=[unknown_cpu])
    assert cost["occupied_gpu_seconds"] is None and cost["occupied_gpu_hours"] is None
    assert cost["cpu_process_seconds_known"] is None and cost["cpu_only_seconds_known"] is None
    assert cost["cpu_unknown_scope_seconds_known"] == 7.
    assert cost["cpu_queue_tail_seconds"] is None
    assert cost["phases_with_missing_clocks"] == ["preparation"]
    write(ledger, {"schema": "car_gpu_ledger_v1", "closed": [], "active": {"ongoing": {}}})
    with pytest.raises(ValueError, match="closed R11 ledger"):
        closeout.closed_costs(campaign, ledger)


def test_parallel_devices_sum_occupation_once_when_a_stage_is_adopted(tmp_path):
    campaign = tmp_path / "round11"
    rows = [{"token": token, "gpu_uuid": device, "phase": "learning", "status": "completed",
             "start_unix": 100., "end_unix": 200., "seconds": 100.}
            for token, device in (("inherited_five_percent", "device_zero"), ("fresh_three_percent", "device_one"))]
    ledger = write(campaign / "operations/gpu_ledger.json", {
        "schema": "car_gpu_ledger_v1", "active": {}, "closed": rows})
    completions = {}
    for index, row in enumerate(rows):
        completions[row["token"]] = write(campaign / f"operations/completions/{row['token']}.json", {
            "schema": "car_round11_gpu_lease_v1", **row, "child_user_cpu_seconds": 1.,
            "child_system_cpu_seconds": 1., "device": {"uuid": row["gpu_uuid"], "index": str(index),
                "name": f"Recorded accelerator {index}"}})
    sequences = []
    for arm, token, tail in (("five_percent", "inherited_five_percent", 5.), ("three_percent", "fresh_three_percent", 7.)):
        value = {"schema": "car_round11_initial_arm_sequence_v1", "status": "completed", "arm": arm,
            "end_unix": 200.+tail, "cpu_queue_tail_seconds": tail, "cpu_jobs": []}
        if arm == "five_percent":
            value["adopted_active_stage"] = {"completion": closeout.ref(completions[token]),
                "closed_lease_seconds": 100., "cost_charge": "existing closed lease only"}
        sequences.append(write(campaign / f"operations/sequences/{arm}/receipt.json", value))
    cost = closeout.closed_costs(campaign, ledger, sequences=sequences)
    assert cost["occupied_gpu_seconds"] == 200.  # Both occupied for the same100 elapsed seconds.
    assert cost["closed_lease_count"] == 2 and cost["cpu_gpu_enclosed_seconds_known"] == 4.
    assert cost["by_device"]["device_zero"]["occupied_gpu_seconds"] == 100.
    assert cost["by_device"]["device_one"]["occupied_gpu_seconds"] == 100.
    assert cost["by_device"]["device_zero"]["lease_tokens"] == ["inherited_five_percent"]
    assert cost["by_device"]["device_one"]["device_metadata"] == [
        {"uuid": "device_one", "index": "1", "name": "Recorded accelerator 1"}]
    assert {row["arm"] for row in cost["initial_sequence_tails"]} == {"five_percent", "three_percent"}
    assert [row["cpu_queue_tail_seconds"] for row in cost["initial_sequence_tails"]] == [5., 7.]
    assert cost["cpu_queue_tail_seconds"] is None  # Neither per-arm tail is the final campaign tail.
    damaged = closeout.load(completions["inherited_five_percent"])
    damaged["device"]["uuid"] = "device_one"
    write(completions["inherited_five_percent"], damaged)
    with pytest.raises(ValueError, match="device identities differ"):
        closeout.closed_costs(campaign, ledger, sequences=sequences)


def test_position_cache_accepts_only_the_qualified_shape_source_transition():
    from copy import deepcopy

    from phycoflow_reconstruction.coherence.families.topology.family import _pooled_source
    from phycoflow_reconstruction.coherence.observer_compatibility import _ROUND10_SHAPE
    current = {"panel": {"ids": [2, 7]}, "computation_sha256": {
        "shape": _pooled_source()["source_sha256"]["shape_compute.py"], "position": "unchanged"}}
    saved = deepcopy(current)
    saved["computation_sha256"]["shape"] = _ROUND10_SHAPE
    admitted, proof = closeout.inherited_position_binding(saved, current)
    assert admitted == saved and proof["all_other_binding_fields_equal"]
    assert proof["source_cache_rewritten"] is False
    assert closeout.inherited_position_binding(current, current) == (current, None)
    for path, value in (("shape", "unqualified"), ("position", "changed")):
        damaged = deepcopy(saved); damaged["computation_sha256"][path] = value
        with pytest.raises(ValueError, match="outside the qualified Shape transition"):
            closeout.inherited_position_binding(damaged, current)
    damaged = deepcopy(saved); damaged["panel"]["ids"] = [7, 2]
    with pytest.raises(ValueError, match="outside the qualified Shape transition"):
        closeout.inherited_position_binding(damaged, current)


def test_missing_child_position_reuses_pinned_source_and_existing_numerical_helpers(tmp_path, monkeypatch):
    attempt, cache = tmp_path / "round11/assessment/terminal", tmp_path / "round10/cache/source"
    ids = ["train:2", "train:7"]
    identity = {"path": "frozen", "sha256": "scientific"}
    plan = {"campaign_round": 11, "label": "terminal", "epoch": 1000, "spec": identity,
            "checkpoint": {"sha256": "checkpoint"}, "source_selected": identity,
            "source_baseline": identity, "position_fit": identity}
    spec = {"run_config": {"sha256": "config"}, "source_native_receipt": identity}
    plan_path = write(attempt / "plan.json", plan)
    bank_paths = {support: write(attempt / f"{support}.json", {}) for support in ("native", "selected")}
    bank_refs = {support: closeout.ref(path) for support, path in bank_paths.items()}
    write(attempt / "generation_result.json", {"status": "completed", "plan": closeout.ref(plan_path), "banks": bank_refs})
    score = {f"shape.{kind}.{category}.{term}": value for kind in ("self", "mutual")
             for category in ("finite", "essential") for term, value in (("attraction", .2), ("separation", .05))}
    score["shape"] = .6
    assessment = {"status": "completed", "test_locked": True, "split": "train", "members": 4,
        "sample_ids": ids, "spec": identity, "source_native": identity, "source_selected": identity,
        "source_baseline": identity, "child_native": bank_refs["native"], "child_selected": bank_refs["selected"],
        "per_condition_scores": {side: [score, score] for side in ("SOURCE", "candidate")}}
    assessment_path = write(attempt / "result/assessment.json", assessment)
    write(attempt / "transfer_result.json", {"status": "completed", "plan": closeout.ref(plan_path),
                                           "assessment": closeout.ref(assessment_path)})
    binding = {"query_batches": ["frozen"]}
    manifest_path = write(cache / "manifest.json", {"schema": "car_round10_transfer_source_position_cache_v1",
        "status": "completed", "test_locked": True, "split": "train", "members": 4, "sample_ids": ids,
        "binding": binding, "location_unit": 2., "files_sha256": ["row2", "row7"]})
    source_ref = closeout.ref(manifest_path)
    shape = SimpleNamespace(position=SimpleNamespace(unit=2.))
    monkeypatch.setattr(closeout.legacy.transfer_engine, "context", lambda path: (plan, spec, {"sample_ids": ids, "query_indices": [0]}, {}))
    monkeypatch.setattr(closeout.legacy.transfer_engine.engine, "verify_bank", lambda path, *args: (
        path, {"checkpoint_sha256": "checkpoint", "run_config_sha256": "config"}))
    monkeypatch.setattr(closeout.position, "load_frozen_observer", lambda *args: ({}, shape, {}, [], [], {"self": .5, "mutual": .5}))
    monkeypatch.setattr(closeout.position, "cache_binding", lambda *args: binding)
    ph = closeout.position.historical_ph(score)
    triplet = {kind: torch.tensor([1., .2, .8]) for kind in ("self", "mutual")}
    source_scores = closeout.position.pack_components(ph, triplet, triplet, 2.)
    monkeypatch.setattr(closeout.position, "cached_row", lambda cache, manifest, index, sid: {
        "matched_identity": {support: sid for support in ("native", "selected")},
        "selected_target": f"selected:{sid}", "native_target": f"native:{sid}", "source_scores": source_scores})
    monkeypatch.setattr(closeout.position, "read_row", lambda path, receipt, index: {
        "sample_id": ids[index], "members_model": [torch.tensor([float(index)]) for _ in range(4)]})
    monkeypatch.setattr(closeout.position, "verify_selected_reference", lambda *args: None)
    monkeypatch.setattr(closeout.position, "row_identity", lambda row: row["sample_id"])
    monkeypatch.setattr(closeout.position, "native_mapping", lambda *args: "fixed_mapping")
    monkeypatch.setattr(closeout.position, "sparse_raster", lambda value, *args: value)
    monkeypatch.setattr(closeout.position, "native_raster", lambda value, *args: value)
    calls = []
    def features(shape, members, target, queries, weights, *, target_features):
        assert len(members) == 4
        calls.append(target_features)
        return triplet
    monkeypatch.setattr(closeout.position, "feature_triplet", features)
    monkeypatch.setattr(closeout.position, "build_source_cache", lambda *args: pytest.fail("SOURCE must never be rebuilt"))
    closeout.child_position(attempt, source_ref)
    result = closeout.load(attempt / "position_readout.json")
    assert calls == ["selected:train:2", "native:train:2", "selected:train:7", "native:train:7"]
    assert result["source_cache_created"] is False and result["additional_inference"] is False
    assert result["inputs"]["source_cache"] == source_ref and closeout.ref(manifest_path) == source_ref
    assert result["records"][0]["models"]["candidate"] == source_scores
    closeout.child_position(attempt, source_ref)
    assert len(calls) == 4  # A completed child companion is consumed, never rewritten.
