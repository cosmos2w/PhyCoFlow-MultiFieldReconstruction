#!/usr/bin/env python3
"""Close cached R11 terminal TRAIN/VALIDATION evidence and recorded costs.

Missing child position/State companions use saved J4 banks on two CPU threads.
The exact inherited SOURCE cache is read-only; no model inference, checkpoint
nomination, TEST assessment or live-run discovery is performed.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

CODE = Path(__file__).resolve().parents[2]
ROOT = Path(os.environ.get("CAR_REPO_ROOT", CODE)).resolve()
sys.path[:0] = [str(CODE / "src"), str(CODE)]

import numpy as np
import torch

from phycoflow_reconstruction.evaluation.adaptive_campaign import atomic_json
from scripts.analysis import car_round10_learning_readout as legacy
from scripts.analysis import car_round10_transfer_position as position
from scripts.analysis import car_round11_learning_readout as learning
from scripts.analysis.car_round8_cached_summary import checked_ref, ref
from scripts.posttraining.car_round11_field_readout import summarize_member_fields


def load(path):
    return json.loads(Path(path).read_text())


def number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0


def inherited_transfer_cache(campaign):
    """Read the known completed R10 cache refs, without charging its creation."""
    inherited_path = campaign / "sources/inherited_inputs.json"
    inherited = load(inherited_path)
    if inherited.get("schema") != "car_round11_inherited_inputs_v1" or inherited.get("test_locked") is not True:
        raise ValueError("sealed R11 inherited inputs required")
    plan = checked_ref(inherited["historical_banks"]["R10_Base1000"])
    review_path = plan.parent.parent / "Review1000_v1/readout.json"
    review = load(review_path)
    transfer = review["transfer"]
    if transfer.get("status") != "completed" or review.get("test_locked") is not True:
        raise ValueError("completed inherited R10 transfer readout required")
    cache_ref = transfer["source_cache"]
    cache = checked_ref(cache_ref)
    states = [row["inputs"]["state"]["source"] for row in transfer["endpoints"]]
    if not states or any(value != states[0] for value in states):
        raise ValueError("one exact shared inherited SOURCE State companion required")
    state = checked_ref(states[0])
    if state != cache.parent / "state_ars_train800_v1.json":
        raise ValueError("inherited SOURCE State is outside its declared cache")
    return {"inherited": ref(inherited_path), "review": ref(review_path),
            "source_cache": cache_ref, "source_state": states[0]}


def terminal_validation(readout, *, arm, epoch, checkpoint):
    """A terminal fitting assessment cannot be substituted by an earlier nominee."""
    if (readout.get("schema") != "car_round11_learning_readout_v1" or readout.get("status") != "completed"
            or readout.get("test_locked") is not True or readout.get("mode") != "round11_development_review"):
        raise ValueError("completed real R11 VALIDATION readout required")
    matched = [row for row in readout["endpoints"] if row.get("kind") == "round11"
               and (row["arm"], row["epoch"]) == (arm, epoch)]
    if len(matched) != 1 or not legacy._same_ref(matched[0]["checkpoint"], checkpoint):
        raise ValueError("terminal TRAIN and VALIDATION must have the identical literal age and checkpoint")
    return matched[0]


def inherited_position_binding(saved, current):
    """Admit only the already qualified Shape source transition in old caches."""
    if saved == current:
        return saved, None
    from phycoflow_reconstruction.coherence.families.topology.family import _pooled_source
    from phycoflow_reconstruction.coherence.observer_compatibility import compatible_pooled_source
    now = _pooled_source()
    before = deepcopy(now)
    old_shape = saved.get("computation_sha256", {}).get("shape")
    before["source_sha256"]["shape_compute.py"] = old_shape
    expected = deepcopy(current)
    expected.setdefault("computation_sha256", {})["shape"] = old_shape
    if (saved != expected
            or current.get("computation_sha256", {}).get("shape") != now["source_sha256"]["shape_compute.py"]
            or not compatible_pooled_source(before, now)):
        raise ValueError("inherited SOURCE position binding differs outside the qualified Shape transition")
    return saved, {"definition": "existing compatible_pooled_source exact pinned transition",
        "saved_shape_sha256": old_shape, "current_shape_sha256": now["source_sha256"]["shape_compute.py"],
        "all_other_binding_fields_equal": True, "source_cache_rewritten": False}


def child_position(attempt, source_cache_ref):
    """Use unchanged R10 numerical helpers while reading its exact pinned cache.

    The original position module self-hashes into SOURCE cache bindings, so its
    bytes stay unchanged. Only the R11 cache-ownership boundary lives here.
    """
    output = attempt / "position_readout.json"
    if output.exists():
        return
    began, cpu = time.perf_counter(), time.process_time()
    plan, spec, panel, source = legacy.transfer_engine.context(attempt)
    generation, completed = load(attempt / "generation_result.json"), load(attempt / "transfer_result.json")
    assessment_path = checked_ref(completed["assessment"])
    assessment = load(assessment_path)
    if (plan.get("campaign_round") != 11 or generation.get("status") != "completed"
            or generation.get("plan") != ref(attempt / "plan.json")
            or completed.get("status") != "completed" or completed.get("plan") != generation["plan"]
            or assessment.get("status") != "completed" or assessment.get("test_locked") is not True
            or assessment.get("split") != "train" or assessment.get("members") != 4
            or assessment.get("sample_ids") != panel["sample_ids"]
            or assessment.get("spec") != plan["spec"]
            or assessment.get("source_native") != spec["source_native_receipt"]
            or assessment.get("source_selected") != plan["source_selected"]
            or assessment.get("source_baseline") != plan["source_baseline"]):
        raise ValueError("completed matching R11 TRAIN800 transfer core required")
    banks = {}
    for support in ("native", "selected"):
        bank_ref = generation["banks"][support]
        path, bank = legacy.transfer_engine.engine.verify_bank(checked_ref(bank_ref), spec, panel, source, support)
        if (assessment.get("child_" + support) != bank_ref
                or bank.get("checkpoint_sha256") != plan["checkpoint"]["sha256"]
                or bank.get("run_config_sha256") != spec["run_config"]["sha256"]):
            raise ValueError("cached child bank differs from the terminal transfer")
        banks[support] = (path, bank)
    fit, shape, state, batches, queries, weights = position.load_frozen_observer(plan, spec, panel, source)
    binding = position.cache_binding(plan, spec, source, fit, batches, weights)
    cache = checked_ref(source_cache_ref).parent
    inherited_binding, compatibility = inherited_position_binding(load(cache / "manifest.json")["binding"], binding)
    manifest = position.open_source_cache(cache, inherited_binding, panel, shape)
    query, records, mapping = torch.as_tensor(panel["query_indices"], dtype=torch.long), [], None
    with torch.no_grad():
        for index, sid in enumerate(panel["sample_ids"]):
            base = position.cached_row(cache, manifest, index, sid)
            native, selected = (position.read_row(*banks[support], index) for support in ("native", "selected"))
            position.verify_selected_reference(native, selected, query)
            if any(position.row_identity(row) != base["matched_identity"][support]
                   for support, row in (("native", native), ("selected", selected))):
                raise ValueError(f"candidate/reference row identity differs: {sid}")
            if mapping is None:
                mapping = position.native_mapping(native, shape)
            sparse_members = [position.sparse_raster(value, state, shape) for value in selected["members_model"]]
            native_members = [position.native_raster(value, mapping) for value in native["members_model"]]
            selected_values = position.feature_triplet(shape, sparse_members, None, queries, weights,
                                                       target_features=base["selected_target"])
            native_values = position.feature_triplet(shape, native_members, None, queries, weights,
                                                     target_features=base["native_target"])
            source_ph = position.historical_ph(assessment["per_condition_scores"]["SOURCE"][index])
            if any(not np.allclose(source_ph[kind], base["source_scores"][kind]["ph_ARS"], rtol=1e-6, atol=1e-8)
                   for kind in position.KINDS):
                raise ValueError(f"SOURCE PH differs from immutable cache: {sid}")
            child_ph = position.historical_ph(assessment["per_condition_scores"]["candidate"][index])
            candidate = position.pack_components(child_ph, selected_values, native_values, shape.position.unit)
            records.append({"sample_id": sid, "models": {"SOURCE": base["source_scores"], "candidate": candidate}})
    position.write(output, {"schema": "car_round10_transfer_position_v1", "status": "completed",
        "label": plan["label"], "epoch": plan["epoch"], "split": "train", "members": 4,
        "sample_ids": panel["sample_ids"], "location_unit": shape.position.unit, "kind_weights": weights,
        "records": records, "query_batches": binding["query_batches"],
        "queries": [{"category": q[0], "fields": q[1], "signs": q[2], "line": q[3], "weight": q[4]} for q in queries],
        "definition": "Unchanged R10 selected/native position A/R/S and half(PH+location/unit), J4 pair denominator12.",
        "inputs": {"plan": ref(attempt / "plan.json"), "assessment": ref(assessment_path),
                   "source_cache": source_cache_ref, "position_fit": plan["position_fit"], "script": ref(Path(__file__))},
        "source_cache_created": False, "additional_inference": False, "additional_persistence_calls": 0,
        "source_cache_binding_compatibility": compatibility,
        "test_locked": True, "cpu_inside_gpu_lease": False, "lease_token": None,
        "timing": {"wall_seconds": time.perf_counter() - began,
                   "cpu_seconds": time.process_time() - cpu, "threads": 2}})


def member_decisions(endpoint, field_companion, *, allowance):
    """Retain R11 limits and raw changes, rather than the legacy 1.10 decision."""
    expected = summarize_member_fields(endpoint["assessment"], epsilon=allowance)
    if expected != field_companion:
        raise ValueError("R11 field companion differs from the cached TRAIN risk records")
    rows = []
    for saved in field_companion["fields"]:
        row = deepcopy(saved)
        row["source"] = row.pop("SOURCE")
        for side in ("source", "candidate"):
            row[side]["population_spread"] = row[side]["member_spread_contribution"]
            row[side]["population_spread_rms"] = math.sqrt(row[side]["population_spread"])
        row["relative_comparison_defined"] = row["source"]["member_mse"] > learning.SOURCE_MSE_FLOOR
        if not row["relative_comparison_defined"]:
            row["member_ratio"] = row["member_ratio_interval_95"] = row["member_point_pass"] = None
        rows.append(row)
    ratios = [row["member_ratio"] for row in rows]
    decisions = {f"{1 + epsilon:.2f}": learning.point_limits(ratios, allowance=epsilon)
                 for epsilon in (.03, .05)}
    decisions["declared"] = learning.point_limits(ratios, allowance=allowance)
    return rows, decisions


def transfer_readout(campaign, validation_path, transfer_path, *, arm, epoch, cache_pins,
                     extension_authorization=None):
    campaign = Path(campaign).resolve(strict=True)
    contract = learning.extension_contract(campaign, extension_authorization)
    extended = contract is not None and arm == learning.extension.ARM and epoch == 1500
    if not Path(transfer_path).resolve(strict=True).is_relative_to(campaign / "assessment"):
        raise ValueError("terminal R11 transfer wrapper must belong to this campaign")
    wrapper = load(transfer_path)
    if (wrapper.get("schema") != "car_round11_transfer_result_v1" or wrapper.get("status") != "completed"
            or wrapper.get("test_locked") is not True or (wrapper.get("label"), wrapper.get("epoch")) != (arm, epoch)
            or arm not in learning.ALLOWANCES or (epoch not in (300, 500, 1000) and not extended)):
        raise ValueError("one selected completed R11 terminal transfer required")
    legacy_path = checked_ref(wrapper["legacy_engine_result"])
    result = load(legacy_path)
    plan_path = checked_ref(result["plan"])
    plan = load(plan_path)
    attempt = plan_path.parent
    if (plan.get("campaign_round") != 11 or not attempt.is_relative_to(campaign / "assessment")
            or (plan.get("label"), plan.get("epoch")) != (arm, epoch)):
        raise ValueError("literal R11 terminal transfer plan differs")
    readout = load(validation_path)
    if epoch > 1000:
        training = load(checked_ref(plan["training_result"]))
        authorization = learning.extension_endpoint(campaign, contract["authorization"], epoch=epoch,
            training=training, checkpoint=plan["checkpoint"])
        if (plan.get("extension_authorization") != authorization
                or readout.get("inputs", {}).get("extension_authorization") != authorization):
            raise ValueError("terminal transfer and VALIDATION must bind the same extension authorization")
    summary = terminal_validation(readout, arm=arm, epoch=epoch, checkpoint=plan["checkpoint"])
    validation = learning.load_endpoint(checked_ref(summary["receipt"]),
        **({"extension_authorization": contract["authorization"]} if contract else {}))
    torch.set_num_threads(2)
    source_state = checked_ref(cache_pins["source_state"])
    if source_state != checked_ref(cache_pins["source_cache"]).parent / "state_ars_train800_v1.json":
        raise ValueError("exact inherited SOURCE State companion required; it must not be recomputed")
    child_position(attempt, cache_pins["source_cache"])
    measured = {(arm, epoch): {"endpoint": validation}}
    out = legacy.transfer_readout([legacy_path], measured, [summary], threads=2,
                                 inherited_source_cache=cache_pins["source_cache"])
    endpoint = legacy.load_transfer(legacy_path, inherited_source_cache=cache_pins["source_cache"])
    child, decisions = member_decisions(endpoint, load(checked_ref(wrapper["field"])), allowance=learning.ALLOWANCES[arm])
    out["endpoints"][0].update(round11_receipt=ref(transfer_path), field_companion=wrapper["field"],
        member_point_decisions=decisions, declared_allowance=learning.ALLOWANCES[arm])
    out["endpoints"][0]["metrics"]["field"] = child
    for name in ("source_cache", "source_state"):
        checked_ref(cache_pins[name])
    out.update(schema="car_round11_transfer_readout_v1", test_locked=True, additional_inference=False,
        terminal={"arm": arm, "epoch": epoch, "checkpoint": plan["checkpoint"]},
        validation_readout=ref(validation_path), inherited_cache=cache_pins,
        nomination="This is the selected recipe's actual terminal TRAIN800 assessment; the preferred nominee may be earlier.")
    if contract:
        out["extension_authorization"] = contract["authorization"]
    return out


def closed_costs(campaign, ledger_path, *, assessments=(), tasks=(), transfers=(), sequences=(), cpu_receipts=(),
                 final_cpu_tail=None, terminal=None, extension_authorization=None):
    """Sum only recorded clocks, using enclosing process trees once."""
    campaign, ledger_path = Path(campaign).resolve(strict=True), Path(ledger_path).resolve(strict=True)
    contract = learning.extension_contract(campaign, extension_authorization)
    if terminal is not None and terminal.get("epoch", 0) > 1000:
        if contract is None or (terminal.get("arm"), terminal["epoch"]) != (learning.extension.ARM, 1500):
            raise ValueError("epoch-1500 closeout requires the selected03 extension authorization")
        checked_ref(terminal["checkpoint"])
    ledger = load(ledger_path)
    if ledger.get("schema") != "car_gpu_ledger_v1" or ledger.get("active"):
        raise ValueError("closed R11 ledger required; ongoing work is not a closeout cost snapshot")
    closed = ledger.get("closed", [])
    tokens = [row["token"] for row in closed]
    if len(tokens) != len(set(tokens)):
        raise ValueError("duplicate closed lease token")
    timings, seen, counted_leases, excluded, devices = [], set(), set(), [], {}
    extra = [(Path(path).resolve(strict=True), load(path)) for path in cpu_receipts]
    covered_paths = {checked_ref(value) for _, item in extra for value in item.get("covers", [])}

    def add(kind, path, item, *, scope=None, timing=None, covered=False, clock_source=None):
        path = Path(path).resolve()
        if path in seen:
            return
        seen.add(path)
        if not path.is_relative_to(campaign):
            excluded.append({"receipt": ref(path), "reason": "inherited historical cost is outside R11"})
            return
        timing = item if timing is None else timing
        inside, token = item.get("cpu_inside_gpu_lease"), item.get("lease_token")
        scope = scope or ("gpu_enclosed" if inside is True else "cpu_only" if inside is False else "unknown")
        if scope == "gpu_enclosed" and not token:
            scope = "unknown"
        cpu, wall = timing.get("cpu_seconds"), timing.get("wall_seconds")
        covered = covered or path in covered_paths or (scope == "gpu_enclosed" and token in counted_leases)
        timings.append({"kind": kind, "receipt": ref(path) if path.is_file() else {"path": str(path), "sha256": None},
            "clock_source": clock_source, "status": item.get("status", "unknown"), "scope": scope,
            "lease_token": token, "cpu_seconds": cpu if number(cpu) else None,
            "wall_seconds": wall if number(wall) else None, "covered_by_enclosing_timer": covered,
            "included": bool(number(cpu) and scope != "unknown" and not covered)})

    for row in closed:
        path = campaign / "operations/completions" / f"{row['token']}.json"
        item = load(path) if path.is_file() else {}
        if item and (item.get("schema") != "car_round11_gpu_lease_v1" or item.get("token") != row["token"]
                     or item.get("status") == "running"):
            raise ValueError("lease completion identity differs from closed R11 ledger")
        metadata = item.get("device", {})
        if row.get("gpu_uuid") and metadata.get("uuid") and row["gpu_uuid"] != metadata["uuid"]:
            raise ValueError("closed lease and completion device identities differ")
        device_uuid = row.get("gpu_uuid") or metadata.get("uuid")
        group = devices.setdefault(device_uuid or "unknown", {
            "gpu_uuid": device_uuid, "device_metadata": [], "durations": [], "lease_tokens": [],
            "completion_receipts": []})
        group["durations"].append(row.get("seconds"))
        group["lease_tokens"].append(row["token"])
        if metadata and metadata not in group["device_metadata"]:
            group["device_metadata"].append(metadata)
        if path.is_file():
            group["completion_receipts"].append(ref(path))
        user, system = item.get("child_user_cpu_seconds"), item.get("child_system_cpu_seconds")
        cpu = user + system if number(user) and number(system) else None
        add("gpu_lease_process_tree", path, {**item, "lease_token": row["token"]}, scope="gpu_enclosed",
            timing={"cpu_seconds": cpu, "wall_seconds": item.get("seconds")})
        if cpu is not None:
            counted_leases.add(row["token"])
    for kind, paths, filename in (("validation_assessment", assessments, "assessment_result.json"),
                                  ("validation_tasks", tasks, "task_result.json")):
        for path in paths:
            path = Path(path).resolve(strict=True)
            wrapper = load(path)
            if not wrapper.get("schema", "").startswith("car_round11_"):
                raise ValueError("R11 cost accepts its own assessment/task wrappers only")
            legacy_path = path.parent / filename
            old = load(legacy_path) if legacy_path.is_file() else {}
            clock = wrapper if number(wrapper.get("cpu_seconds")) else old
            add(kind, path, wrapper, timing=clock, clock_source=ref(path if clock is wrapper else legacy_path)
                if (path if clock is wrapper else legacy_path).is_file() else None)
            if kind == "validation_assessment" and old.get("reused_completed_cpu_scores") is True:
                core = path.parent / "score/receipt.json"
                add("reused_validation_core", core, load(core) if core.is_file() else {})
    for path in transfers:
        wrapper_path = Path(path).resolve(strict=True)
        wrapper = load(wrapper_path)
        result_path = checked_ref(wrapper["legacy_engine_result"])
        result = load(result_path)
        add("transfer_core_and_summary", result_path, result)
        core = checked_ref(result["core_receipt"]) if result.get("core_receipt") else result_path.parent / "result/receipt.json"
        if core.is_file():
            add("transfer_core", core, load(core), covered=result.get("core_reused") is False)
        position_path = result_path.parent / "position_readout.json"
        if position_path.is_file():
            value = load(position_path)
            add("transfer_position", position_path, value, timing=value.get("timing", {}))
        for timing_path in sorted((result_path.parent / "state_readout_timings").glob("*.json")):
            add("transfer_state", timing_path, load(timing_path))
    for path, item in extra:
        if item.get("status") in ("running", "pending"):
            raise ValueError("only terminal explicit CPU receipts are eligible")
        add("explicit_cpu_attempt", path, item)
    tails = []
    for path in sequences:
        path = Path(path).resolve(strict=True)
        value = load(path)
        if (not path.is_relative_to(campaign) or value.get("schema") not in (
                "car_round11_initial_sequence_v1", "car_round11_initial_arm_sequence_v1")
                or value.get("status") == "running"):
            raise ValueError("terminal R11 sequence receipt required")
        tail = value.get("cpu_queue_tail_seconds")
        tails.append({"receipt": ref(path), "schema": value["schema"], "arm": value.get("arm"),
            "runtime": value.get("runtime"), "status": value.get("status"), "end_unix": value.get("end_unix"),
            "cpu_queue_tail_seconds": tail if number(tail) else None,
            "cpu_jobs": [{key: job.get(key) for key in ("label", "status", "start_unix", "end_unix", "wall_seconds")}
                         for job in value.get("cpu_jobs", [])]})
    if len({row["receipt"]["path"] for row in tails}) != len(tails):
        raise ValueError("duplicate sequence receipt")
    final_tail = None
    if final_cpu_tail is not None:
        path = Path(final_cpu_tail).resolve(strict=True)
        value = load(path)
        endpoint = value.get("terminal", {})
        extended = (contract is not None and (endpoint.get("arm"), endpoint.get("epoch"))
                    == (learning.extension.ARM, 1500)
                    and value.get("extension_authorization") == contract["authorization"])
        if (not path.is_relative_to(campaign) or value.get("schema") != "car_round11_final_cpu_tail_v1"
                or value.get("status") != "completed" or value.get("test_locked") is not True
                or value.get("cpu_inside_gpu_lease") is not False
                or not number(value.get("cpu_queue_tail_seconds"))
                or not endpoint.get("arm") or (endpoint.get("epoch") not in (300, 500, 1000) and not extended)
                or not isinstance(endpoint.get("checkpoint"), dict) or not endpoint["checkpoint"].get("sha256")
                or (terminal is not None and ((endpoint["arm"], endpoint["epoch"]) != (terminal["arm"], terminal["epoch"])
                    or not legacy._same_ref(endpoint["checkpoint"], terminal["checkpoint"])))):
            raise ValueError("explicit final CPU tail must bind the same literal terminal checkpoint")
        final_tail = {"receipt": ref(path), "terminal": endpoint, "cpu_queue_tail_seconds": value["cpu_queue_tail_seconds"]}
    durations = [row.get("seconds") for row in closed]
    occupied = sum(durations) if all(number(value) for value in durations) else None
    by_device = {}
    for key, group in devices.items():
        values = group.pop("durations")
        seconds = sum(values) if all(number(value) for value in values) else None
        by_device[key] = {**group, "occupied_gpu_seconds": seconds,
            "occupied_gpu_hours": seconds / 3600 if seconds is not None else None,
            "occupied_gpu_seconds_known": sum(value for value in values if number(value)),
            "missing_occupation_clocks": sum(not number(value) for value in values),
            "closed_lease_count": len(group["lease_tokens"])}
    phases = sorted({row["phase"] for row in closed})
    phase_times = {phase: sum(row["seconds"] for row in closed if row["phase"] == phase)
                   for phase in phases if all(number(row.get("seconds")) for row in closed if row["phase"] == phase)}
    failures = [row for row in closed if row.get("status") != "completed"]
    def total(scope):
        values = [row["cpu_seconds"] for row in timings if row["included"] and row["scope"] == scope]
        return sum(values) if values else None
    enclosed, separate = total("gpu_enclosed"), total("cpu_only")
    known_cpu = [value for value in (enclosed, separate) if value is not None]
    return {"schema": "car_round11_closed_cost_v1", "status": "closed", "test_locked": True,
        **({"extension_authorization": contract["authorization"]} if contract else {}),
        "ledger": ref(ledger_path), "occupied_gpu_seconds": occupied,
        "occupied_gpu_hours": occupied / 3600 if occupied is not None else None, "cap_gpu_hours": 48,
        "occupied_gpu_seconds_known": sum(value for value in durations if number(value)),
        "missing_occupation_clocks": sum(not number(value) for value in durations),
        "active_lease_count": 0, "closed_lease_count": len(closed), "by_phase_seconds": phase_times,
        "by_device": by_device,
        "gpu_occupation_definition": "Sum each closed lease once across all devices; simultaneous device durations add and are not elapsed campaign wall time. Adopted-stage references add no occupation.",
        "phases_with_missing_clocks": sorted(set(phases) - phase_times.keys()),
        "failed_or_paused_lease_seconds": sum(row["seconds"] for row in failures)
            if all(number(row.get("seconds")) for row in failures) else None,
        "failed_preparation_seconds_known": sum(row["seconds"] for row in failures
            if row["phase"] == "preparation" and number(row.get("seconds"))),
        "failed_cpu_seconds_known": sum(row["cpu_seconds"] for row in timings
            if row["included"] and row["status"] not in ("completed", "closed")),
        "cpu_process_seconds_known": sum(known_cpu) if known_cpu else None,
        "cpu_gpu_enclosed_seconds_known": enclosed, "cpu_only_seconds_known": separate,
        "cpu_unknown_scope_seconds_known": sum(row["cpu_seconds"] for row in timings
            if row["scope"] == "unknown" and row["cpu_seconds"] is not None),
        "cpu_missing_receipts": sum(row["cpu_seconds"] is None and not row["covered_by_enclosing_timer"] for row in timings),
        "cpu_timings": timings, "excluded_historical_costs": excluded, "initial_sequence_tails": tails,
        "final_cpu_tail": final_tail,
        "cpu_queue_tail_seconds": final_tail["cpu_queue_tail_seconds"] if final_tail else None,
        "cpu_queue_tail_scope": "Only the explicit terminal pipeline tail; initial300 sequence tails are separate and never substituted.",
        "cpu_cost_notes": ["Closed lease process-tree CPU includes enclosed stages exactly once; CPU is not added to GPU occupation.",
            "R11 wrappers own lease scope; missing wrapper clocks may use their existing legacy receipt clocks.",
            "Explicit process-tree covers and lease tokens suppress nested CPU timers. Unknown scopes stay outside the known total.",
            "Inherited SOURCE cache creation, SOURCE pretraining and historical campaign work are excluded; unrecorded failures and untimed wrapper/report overhead remain unknown."],
        "scope": "Closed R11 recorded work only; known CPU totals are lower bounds where clocks are absent."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--validation-readout", type=Path, required=True)
    parser.add_argument("--transfer", type=Path, required=True)
    parser.add_argument("--terminal-arm", choices=tuple(learning.ALLOWANCES), required=True)
    parser.add_argument("--terminal-epoch", choices=(300, 500, 1000, 1500), type=int, required=True)
    parser.add_argument("--extension-authorization", type=Path)
    parser.add_argument("--ledger", type=Path)
    parser.add_argument("--sequence", type=Path, action="append", default=[])
    parser.add_argument("--final-cpu-tail", type=Path,
        help="Recorded car_round11_final_cpu_tail_v1; otherwise the final campaign tail stays unknown")
    parser.add_argument("--cpu-receipt", type=Path, action="append", default=[])
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get("CAR_ROUND11_LEASE_TOKEN") or os.environ.get("CAR_ROUND10_LEASE_TOKEN"):
        raise ValueError("cached CPU closeout runs after GPU lease release")
    campaign = args.campaign.resolve(strict=True)
    output = args.output_dir.resolve()
    if output == campaign / "assessment/analysis" or not output.is_relative_to(campaign / "assessment/analysis"):
        raise ValueError("use a fresh R11 campaign assessment/analysis attempt")
    ledger_path = (args.ledger or campaign / "operations/gpu_ledger.json").resolve(strict=True)
    if not ledger_path.is_relative_to(campaign):
        raise ValueError("the closed ledger must be R11-owned")
    raw_ledger = ledger_path.read_bytes()
    ledger_value = json.loads(raw_ledger)
    if ledger_value.get("schema") != "car_gpu_ledger_v1" or ledger_value.get("active"):
        raise ValueError("a closed R11 ledger is required before closeout")
    output.mkdir(parents=True, exist_ok=False)
    snapshot = output / "gpu_ledger_snapshot.json"
    snapshot.write_bytes(raw_ledger)
    began, cpu = time.perf_counter(), time.process_time()
    timing = {"schema": "car_round11_closeout_timing_v1", "status": "failed", "test_locked": True,
              "cpu_inside_gpu_lease": False, "lease_token": None, "covers": []}
    try:
        pins = inherited_transfer_cache(campaign)
        result = load(checked_ref(load(args.transfer)["legacy_engine_result"]))
        attempt = checked_ref(result["plan"]).parent
        before = {path.resolve() for path in (attempt / "state_readout_timings").glob("*.json")}
        position_existed = (attempt / "position_readout.json").exists()
        transfer = transfer_readout(campaign, args.validation_readout, args.transfer,
            arm=args.terminal_arm, epoch=args.terminal_epoch, cache_pins=pins,
            extension_authorization=args.extension_authorization)
        atomic_json(output / "transfer.json", transfer)
        timing.update(status="completed", cpu_seconds=time.process_time() - cpu,
                      wall_seconds=time.perf_counter() - began, transfer=ref(output / "transfer.json"))
        created = sorted({path.resolve() for path in (attempt / "state_readout_timings").glob("*.json")} - before)
        if not position_existed:
            created.append(attempt / "position_readout.json")
        timing["covers"] = [ref(path) for path in created]
        atomic_json(output / "transfer_timing.json", timing)
        validation = load(args.validation_readout)
        endpoints = [row for row in validation["endpoints"] if row.get("kind") == "round11"]
        cost = closed_costs(campaign, snapshot,
            assessments=[checked_ref(row["receipt"]) for row in endpoints],
            tasks=[checked_ref(row["tasks"]["receipt"]) for row in endpoints if row["tasks"].get("status") == "completed"],
            transfers=[args.transfer], sequences=args.sequence,
            cpu_receipts=[*args.cpu_receipt, output / "transfer_timing.json"],
            final_cpu_tail=args.final_cpu_tail, terminal=transfer["terminal"],
            extension_authorization=args.extension_authorization)
        cost["ledger_source"] = {"path": str(ledger_path), "sha256": hashlib.sha256(raw_ledger).hexdigest()}
        atomic_json(output / "cost.json", cost)
        atomic_json(output / "receipt.json", {"schema": "car_round11_closeout_readout_v1", "status": "completed",
            "transfer": ref(output / "transfer.json"), "cost": ref(output / "cost.json"),
            "validation": ref(args.validation_readout), "code": ref(Path(__file__)),
            "test_locked": True, "additional_inference": False, "preferred_nominee": None})
        print(output / "receipt.json", flush=True)
    except BaseException as exc:
        if not (output / "transfer_timing.json").is_file():
            timing.update(error_type=type(exc).__name__, error=str(exc),
                cpu_seconds=time.process_time() - cpu, wall_seconds=time.perf_counter() - began)
            atomic_json(output / "transfer_timing.json", timing)
        atomic_json(output / "receipt.json", {"schema": "car_round11_closeout_readout_v1", "status": "failed",
            "error_type": type(exc).__name__, "error": str(exc), "test_locked": True})
        raise


if __name__ == "__main__":
    main()
