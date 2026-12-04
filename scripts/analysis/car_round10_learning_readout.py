#!/usr/bin/env python3
"""Common-observer Round 10 evidence from once-generated matched panels."""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import uuid
from collections import defaultdict
from pathlib import Path

CODE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(CODE / "src"), str(CODE)]
import numpy as np
import yaml
from scipy.integrate import trapezoid

from phycoflow_reconstruction.evaluation.adaptive_campaign import atomic_json
from scripts.analysis import car_round9_learning_readout as engine
from scripts.analysis.car_round8_cached_summary import checked_ref, ref
from scripts.analysis.car_round8_learning_summary import BLOCKS, TERMS, check_common
from scripts.analysis.car_round8_support_readout import build_state_scale, state_triplet
from scripts.analysis.car_round10_transfer_position import (
    build_source_cache,
    cache_binding,
    cached_row,
    load_frozen_observer,
    open_source_cache,
    row_identity,
)
from scripts.posttraining import car_round10_transfer as transfer_engine
from scripts.posttraining.assess_car_round7 import digest, read_row

BASE = "Progressive100_BaseShape"
SPATIAL = "Progressive100_PH_Preserving_SpatialShape"
TRANSFER_FROZEN = ("core", "core_config", "core_manifest", "expanded_bank", "prefit",
                   "assessment_contract", "source_checkpoint")


def _same_ref(left, right):
    return (isinstance(left, dict) and isinstance(right, dict) and bool(left.get("sha256"))
            and left.get("sha256") == right.get("sha256"))


def _action_exposure_summary(actions, *, fields, reference, bound, floor,
                             steps_per_epoch, epoch_ratios):
    """Integrate positive pre-action SOURCE-relative drift in reporting epochs."""
    reference = np.asarray(reference, dtype=float)
    bound = np.asarray(bound, dtype=float)
    floor = np.asarray(floor, dtype=float)
    if floor.ndim == 0:
        floor = np.full(len(fields), float(floor))
    expected_shape = (len(fields),)
    if (reference.shape != expected_shape or bound.shape != expected_shape
            or floor.shape != expected_shape or not np.isfinite(reference).all()
            or not np.isfinite(bound).all() or not np.isfinite(floor).all()
            or (reference <= 0).any() or (floor <= 0).any()
            or not isinstance(steps_per_epoch, int) or steps_per_epoch <= 0):
        raise ValueError("positive ordered SOURCE risks, floors and reporting clock required")
    epoch_ratios = np.asarray(epoch_ratios, dtype=float)
    if (epoch_ratios.ndim != 2 or epoch_ratios.shape[1] != len(fields)
            or len(epoch_ratios) == 0 or not np.isfinite(epoch_ratios).all()):
        raise ValueError("finite completed epoch-mean ratios required")
    epoch_count = len(epoch_ratios)
    expected_steps = epoch_count * steps_per_epoch
    if [row.get("step") for row in actions] != list(range(1, expected_steps + 1)):
        raise ValueError("contiguous action prefix through the endpoint required")
    try:
        ages = np.asarray([row["fidelity_control_epoch"] for row in actions], dtype=float)
        drift = np.asarray([[row["field_measured_risk_drift"][field] for field in fields]
                            for row in actions], dtype=float)
        final = np.asarray([[row["field_violation"][field] for field in fields]
                            for row in actions], dtype=float)
    except (KeyError, TypeError) as error:
        raise ValueError("action records lack the measured drift or clock") from error
    if (not np.isfinite(ages).all() or not np.isfinite(drift).all() or not np.isfinite(final).all()
            or not np.allclose(ages, np.arange(expected_steps) / steps_per_epoch, rtol=0, atol=1e-10)):
        raise ValueError("nonfinite action records or incompatible pre-action clock")
    denominator = np.maximum(reference, floor)
    # q is normalized by D=max(M0,floor), while v is relative to the frozen
    # upper bound. Neither is automatically equal to M/M0 - 1.
    risk = reference + drift * denominator
    risk_from_final = bound + final * denominator
    if (not np.isfinite(risk).all() or (risk < -1e-12).any()
            or not np.allclose(risk, risk_from_final, rtol=1e-9, atol=1e-12)):
        raise ValueError("measured drift and allowance-adjusted final violation disagree")
    ratios = risk / reference
    reconstructed_means = ratios.reshape(epoch_count, steps_per_epoch, len(fields)).mean(axis=1)
    if not np.allclose(reconstructed_means, epoch_ratios, rtol=1e-9, atol=1e-10):
        raise ValueError("action ratios do not reproduce recorded epoch means")

    def summarize(count):
        action_count = count * steps_per_epoch
        area = np.maximum(ratios[:action_count] - 1.0, 0.0).sum(axis=0) / steps_per_epoch
        return {"epochs": [0, count], "actions": action_count, "positive_drift_area": area.tolist()}

    return {"fields": list(fields), "steps_per_epoch": steps_per_epoch,
            "early_0_100": summarize(100) if epoch_count >= 100 else None,
            "complete_0_to_endpoint": summarize(epoch_count),
            "max_epoch_mean_absolute_difference": float(np.max(np.abs(reconstructed_means - epoch_ratios))),
            "definition": "Left sum over pre-action values: (1 / steps_per_epoch) * sum(max(M / M0 - 1, 0)); M = M0 + max(M0, floor) * measured_drift.",
            "scope": "Changing sampled TRAIN conditions and draws; reporting-epoch units; not a fixed or paired panel."}


def online_action_exposure(history):
    """Calculate the action-level observable from a completed endpoint history."""
    run = Path(history["run"])
    config = yaml.safe_load((run / "resolved_config.yaml").read_text())
    fields = history["fields"]
    if config["dataset"]["field_names"] != fields:
        raise ValueError("saved history and configuration field order differ")
    steps = config["optimization"]["multitask"]["external_policy"]["lagrangian"]["epoch_calibrated_pi"]["steps_per_epoch"]
    if steps != history["steps_per_epoch"]:
        raise ValueError("saved history and configuration reporting clocks differ")
    rows = engine.jsonl(checked_ref(history["history"]))
    epochs = history["raw_epochs"]
    if [row["epoch"] for row in epochs] != list(range(1, len(epochs) + 1)) or not rows:
        raise ValueError("complete ordered epoch history required")
    reference = np.asarray(history["reference_member_mse"], dtype=float)
    if not np.allclose(reference, [rows[0]["field_reference_risk"][field] for field in fields],
                       rtol=1e-12, atol=1e-15):
        raise ValueError("saved SOURCE risk differs from the reconstructed history")
    bound = [rows[0]["field_upper_bound"][field] for field in fields]
    floor = config["optimization"]["multitask"]["fidelity_budget"].get("denominator_floor", 1e-8)
    actions = [row for row in engine.jsonl(checked_ref(history["pi_journal"]))
               if row["step"] <= len(epochs) * steps]
    summary = _action_exposure_summary(
        actions, fields=fields, reference=reference, bound=bound, floor=floor,
        steps_per_epoch=steps, epoch_ratios=[row["online_source_ratio"] for row in epochs])
    summary["pi_journal"] = history["pi_journal"]
    return summary


def _ars(values, count, label):
    array = np.asarray(values, dtype=float)
    if (array.shape != (count, 3) or not np.isfinite(array).all()
            or (array[:, 1] < -1e-10).any()
            or not np.allclose(array[:, 0] - array[:, 1], array[:, 2], rtol=2e-5, atol=1e-7)):
        raise ValueError(f"invalid {label} attraction, positive separation or fair score")
    return array


def load_transfer(path, *, inherited_source_cache=None):
    """Bind an existing TRAIN transfer result, position sidecar and saved banks."""
    path = Path(path).resolve(strict=True)
    result = engine.load(path)
    if (result.get("schema") != "car_round10_transfer_result_v1" or result.get("status") != "completed"
            or result.get("split") != "train" or result.get("members") != 4
            or result.get("test_locked") is not True):
        raise ValueError("completed TRAIN800/J4 transfer receipt required")
    plan_path = checked_ref(result["plan"])
    attempt = plan_path.parent
    plan, spec, panel, source = transfer_engine.context(attempt)
    ids = panel["sample_ids"]
    if (len(ids) != 800 or len(set(ids)) != 800 or result.get("sample_ids") != ids
            or plan.get("sample_ids") != ids or result.get("epoch") != plan.get("epoch")
            or result.get("label") != plan.get("label") or result.get("source_baseline") != plan.get("source_baseline")):
        raise ValueError("transfer panel, label or age differs")
    assessment_path = checked_ref(result["assessment"])
    assessment = engine.load(assessment_path)
    generation_path = attempt / "generation_result.json"
    generation = engine.load(generation_path)
    if (generation.get("status") != "completed" or generation.get("plan") != ref(plan_path)
            or assessment.get("schema") != "car_round7_matched_assessment_v1"
            or assessment.get("status") != "completed" or assessment.get("test_locked") is not True
            or assessment.get("split") != "train" or assessment.get("members") != 4
            or assessment.get("sample_ids") != ids or assessment.get("field_order") != source["field_order"]
            or assessment.get("field_units") != spec["field_units"]
            or assessment.get("physical_mask") != spec["physical_mask"]
            or assessment.get("spec") != plan["spec"]
            or assessment.get("source_native") != spec["source_native_receipt"]
            or assessment.get("source_selected") != plan["source_selected"]
            or assessment.get("source_baseline") != plan["source_baseline"]):
        raise ValueError("transfer assessment, SOURCE or generation identity differs")
    banks = {}
    for support in ("native", "selected"):
        bank_ref = generation["banks"][support]
        bank_path, bank = transfer_engine.engine.verify_bank(checked_ref(bank_ref), spec, panel, source, support)
        if (assessment.get("child_" + support) != bank_ref
                or bank.get("checkpoint_sha256") != plan["checkpoint"]["sha256"]
                or bank.get("run_config_sha256") != spec["run_config"]["sha256"]):
            raise ValueError(f"transfer {support} bank/checkpoint differs")
        banks[support] = {"ref": bank_ref, "path": bank_path, "receipt": bank}
    checked_ref(plan["checkpoint"])
    source_path, source_receipt = transfer_engine.engine.verify_bank(
        checked_ref(plan["source_selected"]), spec, panel, source, "selected")
    if source_receipt.get("checkpoint_sha256") != spec["source_checkpoint"]["sha256"]:
        raise ValueError("transfer selected SOURCE checkpoint differs")
    member = engine.load(checked_ref(result["member"]))
    scale = engine.load(checked_ref(result["scale"]))
    decomposition_path = assessment_path.parent / "decomposition.json"
    decomposition_ref = ref(decomposition_path)
    decomposition = engine.load(checked_ref(decomposition_ref))
    position_path = attempt / "position_readout.json"
    position_ref = ref(position_path)
    position = engine.load(checked_ref(position_ref))
    if (member.get("schema") != "car_round8_cached_summary_v1" or member.get("split") != "train"
            or member.get("members") != 4 or member.get("sample_ids") != ids or member.get("test_locked") is not True
            or scale.get("split") != "train" or scale.get("sample_ids") != ids
            or decomposition.get("schema") != "car_scale_cached_decomposition_v1"
            or decomposition.get("status") != "completed" or decomposition.get("split") != "train"
            or decomposition.get("members") != 4 or decomposition.get("sample_ids") != ids
            or decomposition.get("field_order") != assessment["field_order"]
            or decomposition.get("spec") != plan["spec"]
            or decomposition.get("source_baseline") != plan["source_baseline"]
            or decomposition.get("source_receipt") != plan["source_selected"]
            or decomposition.get("child_receipt") != banks["selected"]["ref"]
            or [row.get("sample_id") for row in decomposition.get("records", [])] != ids
            or position.get("schema") != "car_round10_transfer_position_v1"
            or position.get("status") != "completed" or position.get("test_locked") is not True
            or position.get("split") != "train" or position.get("members") != 4
            or position.get("sample_ids") != ids or position.get("epoch") != plan["epoch"]
            or position.get("label") != plan["label"]
            or [row.get("sample_id") for row in position.get("records", [])] != ids
            or position.get("inputs", {}).get("plan") != ref(plan_path)
            or position.get("inputs", {}).get("assessment") != result["assessment"]
            or position.get("inputs", {}).get("position_fit") != plan["position_fit"]):
        raise ValueError("transfer member, Scale, position or decomposition identity differs")
    cache_path = checked_ref(position["inputs"]["source_cache"])
    cache = engine.load(cache_path)
    binding = cache.get("binding", {})
    campaign = Path(spec["campaign_root"]).resolve(strict=True)
    if inherited_source_cache is not None and checked_ref(inherited_source_cache) != cache_path:
        raise ValueError("inherited SOURCE cache differs from its declared reference")
    if ((inherited_source_cache is None and not cache_path.is_relative_to(campaign / "cache"))
            or cache.get("schema") != "car_round10_transfer_source_position_cache_v1"
            or cache.get("status") != "completed" or cache.get("test_locked") is not True
            or cache.get("split") != "train" or cache.get("members") != 4 or cache.get("sample_ids") != ids
            or cache.get("location_unit") != position["location_unit"]
            or binding.get("panel") != spec["panel"] or binding.get("source_native") != spec["source_native_receipt"]
            or binding.get("source_selected") != plan["source_selected"]
            or binding.get("source_baseline") != plan["source_baseline"]
            or binding.get("position_fit") != plan["position_fit"]
            or binding.get("assessment_contract") != spec["assessment_contract"]
            or binding.get("core") != spec["core"] or binding.get("field_order") != source["field_order"]
            or binding.get("physical_mask") != spec["physical_mask"]
            or binding.get("query_batches") != position["query_batches"]
            or binding.get("kind_weights") != position["kind_weights"]):
        raise ValueError("shared SOURCE position cache binding differs")
    for name in ("position_fit", "position_artifact", "topology_artifact", "assessment_contract", "core"):
        checked_ref(binding[name])
    return {"receipt": ref(path), "result": result, "attempt": attempt, "plan": plan, "spec": spec,
            "panel": panel, "source": source, "assessment": assessment, "member": member,
            "scale": scale, "decomposition": decomposition, "decomposition_ref": decomposition_ref,
            "position": position, "position_ref": position_ref, "cache_path": cache_path,
            "cache": cache, "source_selected_path": source_path, "source_selected": source_receipt,
            "banks": banks}


def _write_once(path, value):
    # These sidecars bind immutable inputs; an existing sidecar must be checked,
    # never replaced by a later endpoint or a partially repeated analysis.
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def _state_binding(endpoint):
    spec, plan = endpoint["spec"], endpoint["plan"]
    return {"source_cache": ref(endpoint["cache_path"]), "source_selected": plan["source_selected"],
            "source_baseline": plan["source_baseline"], "core": spec["core"],
            "core_config": spec["core_config"], "core_manifest": spec["core_manifest"],
            "source_checkpoint": spec["source_checkpoint"],
            "assessment_contract": spec["assessment_contract"],
            "state_readout_code_sha256": ref(CODE / "scripts/analysis/car_round8_support_readout.py")["sha256"]}


def _check_state_records(records, endpoint, side):
    ids = endpoint["panel"]["sample_ids"]
    decomp = endpoint["decomposition"]["records"]
    if [row.get("sample_id") for row in records] != ids:
        raise ValueError(f"{side} State condition order differs")
    for row, saved in zip(records, decomp):
        seeds = row.get("member_seeds")
        if (not isinstance(seeds, list) or len(seeds) != 4 or len(set(seeds)) != 4
                or seeds != saved.get("member_seeds")):
            raise ValueError(f"{side} State J4 member identity differs")
    values = _ars([row["state_ARS"] for row in records], len(ids), side + " State")
    expected = [row["state"] for row in endpoint["assessment"]["per_condition_scores"][side]]
    if not np.allclose(values[:, 2], expected, rtol=2e-5, atol=1e-7):
        raise ValueError(f"{side} reconstructed State differs from sealed assessment")
    return values


def state_companions(endpoint, threads=2):
    """Compute missing exact State A/R from saved banks; reuse SOURCE for every child."""
    import torch
    if not isinstance(threads, int) or threads < 1:
        raise ValueError("positive CPU thread count required")
    torch.set_num_threads(threads)
    ids = endpoint["panel"]["sample_ids"]
    source_path = endpoint["cache_path"].parent / "state_ars_train800_v1.json"
    child_path = endpoint["attempt"] / "state_readout.json"
    binding = _state_binding(endpoint)
    child_binding = {**binding, "selected_bank": endpoint["banks"]["selected"]["ref"],
                     "assessment": endpoint["result"]["assessment"],
                     "position": endpoint["position_ref"]}

    def existing(path, schema, expected):
        if not path.exists():
            return None
        value = engine.load(path)
        if (value.get("schema") != schema or value.get("status") != "completed"
                or value.get("binding") != expected or value.get("sample_ids") != ids
                or value.get("members") != 4 or value.get("test_locked") is not True):
            raise ValueError(f"cached State companion binding differs: {path}")
        return value

    source = existing(source_path, "car_round10_transfer_source_state_v1", binding)
    child = existing(child_path, "car_round10_transfer_state_v1", child_binding)
    if source is None or child is None:
        began, cpu = time.perf_counter(), time.process_time()
        requested = []
        if source is None:
            requested.append(("SOURCE", endpoint["source_selected_path"], endpoint["source_selected"]))
        if child is None:
            requested.append(("candidate", endpoint["banks"]["selected"]["path"],
                              endpoint["banks"]["selected"]["receipt"]))
        dataset = None
        try:
            dataset, families, core = build_state_scale(endpoint["spec"], endpoint["source"])
            made = {name: [] for name, _, _ in requested}
            with torch.no_grad():
                for index, sid in enumerate(ids):
                    base = cached_row(endpoint["cache_path"].parent, endpoint["cache"], index, sid)
                    for side, bank_path, bank in requested:
                        row = read_row(bank_path, bank, index)
                        if row_identity(row) != base["matched_identity"]["selected"]:
                            raise ValueError(f"{side} selected reference/member identity differs: {sid}")
                        values = state_triplet(families["global_distribution"], core["state_bank"],
                                               row["members_model"], row["truth_model"], row["native_masses"])
                        made[side].append({"sample_id": sid, "member_seeds": row["member_seeds"],
                                           "state_ARS": values})
            for side, path, schema, expected in (
                    ("SOURCE", source_path, "car_round10_transfer_source_state_v1", binding),
                    ("candidate", child_path, "car_round10_transfer_state_v1", child_binding)):
                if side not in made:
                    continue
                _check_state_records(made[side], endpoint, side)
                value = {"schema": schema, "status": "completed", "split": "train", "members": 4,
                         "sample_ids": ids, "binding": expected, "records": made[side], "test_locked": True,
                         "definition": "Frozen selected-support State A, positive R and S=A-R; J4 denominator 12.",
                         "additional_inference": False}
                _write_once(path, value)
                if side == "SOURCE":
                    source = value
                else:
                    child = value
        finally:
            try:
                if dataset is not None:
                    dataset.close()
            finally:
                error = sys.exc_info()[1]
                token = os.environ.get("CAR_ROUND10_LEASE_TOKEN")
                timing_dir = endpoint["attempt"] / "state_readout_timings"
                timing_dir.mkdir(exist_ok=True)
                _write_once(timing_dir / f"{uuid.uuid4().hex}.json", {
                    "schema": "car_round10_transfer_state_timing_v1",
                    "status": "failed" if error is not None else "completed",
                    "error_type": type(error).__name__ if error is not None else None,
                    "requested": [name for name, _, _ in requested],
                    "cpu_seconds": time.process_time() - cpu,
                    "wall_seconds": time.perf_counter() - began,
                    "cpu_inside_gpu_lease": bool(token), "lease_token": token,
                    "threads": threads,
                })
    arrays = {"SOURCE": _check_state_records(source["records"], endpoint, "SOURCE"),
              "candidate": _check_state_records(child["records"], endpoint, "candidate")}
    return arrays, {"source": ref(source_path), "candidate": ref(child_path)}


def prepare_transfer_source(attempt, cache_path, threads=2):
    """Prepare the shared frozen SOURCE position and State caches before child generation."""
    import torch
    if not isinstance(threads, int) or threads < 1:
        raise ValueError("positive CPU thread count required")
    torch.set_num_threads(threads)
    attempt = Path(attempt).resolve(strict=True)
    cache_path = Path(cache_path).resolve()
    plan, spec, panel, source = transfer_engine.context(attempt)
    campaign = Path(spec["campaign_root"]).resolve(strict=True)
    if not cache_path.is_relative_to(campaign / "cache"):
        raise ValueError("SOURCE cache must be inside the declared campaign cache")
    ids = panel["sample_ids"]
    baseline_path = checked_ref(plan["source_baseline"])
    baseline = engine.load(baseline_path)
    if (baseline.get("schema") != "car_round7_source_baseline_v1" or baseline.get("status") != "completed"
            or baseline.get("test_locked") is not True or baseline.get("members") != 4
            or baseline.get("sample_ids") != ids or baseline.get("source_native") != spec["source_native_receipt"]
            or baseline.get("source_selected") != plan["source_selected"]
            or baseline.get("binding") != transfer_engine.engine.baseline_binding(spec)
            or len(baseline.get("files_sha256", [])) != len(ids)):
        raise ValueError("immutable matched SOURCE baseline required")
    native_path = checked_ref(spec["source_native_receipt"])
    selected_path, selected = transfer_engine.engine.verify_bank(
        checked_ref(plan["source_selected"]), spec, panel, source, "selected")
    if selected.get("checkpoint_sha256") != spec["source_checkpoint"]["sha256"]:
        raise ValueError("SOURCE selected bank checkpoint differs")
    fit, shape, raster, batches, queries, weights = load_frozen_observer(plan, spec, panel, source)
    position_binding = cache_binding(plan, spec, source, fit, batches, weights)
    if cache_path.exists():
        cache = open_source_cache(cache_path, position_binding, panel, shape)
    else:
        cache = build_source_cache(cache_path, position_binding, panel, source, baseline, native_path,
                                   selected_path, selected, shape, raster, queries, weights)
    manifest = cache_path / "manifest.json"
    pseudo = {"plan": plan, "spec": spec, "panel": panel, "source": source, "cache_path": manifest}
    binding = _state_binding(pseudo)
    state_path = cache_path / "state_ars_train800_v1.json"
    value = engine.load(state_path) if state_path.exists() else None
    if value is not None and (value.get("schema") != "car_round10_transfer_source_state_v1"
            or value.get("status") != "completed" or value.get("binding") != binding
            or value.get("sample_ids") != ids or value.get("members") != 4 or value.get("test_locked") is not True):
        raise ValueError("cached SOURCE State binding differs")
    dataset = None
    if value is None:
        dataset, families, core = build_state_scale(spec, source)
    records, sealed = [], []
    try:
        with torch.no_grad():
            for index, sid in enumerate(ids):
                base_path = baseline_path.parent / f"{index:04d}.pt"
                if digest(base_path) != baseline["files_sha256"][index]:
                    raise ValueError(f"SOURCE baseline row changed: {sid}")
                base = torch.load(base_path, map_location="cpu", weights_only=True)
                if base["sample_id"] != sid:
                    raise ValueError("SOURCE baseline condition differs")
                sealed.append(base["scores"])
                if value is None:
                    cached = cached_row(cache_path, cache, index, sid)
                    row = read_row(selected_path, selected, index)
                    if row_identity(row) != cached["matched_identity"]["selected"]:
                        raise ValueError(f"SOURCE selected identity differs: {sid}")
                    triplet = state_triplet(families["global_distribution"], core["state_bank"],
                                            row["members_model"], row["truth_model"], row["native_masses"])
                    records.append({"sample_id": sid, "member_seeds": row["member_seeds"], "state_ARS": triplet})
        if value is not None:
            records = value["records"]
        pseudo["decomposition"] = {"records": [{"member_seeds": row["member_seeds"]} for row in records]}
        pseudo["assessment"] = {"per_condition_scores": {"SOURCE": sealed}}
        _check_state_records(records, pseudo, "SOURCE")
        if value is None:
            value = {"schema": "car_round10_transfer_source_state_v1", "status": "completed", "split": "train",
                     "members": 4, "sample_ids": ids, "binding": binding, "records": records, "test_locked": True,
                     "definition": "Frozen selected-support State A, positive R and S=A-R; J4 denominator 12.",
                     "additional_inference": False}
            _write_once(state_path, value)
    finally:
        if dataset is not None:
            dataset.close()
    return {"status": "completed", "source_position_cache": ref(manifest), "source_state": ref(state_path),
            "source_baseline": plan["source_baseline"], "sample_count": len(ids), "test_locked": True}


def transfer_metrics(endpoint, indices, state):
    """Summarize actual N-condition records without the VALIDATION100-only helper."""
    ids = endpoint["panel"]["sample_ids"]
    count, fields = len(ids), endpoint["assessment"]["field_order"]
    assessment, decomposition, position = (endpoint[k] for k in ("assessment", "decomposition", "position"))
    unit = float(position["location_unit"])
    factors = {key: float(decomposition["prefit_coefficients"]["scale." + key]) *
               (.25 if key == "joint" else 1.) for key in BLOCKS}
    if not math.isfinite(unit) or unit <= 0 or any(not math.isfinite(v) or v <= 0 for v in factors.values()):
        raise ValueError("positive frozen location unit and Scale factors required")
    families, components, risks = {}, {}, {}
    for side in ("SOURCE", "candidate"):
        rows = assessment["per_condition_scores"][side]
        field_rows = assessment["per_condition_fields"][side]
        if len(rows) != count or len(field_rows) != count:
            raise ValueError("incomplete transfer score or field rows")
        risk = {key: np.asarray([row[key] for row in field_rows], float) for key in engine.RISK_KEYS}
        if (any(value.shape != (count, len(fields)) or not np.isfinite(value).all() for value in risk.values())
                or (risk["member_mse"] < 0).any() or (risk["unbiased_member_variance"] < 0).any()
                or not np.allclose(risk["member_mse"], risk["ensemble_mean_mse"] + .75*risk["unbiased_member_variance"], rtol=2e-5, atol=1e-9)
                or not np.allclose(risk["signed_mean_risk"], risk["ensemble_mean_mse"] - .25*risk["unbiased_member_variance"], rtol=2e-5, atol=1e-9)):
            raise ValueError("invalid TRAIN J4 member, mean and spread identities")
        risks[side] = risk
        model = [row["models"][side] for row in decomposition["records"]]
        blocks = {key: _ars([[row["blocks"][key][term] for term in TERMS] for row in model], count,
                            f"{side} Scale {key}") for key in BLOCKS}
        scale = _ars(sum(blocks[key]*factors[key] for key in BLOCKS), count, side + " expanded Scale")
        if not np.allclose(scale[:, 2], [row["definitions"]["Complete_Expanded_Prefit"] for row in model], rtol=1e-8, atol=1e-10):
            raise ValueError("expanded Scale does not reconstruct its cached score")
        leaves = {}
        for kind in ("self", "mutual"):
            for category in ("finite", "essential"):
                key = f"{kind}.{category}"
                attraction = np.asarray([row[f"shape.{key}.attraction"] for row in rows])
                separation = np.asarray([row[f"shape.{key}.separation"] for row in rows])
                leaves[key] = _ars(np.stack((attraction, separation, attraction-separation), axis=1), count,
                                   f"{side} PH {key}")
        by_kind = {}
        for kind in ("self", "mutual"):
            data = [row["models"][side][kind] for row in position["records"]]
            values = {name: _ars([row[name] for row in data], count, f"{side} {kind} {name}")
                      for name in ("ph_ARS", "location_ARS", "location_unit_matched_ARS", "combined_ARS",
                                   "native_location_ARS", "native_location_unit_matched_ARS")}
            saved_ph = leaves[f"{kind}.finite"] + leaves[f"{kind}.essential"]
            if (not np.allclose(values["ph_ARS"], saved_ph, rtol=2e-5, atol=1e-7)
                    or not np.allclose(values["location_unit_matched_ARS"], values["location_ARS"]/unit, rtol=2e-5, atol=1e-7)
                    or not np.allclose(values["native_location_unit_matched_ARS"], values["native_location_ARS"]/unit, rtol=2e-5, atol=1e-7)
                    or not np.allclose(values["combined_ARS"], .5*(saved_ph+values["location_unit_matched_ARS"]), rtol=2e-5, atol=1e-7)):
                raise ValueError("PH, location normalization or half-sum reconstruction differs")
            by_kind[kind] = values
        ph = sum(leaves.values())
        if not np.allclose(ph[:, 2], [row["shape"] for row in rows], rtol=1e-6, atol=1e-7):
            raise ValueError("PH score differs from sealed assessment")
        values = {"State": _ars(state[side], count, side + " State"), "Complete expanded Scale": scale,
                  "PH Shape": ph}
        for label, key in (("Location", "location_ARS"), ("Location / TRAIN unit", "location_unit_matched_ARS"),
                           ("Half(PH + location / TRAIN unit)", "combined_ARS"),
                           ("Native-to-raster location", "native_location_ARS"),
                           ("Native-to-raster location / TRAIN unit", "native_location_unit_matched_ARS")):
            values[label] = _ars(sum(by_kind[kind][key] for kind in ("self", "mutual")), count, side + " " + label)
        families[side] = values
        components[side] = {"Scale blocks": blocks, "PH Shape components": leaves, "Location": by_kind}
    scale_delta = (families["candidate"]["Complete expanded Scale"] - families["SOURCE"]["Complete expanded Scale"]).mean(0)
    saved_unit = float(endpoint["scale"]["source_unit"])
    if (not math.isfinite(saved_unit) or saved_unit <= 0 or not np.isclose(
            scale_delta[2]/saved_unit, endpoint["scale"]["definitions"]["Complete_Expanded_Prefit"]["mean"],
            rtol=1e-8, atol=1e-10)):
        raise ValueError("cached Scale summary and decomposition differ")
    saved_fields = endpoint["member"]["fields"]
    if [row["field"] for row in saved_fields] != fields:
        raise ValueError("cached field summary order differs")
    for index, row in enumerate(saved_fields):
        for side, label in (("SOURCE", "source"), ("candidate", "candidate")):
            for key in engine.RISK_KEYS:
                if not np.isclose(row[label][key], risks[side][key][:, index].mean(), rtol=1e-8, atol=1e-10):
                    raise ValueError("cached field summary differs from native risk rows")
    summarize = lambda a, b: engine._triplet_summary(a, b, indices)
    metrics = {"field": saved_fields, "families": {}, "components": {}, "risk_decomposition": {},
               "component_metadata": {"Scale blocks": {"fixed_aggregation_factors": factors,
                   "units": "raw normalized block A/R/S; factors apply to expanded Scale"},
                   "Location": {"location_unit": unit, "support": "selected versus native-to-raster reported separately"}}}
    metrics["families"] = {name: summarize(data, families["candidate"][name]) for name, data in families["SOURCE"].items()}
    for group in ("Scale blocks", "PH Shape components"):
        metrics["components"][group] = {name: summarize(data, components["candidate"][group][name])
                                        for name, data in components["SOURCE"][group].items()}
    for name, factor in factors.items():
        metrics["components"]["Scale blocks"][name]["fixed_contribution_factor"] = factor
    metrics["components"]["Location"] = {kind: {name: summarize(data, components["candidate"]["Location"][kind][name])
        for name, data in components["SOURCE"]["Location"][kind].items() if name != "ph_ARS"} for kind in ("self", "mutual")}
    metrics["position_by_kind"] = {kind: metrics["components"]["Location"][kind]["location_unit_matched_ARS"]
                                   for kind in ("self", "mutual")}
    metrics["risk_decomposition"] = {name: summarize(data, risks["candidate"][name]) for name, data in risks["SOURCE"].items()}
    return metrics


def check_transfer_sources(first, other):
    if (first["panel"]["sample_ids"] != other["panel"]["sample_ids"]
            or first["position"]["inputs"]["source_cache"] != other["position"]["inputs"]["source_cache"]
            or first["plan"]["source_baseline"] != other["plan"]["source_baseline"]
            or first["plan"]["source_selected"] != other["plan"]["source_selected"]
            or first["spec"]["source_native_receipt"] != other["spec"]["source_native_receipt"]
            or any(not _same_ref(first["spec"].get(key), other["spec"].get(key)) for key in TRANSFER_FROZEN)
            or first["assessment"]["per_condition_fields"]["SOURCE"] != other["assessment"]["per_condition_fields"]["SOURCE"]
            or first["assessment"]["per_condition_scores"]["SOURCE"] != other["assessment"]["per_condition_scores"]["SOURCE"]
            or [row["models"]["SOURCE"] for row in first["decomposition"]["records"]] !=
               [row["models"]["SOURCE"] for row in other["decomposition"]["records"]]
            or [row["member_seeds"] for row in first["decomposition"]["records"]] !=
               [row["member_seeds"] for row in other["decomposition"]["records"]]
            or [row["models"]["SOURCE"] for row in first["position"]["records"]] !=
               [row["models"]["SOURCE"] for row in other["position"]["records"]]):
        raise ValueError("TRAIN transfer SOURCE, member identities or frozen observer differ")


def check_transfer_validation(train, validation):
    a, b = train["spec"], validation["spec"]
    if (train["plan"]["epoch"] != validation["epoch"]
            or not _same_ref(train["plan"]["checkpoint"], validation["plan"]["checkpoint"])
            or any(not _same_ref(a.get(key), b.get(key)) for key in TRANSFER_FROZEN)
            or train["panel"]["query_indices"] != validation["panel"]["query_indices"]
            or train["assessment"]["field_order"] != validation["assessment"]["field_order"]
            or train["assessment"]["field_units"] != validation["assessment"]["field_units"]
            or train["assessment"]["physical_mask"] != validation["assessment"]["physical_mask"]
            or not _same_ref(train["plan"]["position_fit"], validation["position"]["fit"])
            or train["position"]["location_unit"] != validation["position"]["location_unit"]
            or train["position"]["kind_weights"] != validation["position"]["kind_weights"]
            or train["decomposition"]["prefit_coefficients"] != validation["decomposition"]["prefit_coefficients"]):
        raise ValueError("TRAIN/VALIDATION checkpoint, support or frozen observer differs")
    common_position = engine.load(checked_ref(validation["position"]["cached_source"]))
    if (common_position["query_batches"] != train["position"]["query_batches"]
            or common_position["kind_weights"] != train["position"]["kind_weights"]
            or common_position["location_unit"] != train["position"]["location_unit"]):
        raise ValueError("TRAIN/VALIDATION Shape query batches or fitted units differ")
    train_config = yaml.safe_load(checked_ref(a["run_config"]).read_text())
    validation_config = yaml.safe_load(checked_ref(b["run_config"]).read_text())
    if (any(train_config.get(key) != validation_config.get(key) for key in ("model", "rollout", "observation_consistency"))
            or any(train_config.get("source", {}).get(key) != validation_config.get("source", {}).get(key)
                   for key in ("kind", "weight_view"))
            or train["source"].get("normalizer_sha256") != validation["source_bank"]["receipt"].get("normalizer_sha256")
            or train["source"].get("source_parameter_buffer_sha256") != validation["source_bank"]["receipt"].get("source_parameter_buffer_sha256")):
        raise ValueError("TRAIN/VALIDATION model, sampling or SOURCE normalizer differs")


def transfer_validation_gap(train, validation):
    def delta_metrics(left, right):
        return {name: {"train": left[name]["candidate_minus_source"],
                       "validation": right[name]["candidate_minus_source"],
                       "train_minus_validation": (np.asarray(left[name]["candidate_minus_source"]["mean"]) -
                                                  np.asarray(right[name]["candidate_minus_source"]["mean"])).tolist()}
                for name in left.keys() & right.keys()}
    left, right = train["metrics"], validation["metrics"]
    train_ratios = np.asarray([row["member_ratio"] for row in left["field"]])
    validation_ratios = np.asarray([row["member_ratio"] for row in right["field"]])
    return {"status": "available", "validation_arm": validation["arm"], "validation_epoch": validation["epoch"],
            "families": delta_metrics(left["families"], right["families"]),
            "field": delta_metrics(left["risk_decomposition"], right["risk_decomposition"]),
            "member_mse_ratio": {"train": train_ratios.tolist(), "validation": validation_ratios.tolist(),
                                 "train_minus_validation": (train_ratios-validation_ratios).tolist()},
            "interpretation": "Same checkpoint and observers; TRAIN and VALIDATION intervals use paired conditions within each panel. Gap is a difference of split means; no cross-panel paired interval is asserted."}


def transfer_readout(paths, measured, summaries, threads, *, inherited_source_cache=None):
    if not paths:
        return {"status": "unavailable", "reason": "no completed TRAIN800 transfer inputs"}
    endpoints = [load_transfer(path, inherited_source_cache=inherited_source_cache) for path in paths]
    for endpoint in endpoints[1:]:
        check_transfer_sources(endpoints[0], endpoint)
    keys = [(row["plan"]["checkpoint"]["sha256"], row["plan"]["epoch"]) for row in endpoints]
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate TRAIN checkpoint and reporting age")
    count = len(endpoints[0]["panel"]["sample_ids"])
    indices = np.random.default_rng(engine.BOOTSTRAP_SEED).integers(0, count, size=(engine.REPLICATES, count))
    output = []
    for endpoint in endpoints:
        state, state_refs = state_companions(endpoint, threads)
        metrics = transfer_metrics(endpoint, indices, state)
        entry = {"arm": endpoint["plan"]["label"], "epoch": endpoint["plan"]["epoch"],
                 "receipt": endpoint["receipt"], "checkpoint": endpoint["plan"]["checkpoint"],
                 "inputs": {"assessment": endpoint["result"]["assessment"], "scale": endpoint["result"]["scale"],
                            "member": endpoint["result"]["member"], "decomposition": endpoint["decomposition_ref"],
                            "position": endpoint["position_ref"], "state": state_refs}, "metrics": metrics}
        matching = [(key, value["endpoint"]) for key, value in measured.items()
                    if _same_ref(endpoint["plan"]["checkpoint"], value["endpoint"]["plan"]["checkpoint"])
                    and endpoint["plan"]["epoch"] == value["endpoint"]["epoch"]]
        if len(matching) > 1:
            raise ValueError("more than one VALIDATION endpoint binds the TRAIN checkpoint")
        if matching:
            key, validation = matching[0]
            check_transfer_validation(endpoint, validation)
            val_summary = next(row for row in summaries if (row["arm"], row["epoch"]) == key)
            entry["validation_gap"] = transfer_validation_gap(entry, val_summary)
        else:
            entry["validation_gap"] = {"status": "unavailable", "reason": "no VALIDATION endpoint at the identical checkpoint and reporting age"}
        output.append(entry)
    first = endpoints[0]
    return {"status": "completed", "panel": {"sample_ids": first["panel"]["sample_ids"],
            "field_order": first["assessment"]["field_order"], "field_units": first["assessment"]["field_units"],
            "physical_mask": first["assessment"]["physical_mask"], "members": 4},
            "source_cache": first["position"]["inputs"]["source_cache"], "endpoints": output,
            "bootstrap": {"seed": engine.BOOTSTRAP_SEED, "replicates": engine.REPLICATES,
                          "unit": "paired TRAIN condition; frames share a trajectory"},
            "interpretation": "Fixed approximately 10% TRAIN diagnostic; no TEST or new inference. Lower fair score is better; S=A-positive R. Native and selected location supports are distinct."}


def fixed_startup(paths, fields):
    panels, groups, source_by_binding = [], defaultdict(dict), {}
    for label, path in paths:
        data = engine.load(path)
        binding = data.get("binding", {})
        ids = binding.get("sample_ids", [])
        if (data.get("schema") != "car_round10_train800_field_probe_v1" or data.get("status") != "completed"
                or data.get("test_locked") is not True or len(ids) != 800 or len(set(ids)) != 800
                or data.get("members") != 2 or binding.get("field_order") != fields):
            raise ValueError("matched complete TRAIN800/J2 startup receipt required")
        identity = json.dumps(binding, sort_keys=True)
        source = np.asarray(data["SOURCE"]["member_mse_model_units"], float)
        if source.shape != (800, len(fields)) or not np.isfinite(source).all() or (source.mean(0) <= 0).any():
            raise ValueError("finite positive SOURCE field baseline required")
        if identity in source_by_binding and not np.array_equal(source_by_binding[identity], source):
            raise ValueError("fixed startup SOURCE values differ")
        source_by_binding[identity] = source
        age = data["reporting_epoch"]
        side = "child" if age else "SOURCE"
        arrays = {key: np.asarray(data[side][key], float) for key in
                  ("member_mse_model_units", "mean_output_mse_model_units", "unbiased_member_variance_model_units")}
        member, mean, variance = arrays.values()
        if any(value.shape != source.shape or not np.isfinite(value).all() for value in arrays.values()):
            raise ValueError("incomplete startup mean/member/spread rows")
        if not np.allclose(member, mean+.5*variance, rtol=2e-5, atol=1e-8):
            raise ValueError("startup J2 member/mean/variance identity differs")
        ratio = member.mean(0)/source.mean(0)
        indices = np.random.default_rng(engine.BOOTSTRAP_SEED).integers(0,800,size=(engine.REPLICATES,800))
        estimates = np.concatenate([member[chunk].mean(1)/source[chunk].mean(1)
                                    for chunk in np.array_split(indices,32)])
        summary = {"label": label, "epoch": age, "receipt": ref(path), "ratio": ratio.tolist(),
            "interval_95": np.quantile(estimates,[.025,.975],axis=0).tolist(),
            "member": member.mean(0).tolist(), "mean_output": mean.mean(0).tolist(),
            "unbiased_member_variance": variance.mean(0).tolist()}
        panels.append(summary)
        if age:
            if age in groups[label]:
                raise ValueError("duplicate startup recipe and age")
            groups[label][age] = (identity, ratio)
    if len(source_by_binding) > 1:
        raise ValueError("startup comparisons require identical panel/member/observation bindings")
    areas = {}
    for label, ages in groups.items():
        if set(ages) != {50,100}:
            continue
        values = np.stack([np.ones(len(fields)), ages[50][1], ages[100][1]])
        areas[label] = trapezoid(np.maximum(values-1.,0.), [0,50,100], axis=0).tolist()
    return {"panels": panels, "coarse_positive_drift_ratio_epoch_area": areas,
                "interpretation": "Fixed TRAIN800 at ages0/50/100; piecewise trapezoidal area, distinct from every-action changing-draw online area."}


def costs(campaign, assessments, tasks, transfers=()):
    path = campaign / "operations/gpu_ledger.json"
    ledger_available = path.exists()
    ledger = engine.load(path) if ledger_available else {}
    closed = ledger.get("closed", [])
    seconds = sum(row["seconds"] for row in closed)
    timings, seen = [], set()
    counted_leases = set()

    def number(value):
        return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0

    def add(kind, receipt, item, *, scope, token=None, timing=None, covered=False):
        receipt = Path(receipt).resolve()
        if receipt in seen:
            return
        seen.add(receipt)
        timing = item if timing is None else timing
        cpu = timing.get("cpu_seconds")
        wall = timing.get("wall_seconds")
        if scope == "gpu_enclosed" and not token:
            scope = "unknown"
        included = bool(number(cpu) and scope != "unknown" and not covered)
        timings.append({"kind": kind, "receipt": str(receipt), "status": item.get("status", "unknown"),
            "scope": scope, "lease_token": token, "cpu_seconds": cpu if number(cpu) else None,
            "wall_seconds": wall if number(wall) else None, "included": included,
            "covered_by_lease": covered})

    # These process-tree measurements already include every child stage within a
    # closed GPU lease. Do not add the corresponding assessment a second time.
    for row in closed:
        token = row["token"]
        receipt = campaign / "operations/completions" / f"{token}.json"
        item = engine.load(receipt) if receipt.exists() else {}
        user, system = item.get("child_user_cpu_seconds"), item.get("child_system_cpu_seconds")
        cpu = user + system if number(user) and number(system) else None
        if cpu is not None:
            counted_leases.add(token)
        add("gpu_lease_process_tree", receipt, item, scope="gpu_enclosed", token=token,
            timing={"cpu_seconds": cpu, "wall_seconds": item.get("seconds")})

    for receipt in (*assessments, *tasks):
        item = engine.load(receipt)
        if not item.get("schema", "").startswith("car_round10_"):
            continue
        inside = item.get("cpu_inside_gpu_lease")
        scope = "gpu_enclosed" if inside is True else "cpu_only" if inside is False else "unknown"
        token = item.get("lease_token")
        add("validation_assessment_or_task", receipt, item, scope=scope, token=token,
            covered=scope == "gpu_enclosed" and token in counted_leases)

    # The SOURCE job wraps both cache position and State work. Its process-tree
    # timing replaces the nested manifest timing; the two must not be summed.
    source_receipt = campaign / "operations/Source_TRAIN800_Transfer_Cache_v1/receipt.json"
    source_job = engine.load(source_receipt) if source_receipt.exists() else None
    if source_job is not None or transfers:
        add("transfer_source_cache_job", source_receipt, source_job or {}, scope="cpu_only")

    source_manifests, created_in_position, source_state_timed = {}, set(), False
    unknown_core_reuse = []
    for receipt in transfers:
        receipt = Path(receipt)
        item = engine.load(receipt)
        if item.get("schema") != "car_round10_transfer_result_v1":
            raise ValueError("Round 10 transfer cost requires a transfer result")
        add("transfer_core_and_summary", receipt, item, scope="cpu_only")
        if not isinstance(item.get("core_reused"), bool):
            unknown_core_reuse.append(str(receipt.resolve()))
        if item.get("core_reused") is True:
            original = item.get("core_receipt")
            original_path = Path(original["path"]) if isinstance(original, dict) and original.get("path") else receipt.parent / "result/receipt.json"
            original_item = engine.load(original_path) if original_path.exists() else {}
            add("transfer_reused_core", original_path, original_item, scope="cpu_only")

        position_path = receipt.parent / "position_readout.json"
        position = engine.load(position_path) if position_path.exists() else {}
        add("transfer_position", position_path, position, scope="cpu_only", timing=position.get("timing", {}))
        cache = position.get("inputs", {}).get("source_cache", {})
        if isinstance(cache, dict) and cache.get("path"):
            cache_path = Path(cache["path"]).resolve()
            source_manifests[cache_path] = engine.load(cache_path) if cache_path.exists() else {}
            if position.get("source_cache_created") is True:
                created_in_position.add(cache_path)

        timing_dir = receipt.parent / "state_readout_timings"
        state_timings = sorted(timing_dir.glob("*.json")) if timing_dir.is_dir() else []
        if not state_timings:
            # Earlier completed companions may have no timer. Their cost remains
            # unknown; never infer it from a neighboring endpoint.
            add("transfer_state", receipt.parent / "state_readout.json", {}, scope="unknown")
        candidate_timed = False
        for timing_path in state_timings:
            state = engine.load(timing_path)
            source_state_timed |= "SOURCE" in state.get("requested", [])
            candidate_timed |= "candidate" in state.get("requested", [])
            inside = state.get("cpu_inside_gpu_lease")
            scope = "gpu_enclosed" if inside is True else "cpu_only" if inside is False else "unknown"
            token = state.get("lease_token")
            add("transfer_state", timing_path, state, scope=scope, token=token,
                covered=scope == "gpu_enclosed" and token in counted_leases)
        candidate_state = receipt.parent / "state_readout.json"
        if state_timings and candidate_state.exists() and not candidate_timed:
            add("transfer_state_unmeasured", candidate_state, {}, scope="unknown")

    if source_job is None or not number(source_job.get("cpu_seconds")):
        for manifest, item in source_manifests.items():
            if manifest not in created_in_position:
                add("transfer_source_position_partial", manifest, item, scope="cpu_only", timing=item.get("timing", {}))
            source_state = manifest.parent / "state_ars_train800_v1.json"
            if source_state.exists() and not source_state_timed:
                add("transfer_source_state_unmeasured", source_state, {}, scope="unknown")

    def total(scope):
        return sum(row["cpu_seconds"] for row in timings if row["included"] and row["scope"] == scope)

    enclosed, separate = total("gpu_enclosed"), total("cpu_only")
    unknown = sum(row["cpu_seconds"] for row in timings
                  if row["scope"] == "unknown" and row["cpu_seconds"] is not None)
    missing = sum(row["cpu_seconds"] is None for row in timings)
    return {"status": ("unavailable" if not ledger_available else
                        "active_cost_not_final" if ledger.get("active") else "closed"),
        "occupied_gpu_seconds": seconds if ledger_available else None,
        "occupied_gpu_hours": seconds/3600 if ledger_available else None, "cap_gpu_hours": 64,
        "closed_lease_count": len(closed) if ledger_available else None,
        "active_lease_count": len(ledger.get("active", {})) if ledger_available else None,
        "active_reserved_seconds": sum(row["max_seconds"] for row in ledger.get("active", {}).values()) if ledger_available else None,
        "by_phase_seconds": ({phase:sum(row["seconds"] for row in closed if row["phase"]==phase)
                           for phase in sorted({row["phase"] for row in closed})} if ledger_available else None),
        "failed_or_paused_lease_seconds": (sum(row["seconds"] for row in closed if row["status"]!="completed")
                                        if ledger_available else None),
        "cpu_process_seconds_known": enclosed + separate,
        "cpu_gpu_enclosed_seconds_known": enclosed, "cpu_only_seconds_known": separate,
        "cpu_unknown_scope_seconds_known": unknown,
        "cpu_scope_unknown_receipts": sum(row["scope"] == "unknown" and row["cpu_seconds"] is not None for row in timings),
        "cpu_missing_receipts": missing, "cpu_timings": timings, "transfer_core_reuse_unknown": unknown_core_reuse,
        "cpu_cost_notes": ["Unknown-scope timings are excluded from the total to avoid counting GPU-enclosed work twice.",
            "A completed transfer wrapper without core_reused metadata cannot establish whether an earlier reused core attempt is included; unrecorded failed work remains unknown.",
            "CPU-only elapsed times are individual job durations and may overlap; they are not a wall-clock tail."],
        "ledger": ref(path) if ledger_available else None, "scope": "Round10 only. GPU lease CPU process trees include training and enclosed assessment; CPU is not added to occupied GPU hours. SOURCE pretraining and unrecorded failed work are unknown."}


def build(args):
    endpoints = [engine.load_endpoint(path) for path in args.assessment]
    if not endpoints:
        raise ValueError("at least one completed matched endpoint is required")
    first = endpoints[0]
    for endpoint in endpoints[1:]:
        check_common(first, endpoint)
    ids, fields = first["panel"]["sample_ids"], first["assessment"]["field_order"]
    if ids != [f"trajectory_000000:{index}" for index in range(8000,8100)]:
        raise ValueError("the declared VALIDATION100 IDs8000-8099 are required")
    rng = np.random.default_rng(engine.BOOTSTRAP_SEED)
    indices = rng.integers(0,100,size=(engine.REPLICATES,100))
    # Retain the existing fixed ten contiguous blocks as a sensitivity, with
    # paired model draws and no optimizer/selection interpretation.
    block_draws = np.random.default_rng(engine.BOOTSTRAP_SEED).integers(0,10,size=(engine.REPLICATES,10))
    blocks = np.arange(100).reshape(10,10)[block_draws].reshape(engine.REPLICATES,100)
    measured, latest, summaries = {}, {}, []
    for endpoint in endpoints:
        key = endpoint["arm"], endpoint["epoch"]
        if key in measured:
            raise ValueError("duplicate arm and age")
        metrics, *arrays = engine.endpoint_metrics(endpoint, indices)
        block_metrics, *_ = engine.endpoint_metrics(endpoint, blocks)
        measured[key] = {"endpoint": endpoint, "arrays": arrays}
        if key[0] not in latest or key[1] > latest[key[0]]["epoch"]:
            latest[key[0]] = endpoint
        summaries.append({"arm": key[0], "epoch": key[1], "receipt": endpoint["wrapper"],
            "checkpoint": endpoint["plan"]["checkpoint"], "native_bank": endpoint["banks"]["native"]["ref"],
            "metrics": metrics, "temporal_block_sensitivity": block_metrics,
            "historical_reference": endpoint["training"].get("schema") != "car_round10_training_result_v1"})
    comparisons = []
    for age in sorted({age for _,age in measured}):
        pairs = [(SPATIAL,BASE,"spatial_minus_base"),
                 (BASE,"ProgressiveBudget_BaseShape","release100_minus_historical_release50"),
                 (BASE,"StaticBudget_BaseShape","release100_minus_historical_static")]
        for left,right,kind in pairs:
            if (left,age) in measured and (right,age) in measured:
                comparisons.append({"kind": kind, "epoch": age, "left": left, "right": right,
                    "metrics": engine._contrast(measured[left,age],measured[right,age],indices),
                    "temporal_block_sensitivity": engine._contrast(measured[left,age],measured[right,age],blocks),
                    "interpretation": "Matched-age live package contrast" if kind=="spatial_minus_base" else "Cross-round contrast, not a fresh randomized schedule replication"})
    histories = {arm:engine.training_history(endpoint) for arm,endpoint in latest.items()
                 if endpoint["training"].get("schema") == "car_round10_training_result_v1"}
    action_exposure = {arm: online_action_exposure(history) for arm, history in histories.items()}
    historical_exposure = {"status": "unavailable", "reason": "No completed historical release-50 Base endpoint supplied."}
    if "ProgressiveBudget_BaseShape" in latest:
        try:
            historical = engine.training_history(latest["ProgressiveBudget_BaseShape"])
            if len(historical["raw_epochs"]) < 100:
                raise ValueError("Historical release-50 Base has fewer than 100 complete epochs.")
            for history in histories.values():
                if (historical["fields"] != history["fields"]
                        or historical["steps_per_epoch"] != history["steps_per_epoch"]
                        or not np.allclose(historical["reference_member_mse"], history["reference_member_mse"],
                                           rtol=1e-12, atol=1e-15)):
                    raise ValueError("Historical field order, clock or SOURCE reference differs.")
                configs = [yaml.safe_load((Path(item["run"]) / "resolved_config.yaml").read_text())
                           for item in (historical, history)]
                budgets = [item["optimization"]["multitask"]["fidelity_budget"] for item in configs]
                if (budgets[0].get("denominator_floor", 1e-8) != budgets[1].get("denominator_floor", 1e-8)
                        or not _same_ref(budgets[0].get("reference_artifact"), budgets[1].get("reference_artifact"))):
                    raise ValueError("Historical denominator floor or SOURCE reference artifact differs.")
            historical = dict(historical, raw_epochs=historical["raw_epochs"][:100])
            historical_exposure = {"status": "completed", "result": online_action_exposure(historical),
                "interpretation": "Completed cross-round release-50 Base reference, not a fresh randomized schedule replication."}
        except (OSError, KeyError, TypeError, ValueError) as error:
            historical_exposure = {"status": "unavailable", "reason": str(error)}
    task_results = []
    for path in args.task:
        item = engine.load(path)
        key = item.get("arm"),item.get("epoch")
        if key not in measured or item.get("schema") != "car_round10_validation_tasks_v1" or item.get("status")!="completed":
            raise ValueError("tasks must bind an assessed Round10 endpoint")
        if item["child_native"]!=measured[key]["endpoint"]["banks"]["native"]["ref"]:
            raise ValueError("task bank differs from its endpoint")
        data = engine.load(checked_ref(item["tasks"]))
        task_results.append({"arm": key[0],"epoch": key[1],"paired": data["paired"],"receipt": ref(path)})
    probes = [tuple(value.split("=",1)) for value in args.probe]
    transfer = transfer_readout(getattr(args, "transfer", []), measured, summaries, getattr(args, "threads", 2))
    return {"schema": "car_round10_learning_readout_v1", "status": "completed", "test_locked": True,
        "validation": {"sample_ids": ids, "field_order": fields, "field_units": first["assessment"]["field_units"],
            "physical_mask": first["assessment"]["physical_mask"], "members": 4,
            "example_selection": first["member"]["example_selection"],
            "interpretation": "Reused development panel on one trajectory; point field limits <=1.10, intervals descriptive."},
        "endpoints": summaries,"comparisons": comparisons,"histories": histories,
        "online_early_area": engine.online_early_area(histories), "online_action_exposure": action_exposure,
        "historical_release50_action_exposure": historical_exposure, "startup": fixed_startup(probes,fields),
        "tasks": task_results,"cost": costs(args.campaign.resolve(),args.assessment,args.task, getattr(args, "transfer", [])),
        "transfer": transfer,
        "bootstrap": {"seed": engine.BOOTSTRAP_SEED,"replicates": engine.REPLICATES,"unit": "paired condition",
                       "sensitivity": "ten fixed contiguous temporal blocks"},
        "nomination_policy": "Field point limits, useful PH, incremental common-observer position, other SSS/task costs and repeatability are separate decisions; no early scalar veto."}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign",type=Path)
    parser.add_argument("--assessment",type=Path,action="append",default=[])
    parser.add_argument("--task",type=Path,action="append",default=[])
    parser.add_argument("--probe",action="append",default=[],metavar="LABEL=RECEIPT")
    parser.add_argument("--transfer",type=Path,action="append",default=[],metavar="TRANSFER_RESULT")
    parser.add_argument("--threads",type=int,default=2,help="CPU threads for missing cached State companions")
    parser.add_argument("--output",type=Path)
    parser.add_argument("--prepare-transfer-source",type=Path,metavar="ATTEMPT",
                        help="prepare shared SOURCE caches from a transfer plan before child generation")
    parser.add_argument("--source-cache",type=Path,help="declared campaign SOURCE cache directory")
    args=parser.parse_args()
    if args.prepare_transfer_source:
        if not args.source_cache or args.campaign or args.output or args.assessment or args.transfer or args.task or args.probe:
            parser.error("source preparation requires only --prepare-transfer-source, --source-cache and optional --threads")
        print(json.dumps(prepare_transfer_source(args.prepare_transfer_source, args.source_cache, args.threads), indent=2))
        return
    if args.campaign is None or args.output is None or args.source_cache is not None:
        parser.error("readout requires --campaign and --output; --source-cache is only for source preparation")
    atomic_json(args.output,build(args))


if __name__=="__main__":
    main()
