#!/usr/bin/env python3
"""Read matched, completed R11 and inherited VALIDATION100/J4 cached scores.

No model, observer, checkpoint selection, history journal or GPU ledger runs.
The historical-only mode qualifies this reader without creating R11 results.
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

CODE = Path(__file__).resolve().parents[2]
ROOT = Path(os.environ.get("CAR_REPO_ROOT", str(CODE))).resolve()
sys.path[:0] = [str(CODE / "src"), str(CODE)]

import numpy as np
import yaml

from phycoflow_reconstruction.evaluation.adaptive_campaign import atomic_json
from scripts.analysis import car_round9_learning_readout as engine
from scripts.analysis.car_round8_cached_summary import checked_ref, paired_interval, ref
from scripts.analysis.car_round8_learning_summary import check_common, same_ref
from scripts.posttraining import car_round11_extension as extension
from scripts.posttraining.assess_car_round8 import context

HISTORICAL = ("R9_StaticBase300", "R9_StaticBase500", "R10_Base300", "R10_Base500", "R10_Base1000")
VALIDATION_IDS = [f"trajectory_000000:{index}" for index in range(8000, 8100)]
ALLOWANCES = {"Progressive100_MemberMSE03_BaseShape": 0.03,
              "Progressive100_MemberMSE05_BaseShape": 0.05}
SOURCE_MSE_FLOOR = 1e-15
RISK_NAMES = ("member_mse", "ensemble_mean_mse", "population_spread")


def sample_indices():
    """Preserve the existing frame and ten contiguous temporal-block bootstrap."""
    indices = np.random.default_rng(engine.BOOTSTRAP_SEED).integers(0, 100, size=(engine.REPLICATES, 100))
    draw = np.random.default_rng(engine.BOOTSTRAP_SEED).integers(0, 10, size=(engine.REPLICATES, 10))
    blocks = np.arange(100).reshape(10, 10)[draw].reshape(engine.REPLICATES, 100)
    return indices, blocks


def extension_contract(campaign, authorization):
    """Read the explicit horizon amendment without changing scientific inputs."""
    if authorization is None:
        return None
    path = checked_ref(authorization) if isinstance(authorization, dict) else Path(authorization)
    return extension.validate_extension(campaign, path)


def extension_endpoint(campaign, authorization, *, epoch, training, checkpoint, prepared=None):
    if authorization is None:
        raise ValueError("epochs 1250/1500 require the explicit extension authorization")
    contract = extension_contract(campaign, authorization)
    extension.validate_endpoint(contract, training, epoch)
    checked_ref(checkpoint)
    if (checkpoint["sha256"] != training["checkpoint"]["sha256"]
            or (prepared is not None and prepared != contract["extension_matrix"])):
        raise ValueError("assessed extension checkpoint or prepared matrix differs")
    return contract["authorization"]


def load_endpoint(path, *, extension_authorization=None):
    """Expose the established R9-style endpoint, including unchanged bank identities."""
    path = Path(path).resolve(strict=True)
    wrapper = engine.load(path)
    if wrapper.get("schema") != "car_round11_validation_assessment_v1":
        endpoint = engine.load_endpoint(path)
    else:
        if (wrapper.get("status") != "completed" or wrapper.get("split") != "validation"
                or wrapper.get("members") != 4 or wrapper.get("test_locked") is not True):
            raise ValueError("completed R11 VALIDATION100/J4 assessment required")
        result = engine.load(checked_ref(wrapper["assessment"]))
        plan_path = checked_ref(result["plan"])
        plan, spec, panel, source = context(plan_path.parent)
        ids = panel["sample_ids"]
        if (plan.get("campaign_round") != 11 or plan.get("arm") != wrapper.get("arm")
                or plan.get("epoch") != wrapper.get("epoch") or wrapper.get("sample_ids") != ids
                or result.get("status") != "completed" or result.get("split") != "validation"
                or result.get("members") != 4 or result.get("sample_ids") != ids
                or result.get("test_locked") is not True):
            raise ValueError("R11 result, plan, literal age or panel differs")
        generation = engine.load(checked_ref(result["generation"]))
        if generation.get("status") != "completed" or not same_ref(generation.get("plan"), ref(plan_path)):
            raise ValueError("completed matching generation receipt required")
        assessment = engine.load(checked_ref(result["assessment"]))
        member = engine.load(checked_ref(result["member_mse_summary"]))
        scale = engine.load(checked_ref(result["scale_summary"]))
        position = engine.load(checked_ref(result["position_readout"]))
        relation = engine.load(checked_ref(result["relation_context"]))
        decomposition = engine.load(checked_ref(member["inputs"]["decomposition"]))
        banks = {}
        for support in ("native", "selected"):
            bank_path = checked_ref(generation["banks"][support])
            bank = engine.load(bank_path)
            if (assessment.get("child_" + support) != generation["banks"][support]
                    or bank.get("status") != "completed" or bank.get("split") != "validation"
                    or bank.get("support") != support or bank.get("sample_ids") != ids
                    or bank.get("members") != 4 or bank.get("checkpoint_sha256") != plan["checkpoint"]["sha256"]):
                raise ValueError(f"R11 {support} bank or checkpoint differs")
            banks[support] = {"path": bank_path, "receipt": bank, "ref": generation["banks"][support]}
        training = engine.load(checked_ref(plan["round11_training_result"]))
        if (training.get("schema") != "car_round11_training_result_v1"
                or training.get("arm") != wrapper["arm"] or training.get("target_reached") is not True
                or training.get("test_locked") is not True or not training.get("run_dir")
                or training.get("reporting_epoch", -1) < plan["epoch"]):
            raise ValueError("completed R11 training receipt must cover the assessed age")
        source_path = checked_ref(assessment["source_native"])
        endpoint = {"arm": wrapper["arm"], "epoch": wrapper["epoch"], "wrapper": ref(path), "result": result,
            "plan": plan, "spec": spec, "panel": panel, "assessment": assessment, "member": member, "scale": scale,
            "position": position, "relation": relation, "decomposition": decomposition, "banks": banks,
            "source_bank": {"path": source_path, "receipt": source}, "training": training}
        if plan["epoch"] > 1000:
            endpoint["extension_authorization"] = extension_endpoint(spec["campaign_root"],
                extension_authorization, epoch=plan["epoch"], training=training,
                checkpoint=plan["checkpoint"], prepared=plan["prepared"])
        field = engine.load(checked_ref(wrapper["field"]))
        if (field.get("schema") != "car_round11_member_field_readout_v1"
                or field.get("sample_ids") != ids or field.get("members") != 4
                or field.get("split") != "validation" or field.get("test_locked") is not True):
            raise ValueError("R11 field companion is not the same VALIDATION100/J4 panel")
        endpoint["round11_field"] = field
    ids = endpoint["panel"]["sample_ids"]
    if ids != VALIDATION_IDS:
        raise ValueError("the existing ordered VALIDATION100 IDs8000-8099 are required")
    for name in ("assessment", "decomposition", "position", "relation"):
        value = endpoint[name]
        if (value.get("status") != "completed" or value.get("split") != "validation"
                or value.get("members") != 4 or value.get("sample_ids") != ids
                # The hash-bound legacy Scale decomposition has no lock key;
                # its locked assessment/plan supplies that existing contract.
                or value.get("test_locked", name == "decomposition") is not True):
            raise ValueError(f"completed matched {name} is required; startup J2/TRAIN is distinct")
    for name in ("decomposition", "position", "relation"):
        if [row.get("sample_id") for row in endpoint[name]["records"]] != ids:
            raise ValueError(f"saved {name} condition order differs")
    saved_path = checked_ref(endpoint["spec"]["run_config"])
    config = yaml.safe_load(saved_path.read_text())
    epsilon = float(config["optimization"]["multitask"]["fidelity_budget"]["relative_increase"])
    if epsilon not in (0.03, 0.05, 0.1):
        raise ValueError("only declared R11 and inherited historical allowances are in scope")
    if "round11_field" in endpoint and (
            endpoint["arm"] not in ALLOWANCES or epsilon != ALLOWANCES[endpoint["arm"]]
            or endpoint["round11_field"].get("relative_member_mse_allowance") != epsilon):
        raise ValueError("R11 arm, saved allowance and field companion differ")
    endpoint["declared_allowance"] = epsilon
    return endpoint


def risk_arrays(endpoint, side):
    values = engine._risk_arrays(endpoint, side)
    return {"member_mse": values["member_mse"], "ensemble_mean_mse": values["ensemble_mean_mse"],
            "population_spread": 0.75 * values["unbiased_member_variance"]}


def pooled_root_difference(left, right, indices):
    """RMSE/RMS-spread changes use square roots after pooling, including resamples."""
    if (left < 0).any() or (right < 0).any():
        raise ValueError("nonnegative squared-risk quantities required for pooled roots")
    samples = np.concatenate([np.sqrt(left[chunk].mean(1)) - np.sqrt(right[chunk].mean(1))
                              for chunk in np.array_split(indices, 32) if len(chunk)])
    return {"mean": (np.sqrt(left.mean(0)) - np.sqrt(right.mean(0))).tolist(),
            "interval_95": np.quantile(samples, [.025, .975], axis=0).tolist()}


def point_limits(ratios, *, allowance):
    fields = [None if value is None else bool(value <= 1 + allowance) for value in ratios]
    return {"point_limit": 1 + allowance, "field_pass": fields,
            "all_fields_pass": False if False in fields else None if None in fields else True,
            "rule": "Inclusive pooled member-MSE ratio point rule; interval endpoints are not gates."}


def field_statistics(endpoint, indices, blocks):
    source, child = (risk_arrays(endpoint, side) for side in ("SOURCE", "candidate"))
    fields, units = endpoint["assessment"]["field_order"], endpoint["assessment"]["field_units"]
    denominator = source["member_mse"].mean(0)
    valid = denominator > SOURCE_MSE_FLOOR
    ratios = [float(child["member_mse"][:, index].mean() / denominator[index]) if valid[index] else None
              for index in range(len(fields))]
    intervals, ratio_intervals = {}, {}
    for label, sample in (("paired_conditions", indices), ("ten_block", blocks)):
        intervals[label] = {name: {
            "source": paired_interval(source[name], sample), "candidate": paired_interval(child[name], sample),
            "candidate_minus_source": paired_interval(child[name] - source[name], sample),
            "pooled_root_candidate_minus_source": pooled_root_difference(child[name], source[name], sample),
        } for name in RISK_NAMES}
        top = np.concatenate([child["member_mse"][chunk].mean(1) for chunk in np.array_split(sample, 32) if len(chunk)])
        bottom = np.concatenate([source["member_mse"][chunk].mean(1) for chunk in np.array_split(sample, 32) if len(chunk)])
        ratio_intervals[label] = [np.quantile(top[:, index] / bottom[:, index], [.025, .975]).tolist()
            if valid[index] and (bottom[:, index] > SOURCE_MSE_FLOOR).all() else None
            for index in range(len(fields))]
    table = []
    for index, field in enumerate(fields):
        unit = units[index] if units[index] else "unknown"
        row = {"field": field, "unit": unit, "member_ratio": ratios[index],
               "member_ratio_interval_95": ratio_intervals["paired_conditions"][index],
               "temporal_block_member_ratio_interval_95": ratio_intervals["ten_block"][index],
               "source_denominator": float(denominator[index]),
               "relative_comparison_defined": bool(valid[index]), "point_pass": {}}
        for side, values in (("source", source), ("candidate", child)):
            row[side] = {key: float(values[key][:, index].mean()) for key in RISK_NAMES}
            row[side].update(member_rmse=math.sqrt(row[side]["member_mse"]),
                ensemble_mean_rmse=math.sqrt(row[side]["ensemble_mean_mse"]),
                population_spread_rms=math.sqrt(row[side]["population_spread"]))
        row["candidate_minus_source"] = {key: row["candidate"][key] - row["source"][key]
            for key in (*RISK_NAMES, "member_rmse", "ensemble_mean_rmse", "population_spread_rms")}
        for allowance in (0.03, 0.05):
            row["point_pass"][f"{1 + allowance:.2f}"] = None if ratios[index] is None else ratios[index] <= 1 + allowance
        table.append(row)
    decisions = {f"{1 + allowance:.2f}": point_limits(ratios, allowance=allowance) for allowance in (0.03, 0.05)}
    decisions["declared"] = point_limits(ratios, allowance=endpoint["declared_allowance"])
    return {"fields": table, "intervals": intervals, "point_decisions": decisions,
            "ratio_denominator_near_zero_floor": SOURCE_MSE_FLOOR,
            "ratio_undefined_rule": "Use the reported raw risk differences; do not divide by a near-zero SOURCE value.",
            "root_definition": "Square root of pooled MSE; population_spread_rms is an RMS member deviation, not a reconstruction RMSE."}


def _historical_task_index(inputs):
    plan = checked_ref(inputs["historical_banks"]["R10_Base1000"])
    path = plan.parent.parent / "Review1000_v1/readout.json"
    if not path.is_file():
        return {}, None
    value = engine.load(path)
    return {(entry["arm"], entry["epoch"]): entry["receipt"]
            for entry in value["review1000"]["tasks"].values()}, ref(path)


def task_metrics(path, endpoint, indices, blocks):
    wrapper = engine.load(path)
    if (wrapper.get("status") != "completed" or wrapper.get("split") != "validation"
            or wrapper.get("members") != 4 or wrapper.get("test_locked") is not True
            or wrapper.get("arm") != endpoint["arm"] or wrapper.get("epoch") != endpoint["epoch"]
            or wrapper.get("child_native") != endpoint["banks"]["native"]["ref"]):
        raise ValueError("completed task wrapper must bind this literal native endpoint")
    data = engine.load(checked_ref(wrapper["tasks"]))
    spec = engine.load(checked_ref(data["spec"]))
    ids = endpoint["panel"]["sample_ids"]
    if (data.get("status") != "completed" or data.get("split") != "validation" or data.get("sample_ids") != ids
            or data.get("source_native") != endpoint["assessment"]["source_native"]
            or any([row["sample_id"] for row in data["rows"][side]] != ids for side in ("SOURCE", "candidate"))):
        raise ValueError("task panel, matched SOURCE or condition order differs")
    for name in ("event", "regional_task"):
        checked_ref(data[name])
        if not same_ref(data[name], endpoint["spec"][name]):
            raise ValueError("unoptimized task definition differs")
    if spec["task_normalizers"] != endpoint["spec"]["task_normalizers"]:
        raise ValueError("frozen task normalization differs")
    arrays, scores = {}, {}
    for name in ("event", "regional"):
        unit = float(spec["task_normalizers"][name])
        source = np.asarray([row[name + "_score"] for row in data["rows"]["SOURCE"]], dtype=float)
        child = np.asarray([row[name + "_score"] for row in data["rows"]["candidate"]], dtype=float)
        if not np.isfinite((source, child)).all() or not math.isfinite(unit) or unit <= 0:
            raise ValueError("finite task scores and positive frozen TRAIN normalization required")
        arrays[name] = {"SOURCE": source, "candidate": child, "unit": unit}
        scores[name] = {"normalizer": unit, "source_mean_raw": float(source.mean()),
            "candidate_mean_raw": float(child.mean()), "candidate_minus_source_raw": {
                label: paired_interval(child - source, sample)
                for label, sample in (("paired_conditions", indices), ("ten_block", blocks))},
            "candidate_minus_source_normalized": {label: paired_interval((child - source) / unit, sample)
                for label, sample in (("paired_conditions", indices), ("ten_block", blocks))}}
    return {"status": "completed", "receipt": ref(path), "tasks": wrapper["tasks"], "scores": scores,
            "definitions": {name: data[name] for name in ("event", "regional_task")}}, arrays


def _contrast(left, right, sample):
    lhs, rhs = left, right
    if lhs["endpoint"]["arm"] == rhs["endpoint"]["arm"]:
        lhs = {**lhs, "endpoint": {**lhs["endpoint"], "arm": "later_endpoint"}}
        rhs = {**rhs, "endpoint": {**rhs["endpoint"], "arm": "earlier_endpoint"}}
    out = engine._contrast(lhs, rhs, sample)
    ls, lc = (risk_arrays(left["endpoint"], side) for side in ("SOURCE", "candidate"))
    rs, rc = (risk_arrays(right["endpoint"], side) for side in ("SOURCE", "candidate"))
    for name in RISK_NAMES:
        if not np.allclose(ls[name], rs[name], rtol=1e-10, atol=1e-12):
            raise ValueError("paired checkpoint comparison requires identical SOURCE risk rows")
    out["field_risk_difference"] = {name: paired_interval(lc[name] - rc[name], sample) for name in RISK_NAMES}
    out["field_pooled_root_difference"] = {name: pooled_root_difference(lc[name], rc[name], sample) for name in RISK_NAMES}
    if left["task_arrays"] and right["task_arrays"]:
        out["tasks"] = {}
        for name in ("event", "regional"):
            la, ra = left["task_arrays"][name], right["task_arrays"][name]
            if la["unit"] != ra["unit"] or not np.array_equal(la["SOURCE"], ra["SOURCE"]):
                raise ValueError("paired tasks require the same SOURCE and frozen normalization")
            delta = la["candidate"] - ra["candidate"]
            out["tasks"][name] = {"raw": paired_interval(delta, sample),
                                  "normalized": paired_interval(delta / la["unit"], sample)}
    else:
        out["tasks"] = {"status": "pending", "reason": "one or both completed task wrappers are absent"}
    return out


def comparison_pairs(items, *, historical_only=False):
    """Only planned historical, matched-budget and observed-age contrasts."""
    pairs = set()
    candidates = [key for key, value in items.items() if value["kind"] == "round11"]
    for key in candidates:
        age = items[key]["endpoint"]["epoch"]
        for reference in ("R9_StaticBase300", "R9_StaticBase500", f"R10_Base{age}"):
            if reference in items:
                pairs.add((key, reference))
    groups = defaultdict(list)
    for key in candidates:
        groups[items[key]["endpoint"]["arm"]].append(key)
    for keys in groups.values():
        keys.sort(key=lambda key: items[key]["endpoint"]["epoch"])
        pairs.update(zip(keys[1:], keys[:-1]))
    selected = {items[key]["endpoint"]["epoch"]: key for key in candidates
                if items[key]["endpoint"]["arm"] == extension.ARM}
    for age in extension.AGES:
        if age in selected:
            pairs.update((selected[age], selected[reference]) for reference in (300, 500, 1000)
                         if reference in selected)
    for age in (100, 300, 500, 1000):
        arms = {items[key]["endpoint"]["arm"]: key for key in candidates
                if items[key]["endpoint"]["epoch"] == age}
        if all(arm in arms for arm in ALLOWANCES):
            pairs.add((arms["Progressive100_MemberMSE03_BaseShape"], arms["Progressive100_MemberMSE05_BaseShape"]))
    if historical_only:
        pairs.update(("R10_Base1000", key) for key in ("R10_Base300", "R10_Base500", "R9_StaticBase300", "R9_StaticBase500"))
    return sorted(pairs)


def build(campaign, assessment_paths, task_paths=(), *, historical_only=False, extension_authorization=None):
    campaign = Path(campaign).resolve(strict=True)
    contract = extension_contract(campaign, extension_authorization)
    inherited_path = campaign / "sources/inherited_inputs.json"
    inputs = engine.load(inherited_path)
    if inputs.get("schema") != "car_round11_inherited_inputs_v1" or inputs.get("test_locked") is not True:
        raise ValueError("sealed Round11 inherited input index required")
    if not assessment_paths and not historical_only:
        raise ValueError("supply completed R11 assessments or explicitly request historical-only qualification")
    if assessment_paths and historical_only:
        raise ValueError("historical qualification cannot be mixed with new R11 results")
    indices, blocks = sample_indices()
    tasks_by_identity = {}
    for path in task_paths:
        wrapper = engine.load(path)
        key = (wrapper["arm"], wrapper["epoch"])
        if key in tasks_by_identity:
            raise ValueError("duplicate explicit task endpoint")
        tasks_by_identity[key] = Path(path).resolve(strict=True)
    historical_tasks, task_index_ref = _historical_task_index(inputs)
    endpoints = {}
    for name in HISTORICAL:
        plan_path = checked_ref(inputs["historical_banks"][name])
        wrapper = plan_path.parent / ("round9_assessment.json" if name.startswith("R9_") else "round10_assessment.json")
        endpoint = load_endpoint(wrapper)
        if not same_ref(ref(checked_ref(endpoint["result"]["plan"])), inputs["historical_banks"][name]):
            raise ValueError("historical assessment is not bound to the inherited plan")
        endpoints[name] = {"kind": "historical", "endpoint": endpoint}
    for path in assessment_paths:
        endpoint = load_endpoint(path, extension_authorization=contract["authorization"] if contract else None)
        if "round11_field" not in endpoint:
            raise ValueError("--assessment accepts R11 results; inherited controls come from the pinned index")
        if not checked_ref(endpoint["result"]["plan"]).is_relative_to(campaign / "assessment"):
            raise ValueError("R11 assessment is outside the declared campaign")
        key = f"{endpoint['arm']}_Epoch{endpoint['epoch']:03d}"
        if key in endpoints:
            raise ValueError("duplicate R11 arm/age assessment")
        endpoints[key] = {"kind": "round11", "endpoint": endpoint}
    first = endpoints["R10_Base300"]["endpoint"]
    if not same_ref(first["plan"]["source_baseline"], inputs["historical_banks"]["SOURCE_VALIDATION100"]):
        raise ValueError("inherited SOURCE VALIDATION100 differs")
    for spec_name, pin_name in (("core", "common_core"), ("prefit", "common_prefit"),
                               ("expanded_bank", "bank"), ("source_checkpoint", "source_checkpoint")):
        if not same_ref(first["spec"][spec_name], inputs["scientific_inputs"][pin_name]):
            raise ValueError(f"inherited scientific pin differs: {spec_name}")
    summaries, pending = [], []
    for name, entry in endpoints.items():
        endpoint = entry["endpoint"]
        check_common(first, endpoint)
        metrics, *arrays = engine.endpoint_metrics(endpoint, indices)
        temporal = engine.endpoint_metrics(endpoint, blocks)[0]
        field = field_statistics(endpoint, indices, blocks)
        metrics["field"] = field["fields"]
        temporal["field"] = field["fields"]
        entry["arrays"] = arrays
        identity = (endpoint["arm"], endpoint["epoch"])
        task_path = tasks_by_identity.pop(identity, None)
        if task_path is None:
            for filename in ("round11_tasks.json", "round10_tasks.json", "round9_tasks.json"):
                sibling = Path(endpoint["wrapper"]["path"]).parent / filename
                if sibling.is_file():
                    task_path = sibling
                    break
        if task_path is None and identity in historical_tasks:
            task_path = checked_ref(historical_tasks[identity])
        if task_path is None:
            tasks = {"status": "pending", "reason": "completed immutable task wrapper not supplied or present"}
            entry["task_arrays"] = {}
            pending.append({"endpoint": name, "metric": "unoptimized event/regional tasks"})
        else:
            tasks, entry["task_arrays"] = task_metrics(task_path, endpoint, indices, blocks)
        summaries.append({"id": name, "kind": entry["kind"], "arm": endpoint["arm"], "epoch": endpoint["epoch"],
            "receipt": endpoint["wrapper"], "checkpoint": endpoint["plan"]["checkpoint"],
            "original_training_checkpoint": endpoint["plan"]["original_training_checkpoint"],
            "banks": {support: endpoint["banks"][support]["ref"] for support in ("native", "selected")},
            "training_result": endpoint["plan"].get("round11_training_result", endpoint["plan"].get(
                "round10_training_result", endpoint["plan"].get("round9_training_result", endpoint["plan"]["training_result"]))),
            "declared_allowance": endpoint["declared_allowance"], "metrics": metrics,
            "block_sensitivity": temporal, "field_statistics": field, "tasks": tasks,
            "point_decision_scope": "Formal for this R11 recipe's declared limit; 1.03/1.05 are retrospective sensitivities for historical 1.10 recipes."})
        if "extension_authorization" in endpoint:
            summaries[-1]["extension_authorization"] = endpoint["extension_authorization"]
    if tasks_by_identity:
        raise ValueError("explicit task wrapper does not correspond to an included endpoint")
    comparisons = []
    for left, right in comparison_pairs(endpoints, historical_only=historical_only):
        le, re = endpoints[left]["endpoint"], endpoints[right]["endpoint"]
        comparisons.append({"left": left, "right": right, "left_epoch": le["epoch"], "right_epoch": re["epoch"],
            "matched_age": le["epoch"] == re["epoch"], "checkpoint_hashes": {
                "left": le["plan"]["checkpoint"]["sha256"], "right": re["plan"]["checkpoint"]["sha256"]},
            "age_scope": "matched learning age" if le["epoch"] == re["epoch"] else "different learning ages; descriptive checkpoint comparison",
            "paired_conditions": _contrast(endpoints[left], endpoints[right], indices),
            "ten_block": _contrast(endpoints[left], endpoints[right], blocks)})
    first_summary = next(value for value in summaries if value["id"] == "R10_Base300")
    source_fields = [{"field": row["field"], "unit": row["unit"], **row["source"]} for row in first_summary["metrics"]["field"]]
    source_families = {key: value["source_mean"] for key, value in first_summary["metrics"]["families"].items()}
    return {"schema": "car_round11_learning_readout_v1", "status": "partial" if pending else "completed",
        "test_locked": True, "additional_inference": False, "observer_recomputed": False,
        "mode": "historical_qualification" if historical_only else "round11_development_review",
        "inputs": {"inherited": ref(inherited_path), "historical_task_index": task_index_ref,
                   "readout_code": ref(Path(__file__)), "source_baseline": inputs["historical_banks"]["SOURCE_VALIDATION100"],
                   **({"extension_authorization": contract["authorization"]} if contract else {})},
        "validation": {"split": "validation", "members": 4, "sample_ids": first["panel"]["sample_ids"],
            "field_order": first["assessment"]["field_order"], "field_units": first["assessment"]["field_units"],
            "physical_mask": first["assessment"]["physical_mask"], "selected_support": "frozen Q4096 SSS observer",
            "example_selection": first["member"]["example_selection"],
            "selection_use": "VALIDATION is development/selection data, not independent confirmation",
            "bootstrap": {"replicates": engine.REPLICATES, "seed": engine.BOOTSTRAP_SEED,
                "paired_conditions": 100, "temporal_blocks": 10, "frames_per_block": 10,
                "scope": "Within-panel temporal sensitivity; not independent trajectory or training-seed uncertainty."}},
        "source": {"id": "SOURCE", "epoch": 0, "checkpoint": first["spec"]["source_checkpoint"],
            "native_bank": first["assessment"]["source_native"], "selected_bank": first["assessment"]["source_selected"],
            "fields": source_fields, "families": source_families},
        "endpoints": summaries, "comparisons": comparisons, "pending_metrics": pending,
        "required_metrics_complete": not pending, "selection": None, "continuation": None,
        "decision_scope": "No automatic winner, SOURCE promotion, checkpoint selection or continuation. Review all field/PH/Scale/location/task tradeoffs at their literal assessed ages.",
        "limitations": ["All five saved physical-unit labels are unknown; absolute errors retain decoded dataset-field units without assigning physical names.",
            "J4 complete VALIDATION is distinct from changing TRAIN losses and startup TRAIN800/J2.",
            "Native PH is unavailable; PH Shape is the frozen selected-support observable.",
            "No training-cost, history, transfer, deployment or cross-seed claim is computed by this cached score reader."]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--assessment", type=Path, action="append", default=[])
    parser.add_argument("--tasks", type=Path, action="append", default=[])
    parser.add_argument("--historical-only", action="store_true")
    parser.add_argument("--extension-authorization", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get("CAR_ROUND11_LEASE_TOKEN"):
        raise ValueError("release the GPU lease before this CPU-only cached readout")
    campaign = args.campaign.resolve(strict=True)
    parent = campaign / "assessment/analysis"
    output = args.output_dir.resolve()
    if output == parent or not output.is_relative_to(parent):
        raise ValueError("use one new campaign assessment/analysis attempt")
    output.mkdir(parents=True, exist_ok=False)
    began, cpu = time.perf_counter(), time.process_time()
    receipt = {"schema": "car_round11_learning_readout_timing_v1", "status": "failed", "test_locked": True}
    try:
        result = build(campaign, args.assessment, args.tasks, historical_only=args.historical_only,
                       extension_authorization=args.extension_authorization)
        atomic_json(output / "readout.json", result)
        receipt.update(status="completed", readout=ref(output / "readout.json"),
                       interpretation="CPU-only cached evidence; no model inference or ongoing-run monitoring.")
        print(output / "readout.json", flush=True)
    except BaseException as exc:
        receipt.update(error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        receipt.update(wall_seconds=time.perf_counter() - began, cpu_seconds=time.process_time() - cpu)
        atomic_json(output / "analysis_timing.json", receipt)


if __name__ == "__main__":
    main()
