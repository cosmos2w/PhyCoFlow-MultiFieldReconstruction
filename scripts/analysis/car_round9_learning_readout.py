#!/usr/bin/env python3
"""Summarize matched Round 9 cached assessments without inference or TEST."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

import numpy as np
import yaml

from scripts.analysis.car_round8_cached_summary import checked_ref, paired_interval, ref
from scripts.analysis.car_round8_learning_summary import check_common, component_arrays, detail_comparison, family_arrays
from scripts.posttraining.assess_car_round8 import context

REPLICATES = 2000
BOOTSTRAP_SEED = 6042026
TERMS = ("attraction", "separation", "fair_score")
RISK_KEYS = ("member_mse", "ensemble_mean_mse", "signed_mean_risk", "unbiased_member_variance")


def load(path):
    return json.loads(Path(path).read_text())


def jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def load_endpoint(path):
    """Load either a newly scored endpoint or an unchanged historical control."""
    path = Path(path).resolve(strict=True)
    wrapper = load(path)
    if wrapper.get("schema") == "car_round9_reused_control_assessment_v1":
        result_path = checked_ref(wrapper["historical_assessment"])
    elif wrapper.get("schema") in {"car_round9_validation_assessment_v1", "car_round10_validation_assessment_v1"}:
        result_path = checked_ref(wrapper["assessment"])
    else:
        raise ValueError("completed scored or reused-control receipt required")
    if (wrapper.get("status") != "completed" or wrapper.get("split") != "validation"
            or wrapper.get("members") != 4 or wrapper.get("test_locked") is not True):
        raise ValueError("completed VALIDATION100/J4 endpoint required")
    result = load(result_path)
    plan_path = checked_ref(result["plan"])
    plan, spec, panel, source = context(plan_path.parent)
    ids = panel["sample_ids"]
    generation = load(checked_ref(result["generation"]))
    if (len(ids) != 100 or len(set(ids)) != 100 or wrapper.get("sample_ids") != ids
            or result.get("sample_ids") != ids or result.get("members") != 4
            or wrapper.get("epoch") != plan["epoch"] or generation.get("status") != "completed"):
        raise ValueError("endpoint, panel or epoch identity differs")
    assessment = load(checked_ref(result["assessment"]))
    member = load(checked_ref(result["member_mse_summary"]))
    scale = load(checked_ref(result["scale_summary"]))
    position = load(checked_ref(result["position_readout"]))
    relation = load(checked_ref(result["relation_context"]))
    decomposition = load(checked_ref(member["inputs"]["decomposition"]))
    if (assessment.get("status") != "completed" or assessment.get("sample_ids") != ids
            or assessment.get("members") != 4 or decomposition.get("sample_ids") != ids
            or position.get("sample_ids") != ids or relation.get("sample_ids") != ids):
        raise ValueError("field, coherence, position or decomposition panel differs")
    banks = {}
    for support in ("native", "selected"):
        bank_path = checked_ref(generation["banks"][support])
        bank = load(bank_path)
        if (assessment["child_" + support] != generation["banks"][support]
                or bank.get("sample_ids") != ids or bank.get("members") != 4
                or bank.get("checkpoint_sha256") != plan["checkpoint"]["sha256"]):
            raise ValueError("endpoint bank or checkpoint identity differs")
        banks[support] = {"path": bank_path, "receipt": bank, "ref": generation["banks"][support]}
    training = load(checked_ref(plan.get("round10_training_result", plan.get("round9_training_result", plan["training_result"]))))
    source_path = checked_ref(assessment["source_native"])
    endpoint = {"arm": wrapper["arm"], "epoch": wrapper["epoch"], "wrapper": ref(path), "result": result,
        "plan": plan, "spec": spec, "panel": panel, "assessment": assessment, "member": member,
        "scale": scale, "position": position, "relation": relation, "decomposition": decomposition,
        "banks": banks, "source_bank": {"path": source_path, "receipt": source}, "training": training}
    if not training.get("run_dir"):
        raise ValueError("training receipt must identify its retained complete histories")
    return endpoint


def _risk_arrays(endpoint, side):
    rows = endpoint["assessment"]["per_condition_fields"][side]
    arrays = {key: np.asarray([row[key] for row in rows], dtype=float) for key in RISK_KEYS}
    if any(value.shape != (100, len(endpoint["assessment"]["field_order"])) or not np.isfinite(value).all()
           for value in arrays.values()):
        raise ValueError("finite fieldwise J4 risk records are required")
    if (not np.allclose(arrays["member_mse"], arrays["ensemble_mean_mse"] + .75 * arrays["unbiased_member_variance"], rtol=2e-5, atol=1e-9)
            or not np.allclose(arrays["signed_mean_risk"], arrays["ensemble_mean_mse"] - .25 * arrays["unbiased_member_variance"], rtol=2e-5, atol=1e-9)):
        raise ValueError("finite-J member/mean/spread identities differ")
    return arrays


def _triplet_summary(source, child, indices):
    return {"source_mean": source.mean(0).tolist(), "candidate_mean": child.mean(0).tolist(),
            "candidate_minus_source": paired_interval(child - source, indices)}


def state_group_components(endpoint, indices):
    """Read saved weighted State subspaces; they are not additive total-State terms."""
    relation = endpoint["relation"]
    records = relation.get("records", [])
    weights = relation.get("state_group_weights")
    train_unit = relation.get("state_frozen_train_unit")
    metadata = {"definition": relation.get("definitions", {}).get("state_groups"),
                "frozen_group_weights": weights, "frozen_train_unit": train_unit,
                "units": "raw weighted root distances; no division by the frozen TRAIN unit",
                "nonadditive_to_total_state": True}
    arrays = {"SOURCE": {}, "candidate": {}}
    presence = ["state_groups" in row.get("models", {}).get(side, {})
                for row in records for side in arrays]
    if not presence or not any(presence):
        metadata.update(status="unavailable", reason="saved State-group companion is absent")
        return arrays, {}, metadata
    if not all(presence):
        raise ValueError("incomplete saved State-group companion")
    if not isinstance(train_unit, (int, float)) or not math.isfinite(train_unit) or train_unit <= 0:
        raise ValueError("invalid saved State TRAIN unit")
    if not isinstance(metadata["definition"], str) or not metadata["definition"]:
        raise ValueError("missing saved State-group definition")
    try:
        detail = detail_comparison({endpoint["arm"]: endpoint}, indices)["state_groups"]
    except KeyError as error:
        raise ValueError(f"incomplete saved State-group companion: {error}") from error
    for side in arrays:
        arrays[side] = {group: np.asarray([row["models"][side]["state_groups"][group]
                                          for row in records], dtype=float)
                        for group in ("marginal", "mixed")}
    metadata["status"] = "available"
    summaries = {group: {"source_mean": detail[group]["SOURCE_mean"],
                 "candidate_mean": detail[group][endpoint["arm"] + "_mean"],
                 "candidate_minus_source": detail[group][endpoint["arm"] + "_minus_SOURCE"]}
                 for group in ("marginal", "mixed")}
    return arrays, summaries, metadata


def endpoint_metrics(endpoint, indices):
    families, scale_weights = family_arrays(endpoint)
    components = component_arrays(endpoint)
    state_arrays, state_summaries, state_metadata = state_group_components(endpoint, indices)
    for side in ("SOURCE", "candidate"):
        components[side]["State groups"] = state_arrays[side]
    source, candidate = (_risk_arrays(endpoint, side) for side in ("SOURCE", "candidate"))
    metrics = {"field": endpoint["member"]["fields"], "families": {}, "components": {},
               "risk_decomposition": {}, "component_metadata": {"State groups": state_metadata,
               "Scale blocks": {"fixed_aggregation_factors": scale_weights,
                                "units": "saved raw normalized block A/R/S; factors apply only in the complete expanded Scale aggregate"}}}
    for name in families["SOURCE"]:
        metrics["families"][name] = _triplet_summary(families["SOURCE"][name], families["candidate"][name], indices)
    for group in ("Scale blocks", "PH Shape components"):
        metrics["components"][group] = {name: _triplet_summary(values, components["candidate"][group][name], indices)
                                        for name, values in components["SOURCE"][group].items()}
    for name, factor in scale_weights.items():
        metrics["components"]["Scale blocks"][name]["fixed_contribution_factor"] = factor
    metrics["components"]["State groups"] = state_summaries
    for kind in ("self", "mutual"):
        source_total = sum(components["SOURCE"]["PH Shape components"][f"{kind}.{category}"]
                           for category in ("finite", "essential"))
        child_total = sum(components["candidate"]["PH Shape components"][f"{kind}.{category}"]
                          for category in ("finite", "essential"))
        metrics["components"]["PH Shape components"][f"{kind}.total"] = _triplet_summary(source_total, child_total, indices)
    metrics["position_by_kind"] = {}
    for kind in ("self", "mutual"):
        source_position = np.asarray([row["models"]["SOURCE"][kind]["location_unit_matched_ARS"]
                                      for row in endpoint["position"]["records"]], dtype=float)
        child_position = np.asarray([row["models"]["candidate"][kind]["location_unit_matched_ARS"]
                                     for row in endpoint["position"]["records"]], dtype=float)
        metrics["position_by_kind"][kind] = _triplet_summary(source_position, child_position, indices)
    for name in RISK_KEYS:
        metrics["risk_decomposition"][name] = _triplet_summary(source[name], candidate[name], indices)
    metrics["relation_context"] = {"field_pair_indices": endpoint["relation"]["field_pair_indices"],
        "definitions": endpoint["relation"]["definitions"], "scale": endpoint["relation"]["summary"]["scale"]}
    return metrics, families, components, source, candidate


def _trailing(values, window=50):
    out = []
    for index in range(len(values)):
        part = [float(value) for value in values[max(0, index-window+1):index+1] if value is not None]
        out.append(sum(part) / len(part) if part else None)
    return out


def training_history(endpoint):
    """Reconstruct epoch-mean field risk from the full signed-action journal."""
    run = Path(endpoint["training"]["run_dir"]).resolve(strict=True)
    config = yaml.safe_load((run / "resolved_config.yaml").read_text())
    fields = config["dataset"]["field_names"]
    steps = config["optimization"]["multitask"]["external_policy"]["lagrangian"]["epoch_calibrated_pi"]["steps_per_epoch"]
    max_age = endpoint["epoch"]
    history_path, pi_path = run / "logs/history.jsonl", run / "logs/epoch_calibrated_pi_updates.jsonl"
    history = [row for row in jsonl(history_path) if row["epoch"] <= max_age]
    actions = [row for row in jsonl(pi_path) if row["step"] <= max_age * steps]
    if ([int(row["epoch"]) for row in history] != list(range(1, max_age + 1))
            or [row["step"] for row in actions] != list(range(1, max_age * steps + 1))
            or any(row.get("epoch_complete") is not True for row in history)):
        raise ValueError("complete action and epoch histories are required through the endpoint")
    reference = np.asarray([history[0]["field_reference_risk"][name] for name in fields])
    bound = np.asarray([history[0]["field_upper_bound"][name] for name in fields])
    floor = config["optimization"]["multitask"]["fidelity_budget"].get("denominator_floor", 1e-8)
    floors = np.full(len(fields), floor, dtype=float) if isinstance(floor, (int, float)) else np.asarray(floor, dtype=float)
    denominator = np.maximum(reference, floors)
    if len(floors) != len(fields) or (reference <= 0).any():
        raise ValueError("positive ordered SOURCE risks and denominator floors required")
    component_path = run / "logs/score_components.jsonl"
    component_def_path = run / "logs/score_component_recording_definitions.json"
    component_by_epoch = {}
    if component_path.exists():
        definition = load(component_def_path)
        component_rows = [row for row in jsonl(component_path) if row["step"] <= max_age * steps]
        start = definition["start_step"]
        if [row["step"] for row in component_rows] != list(range(start + 1, max_age * steps + 1)):
            raise ValueError("component action history is incomplete through the endpoint")
        names = definition["accumulation_order"]
        for epoch_number in range(start // steps + 1, max_age + 1):
            selected = [row for row in component_rows if (row["step"] - 1) // steps + 1 == epoch_number]
            if len(selected) == steps:
                component_by_epoch[epoch_number] = {name: float(np.mean([row["values"][name] for row in selected]))
                                                    for name in names}
    epochs = []
    for index, row in enumerate(history):
        actions_epoch = actions[index*steps:(index+1)*steps]
        final = np.asarray([[item["field_violation"][name] for name in fields] for item in actions_epoch], float)
        control = np.asarray([[item.get("field_control_violation", item["field_violation"])[name] for name in fields]
                              for item in actions_epoch], float)
        risk = final * denominator + bound
        multipliers = np.asarray([item["multipliers_after"] for item in actions_epoch], float)
        filter_state = np.asarray([item["z_after"] for item in actions_epoch], float)
        scalar = {key: float(value) for key, value in row.items() if isinstance(value, (int, float))
                  and not isinstance(value, bool) and math.isfinite(value)
                  and (key in {"optimizer_lr", "coherence_loss", "gradient_clip_coefficient",
                               "coherence_direction_norm", "constraint_gradient_norm", "update_seconds", "data_wait_seconds"}
                       or key.startswith("coherence_family/") or key.startswith("coherence_component/"))}
        epochs.append({"epoch": int(row["epoch"]), "online_member_mse": risk.mean(0).tolist(),
            "online_source_ratio": (risk / reference).mean(0).tolist(),
            "final_violation": final.mean(0).tolist(), "control_violation": control.mean(0).tolist(),
            "multipliers": multipliers.mean(0).tolist(), "filter_state": filter_state.mean(0).tolist(),
            "filter_kind": actions_epoch[-1].get("filter_kind", "normalized_final_violation"), "scalars": scalar,
            "sampled_components": component_by_epoch.get(index + 1)})
    timing_path = run / "logs/epoch_timing.jsonl"
    timings = [row for row in jsonl(timing_path) if row.get("epoch", 0) <= max_age and row.get("complete_epoch_duration")]
    coupling_path = run / "metrics/training_coupling.jsonl"
    coupling = [row for row in jsonl(coupling_path) if row["step"] <= max_age * steps]
    if [row["step"] for row in coupling] != list(range(1, max_age * steps + 1)):
        raise ValueError("accepted condition-visit records must cover the endpoint")
    visits = sum(len(row["sample_ids"]) for row in coupling if row.get("accepted"))
    complete_times = [float(row["wall_seconds"]) for row in timings]
    if any(not math.isfinite(value) or value <= 0 for value in complete_times):
        raise ValueError("invalid complete-epoch timing")
    smoothed = {key: np.asarray([_trailing([epoch[key][i] for epoch in epochs])
                                 for i in range(len(fields))]).T.tolist()
                for key in ("online_source_ratio", "final_violation", "control_violation", "multipliers")}
    scalar_names = sorted({key for epoch in epochs for key in epoch["scalars"]})
    smoothed["scalars"] = {name: _trailing([epoch["scalars"].get(name) for epoch in epochs]) for name in scalar_names}
    component_names = sorted({key for epoch in epochs for key in (epoch["sampled_components"] or {})})
    smoothed["sampled_components"] = {name: _trailing([(epoch["sampled_components"] or {}).get(name)
                                                       for epoch in epochs]) for name in component_names}
    # A missing historical prefix stays missing; trailing values are never
    # backfilled from later component observations.
    completion = run
    while completion != completion.parent and not (completion / "operations/completions").is_dir():
        completion = completion.parent
    token = endpoint["training"].get("lease_token")
    lease_path = completion / "operations/completions" / f"{token}.json" if token else None
    lease = load(lease_path) if lease_path and lease_path.is_file() else None
    return {"run": str(run), "fields": fields, "reference_member_mse": reference.tolist(),
        "steps_per_epoch": steps, "raw_epochs": epochs, "trailing_50_epochs": smoothed,
        "history": ref(history_path), "pi_journal": ref(pi_path), "coupling": ref(coupling_path),
        "recording_definitions": ref(run / "logs/recording_definitions.json"),
        "component_journal": ref(component_path) if component_path.exists() else None,
        "component_recording_definitions": ref(component_def_path) if component_path.exists() else None,
        "objective_condition_visits": visits, "dataset_pass_equivalents": visits / 8000,
        "complete_epoch_wall_seconds": sum(complete_times), "timed_complete_epochs": len(complete_times),
        "complete_epoch_times": [{"epoch": row["epoch"], "wall_seconds": row["wall_seconds"],
                                  "train_seconds": row.get("train_seconds"),
                                  "callback_and_reporting_seconds": row.get("callback_and_reporting_seconds")}
                                 for row in timings],
        "latest_lease_device": lease.get("device") if lease else None,
        "latest_lease": ref(lease_path) if lease else None,
        "timing_scope": "Measured complete-epoch wall times include data wait; device and lease occupation are separate.",
        "semantics": "Field values are epoch means reconstructed from every PI action; nested saved epoch maps retain only the last action."}


def _contrast(left, right, indices):
    lf, lc, ls, lchild = left["arrays"]
    rf, rc, rs, rchild = right["arrays"]
    if not np.allclose(ls["member_mse"], rs["member_mse"], rtol=1e-10, atol=1e-12):
        raise ValueError("matched SOURCE field values differ")
    source = ls["member_mse"]
    diff = lchild["member_mse"] - rchild["member_mse"]
    ratios = np.concatenate([diff[chunk].mean(axis=1) / source[chunk].mean(axis=1)
                             for chunk in np.array_split(indices, 32) if len(chunk)])
    family = {key: paired_interval(lf["candidate"][key] - rf["candidate"][key], indices)
              for key in lf["candidate"]}
    components = {group: {key: paired_interval(value - rc["candidate"][group][key], indices)
                          for key, value in lc["candidate"][group].items()}
                  for group in ("Scale blocks", "PH Shape components")}
    components["State groups"] = {}
    unavailable = {}
    left_relation, right_relation = left["endpoint"]["relation"], right["endpoint"]["relation"]
    if lc["candidate"]["State groups"] and rc["candidate"]["State groups"]:
        if (left_relation["definitions"]["state_groups"] != right_relation["definitions"]["state_groups"]
                or left_relation["state_frozen_train_unit"] != right_relation["state_frozen_train_unit"]):
            raise ValueError("matched State-group definition or TRAIN unit differs")
        left_endpoint, right_endpoint = left["endpoint"], right["endpoint"]
        detail = detail_comparison({right_endpoint["arm"]: right_endpoint,
                                    left_endpoint["arm"]: left_endpoint}, indices)["state_groups"]
        components["State groups"] = {group: detail[group]["paired_contrast"] for group in ("marginal", "mixed")}
    else:
        unavailable = {group: "saved State-group companion absent at one or both endpoints"
                       for group in ("marginal", "mixed")}
    return {"field_member_mse_difference": paired_interval(diff, indices),
        "field_difference_over_source": {"mean": (diff.mean(0) / source.mean(0)).tolist(),
                                         "interval_95": np.quantile(ratios, [.025, .975], axis=0).tolist()},
        "families": family, "components": components, "state_group_contrast_unavailable": unavailable}


def probe_summary(items, fields, histories=None):
    """Use existing fixed TRAIN64 receipts; never generate new predictions."""
    by_arm, sample_risks, common, common_source = defaultdict(list), {}, None, None
    for arm, path in items:
        data = load(path)
        binding = data.get("binding", {})
        if (data.get("schema") != "car_round9_train64_field_probe_v1" or data.get("status") != "completed"
                or data.get("test_locked") is not True or data.get("members") != 2
                or len(binding.get("sample_ids", [])) != 64 or binding.get("field_order") != fields
                or "comparison" not in data or not isinstance(data.get("reporting_epoch"), int)):
            raise ValueError("completed same-law TRAIN64/J2 child probe required")
        if histories is not None and (arm not in histories or data.get("config_sha256")
                != ref(Path(histories[arm]["run"]) / "resolved_config.yaml")["sha256"]):
            raise ValueError("TRAIN64 probe does not use the assessed arm's saved configuration")
        if common is None:
            common = binding
        elif binding != common:
            raise ValueError("TRAIN64 probe conditions, observations, members or SOURCE differ")
        ratio = np.asarray(data["comparison"]["child_over_source"], dtype=float)
        if ratio.shape != (len(fields),) or not np.isfinite(ratio).all():
            raise ValueError("invalid TRAIN64 field risk ratio")
        decomposition = {}
        condition_risks = {}
        for side in ("SOURCE", "child"):
            entries = data[side]
            member, mean, variance = (np.asarray(entries[key], dtype=float) for key in (
                "member_mse_model_units", "mean_output_mse_model_units", "unbiased_member_variance_model_units"))
            if (any(value.shape != (64, len(fields)) or not np.isfinite(value).all() for value in (member, mean, variance))
                    or not np.allclose(member, mean + .5 * variance, rtol=2e-5, atol=1e-8)):
                raise ValueError("TRAIN64 finite-J member/mean/spread identity differs")
            decomposition[side] = {"member_mse": member.mean(0).tolist(), "mean_output_mse": mean.mean(0).tolist(),
                                   "unbiased_member_variance": variance.mean(0).tolist()}
            condition_risks[side] = member
        if common_source is None:
            common_source = condition_risks["SOURCE"]
        elif not np.allclose(condition_risks["SOURCE"], common_source, rtol=1e-10, atol=1e-12):
            raise ValueError("TRAIN64 per-condition SOURCE risks differ")
        if not np.allclose(ratio, np.asarray(decomposition["child"]["member_mse"]) /
                           np.asarray(decomposition["SOURCE"]["member_mse"]), rtol=1e-10, atol=1e-12):
            raise ValueError("TRAIN64 ratio differs from pooled member risks")
        by_arm[arm].append({"epoch": data["reporting_epoch"], "ratio": ratio.tolist(),
                            "checkpoint_sha256": data["checkpoint_sha256"], "risk_decomposition": decomposition,
                            "receipt": ref(path)})
        key = (arm, data["reporting_epoch"])
        if key in sample_risks or data["reporting_epoch"] <= 0:
            raise ValueError("duplicate or invalid TRAIN64 probe age")
        sample_risks[key] = condition_risks["child"]
    result = {}
    for arm, points in by_arm.items():
        points.sort(key=lambda value: value["epoch"])
        if len({value["epoch"] for value in points}) != len(points):
            raise ValueError("duplicate TRAIN64 probe age")
        x = np.asarray([0] + [item["epoch"] for item in points], dtype=float)
        ratios = np.asarray([[1.0] * len(fields)] + [item["ratio"] for item in points])
        integrate = getattr(np, "trapezoid", np.trapz)
        result[arm] = {"points": points, "peak_ratio": ratios.max(0).tolist(),
            "peak_scope": "Maximum at this arm's observed fixed-panel ages only, including SOURCE at age zero."}
    comparisons = []
    indices = np.random.default_rng(BOOTSTRAP_SEED).integers(0, 64, size=(REPLICATES, 64))
    for shape in ("BaseShape", "SpatialShape"):
        for seed in ("", "SecondSeed_"):
            left, right = f"{seed}ProgressiveBudget_{shape}", f"{seed}StaticBudget_{shape}"
            if left not in by_arm or right not in by_arm:
                continue
            common_ages = sorted({0} | ({p["epoch"] for p in by_arm[left] if p["epoch"] <= 100}
                                       & {p["epoch"] for p in by_arm[right] if p["epoch"] <= 100}))
            if len(common_ages) < 2:
                continue
            def areas(arm, subset=None):
                source = common_source if subset is None else common_source[subset]
                denominator = source.mean(axis=-2)
                ratios = [np.ones_like(denominator)]
                for age in common_ages[1:]:
                    child = sample_risks[(arm, age)]
                    ratios.append((child if subset is None else child[subset]).mean(axis=-2) / denominator)
                values = np.asarray(ratios)
                return {"positive_drift": integrate(np.maximum(values - 1.0, 0), common_ages, axis=0),
                        "final_budget_violation": integrate(np.maximum(values - 1.1, 0), common_ages, axis=0)}
            left_area, right_area = areas(left), areas(right)
            left_boot, right_boot = areas(left, indices), areas(right, indices)
            comparisons.append({"left": left, "right": right, "common_ages": common_ages,
                "areas": {kind: {"left": left_area[kind].tolist(), "right": right_area[kind].tolist(),
                    "left_minus_right": (left_area[kind] - right_area[kind]).tolist(),
                    "paired_interval_95": np.quantile(left_boot[kind] - right_boot[kind], [.025, .975], axis=0).tolist()}
                    for kind in left_area},
                "scope": "Trapezoids use only common observed ages through 100; missing intermediate ages are not inferred. This coarse fixed-panel comparison does not establish transient peaks."})
    return {"binding": common, "arms": result, "common_age_comparisons": comparisons}


def online_early_area(histories):
    """Summarize changing-draw action-journal evidence separately from TRAIN64."""
    result = {}
    integrate = getattr(np, "trapezoid", np.trapz)
    for arm, history in histories.items():
        rows = [row for row in history["raw_epochs"] if row["epoch"] <= 100]
        if len(rows) < 2:
            continue
        ages = [row["epoch"] for row in rows]
        ratios = np.asarray([row["online_source_ratio"] for row in rows])
        result[arm] = {"epochs": [ages[0], ages[-1]],
            "positive_drift_auc": integrate(np.maximum(ratios - 1, 0), ages, axis=0).tolist(),
            "final_budget_violation_auc": integrate(np.maximum(ratios - 1.1, 0), ages, axis=0).tolist(),
            "scope": "Changing sampled online batches, epoch-mean action risks, trapezoids between recorded epochs; not a fixed or paired panel."}
    return result


def _ledger_cost(rows):
    charged = lower = upper = exact = 0.0
    bounded = []
    for row in rows:
        value = row.get("seconds")
        lo = row.get("cost_lower_bound_seconds", value)
        hi = row.get("cost_upper_bound_seconds", value)
        if (any(not isinstance(item, (int, float)) or not math.isfinite(item) for item in (value, lo, hi))
                or not 0 <= lo <= value <= hi):
            raise ValueError("invalid closed GPU lease charge or bounds")
        charged += value
        lower += lo
        upper += hi
        if lo == hi:
            exact += value
        else:
            bounded.append({"label": row.get("label"), "status": row.get("status"), "charged_seconds": value,
                            "lower_bound_seconds": lo, "upper_bound_seconds": hi,
                            "cost_basis": row.get("cost_basis")})
    return {"charged": charged, "lower": lower, "upper": upper, "measured_exact": exact, "bounded": bounded}


def cost_summary(campaign, receipts=(), task_receipts=()):
    path = Path(campaign).resolve(strict=True) / "operations/gpu_ledger.json"
    if not path.exists():
        return {"status": "unavailable", "reason": "Round 9 GPU ledger missing"}
    ledger = load(path)
    closed = ledger.get("closed", [])
    current = _ledger_cost(closed)
    by_phase = {str(phase): sum(row["seconds"] for row in closed if row.get("phase") == phase)
                for phase in sorted({row.get("phase") for row in closed}, key=str)}
    cpu_results = [load(path) for path in (*receipts, *task_receipts)]
    new_cpu = [item for item in cpu_results if item.get("schema") in {
        "car_round9_validation_assessment_v1", "car_round9_validation_tasks_v1"}]
    cpu_known = [item for item in new_cpu if isinstance(item.get("cpu_seconds"), (int, float))
                 and math.isfinite(item["cpu_seconds"]) and item["cpu_seconds"] >= 0]
    historical, previous, previous_ref = {}, None, None
    matrix_path = Path(campaign).resolve(strict=True) / "configs/run_matrix.json"
    if matrix_path.is_file():
        matrix = load(matrix_path)
        prior = Path(campaign).resolve(strict=True)
        prior = prior.parent.parent / "round_8" if prior.parent.name == "_payloads" else prior.parent / "round_8"
        prior_ledger_path = prior / "operations/gpu_ledger.json"
        if prior_ledger_path.is_file():
            prior_ledger = load(prior_ledger_path)
            previous = _ledger_cost(prior_ledger.get("closed", []))
            previous_ref = ref(prior_ledger_path)
            for arm in ("StaticBudget_BaseShape", "StaticBudget_SpatialShape"):
                historical[arm] = None
                declaration = matrix.get("arms", {}).get(arm, {})
                if declaration.get("parent_result"):
                    parent = load(checked_ref(declaration["parent_result"]))
                    matches = [row for row in prior_ledger.get("closed", []) if row.get("token") == parent.get("lease_token")]
                    historical[arm] = matches[0].get("seconds") if len(matches) == 1 else None
    missing_costs = (len(cpu_known) != len(new_cpu) or previous is None or len(historical) != 2
                     or any(item.get("cpu_inside_gpu_lease") is None for item in cpu_known)
                     or any(value is None for value in historical.values()))
    status = ("active_cost_not_final" if ledger.get("active") else "costs_incomplete" if missing_costs
              else "bounded_cost" if current["bounded"] or previous["bounded"] else "complete")
    return {"status": status,
        "gpu_occupied_seconds_closed": current["lower"] if current["lower"] == current["upper"] else None,
        "gpu_charged_seconds_closed": current["charged"], "gpu_measured_exact_seconds_closed": current["measured_exact"],
        "gpu_occupation_lower_bound_seconds_closed": current["lower"],
        "gpu_occupation_upper_bound_seconds_closed": current["upper"],
        "gpu_bounded_leases": current["bounded"], "gpu_charged_seconds_by_phase": by_phase,
        "failed_job_charged_seconds": sum(row["seconds"] for row in closed if row.get("status") == "failed"),
        "active_leases": len(ledger.get("active", {})), "ledger": ref(path),
        "historical_control_prefix_gpu_seconds": historical,
        "historical_round8_gpu_seconds_closed": previous["lower"] if previous and previous["lower"] == previous["upper"] else None,
        "historical_round8_gpu_charged_seconds_closed": previous["charged"] if previous else None,
        "historical_round8_ledger": previous_ref,
        "round8_and_round9_gpu_seconds_closed": previous["lower"] + current["lower"] if previous and previous["lower"] + current["lower"] == previous["upper"] + current["upper"] else None,
        "round8_and_round9_gpu_charged_seconds_closed": previous["charged"] + current["charged"] if previous else None,
        "round8_and_round9_gpu_occupation_lower_bound_seconds_closed": previous["lower"] + current["lower"] if previous else None,
        "round8_and_round9_gpu_occupation_upper_bound_seconds_closed": previous["upper"] + current["upper"] if previous else None,
        "cpu_scoring_seconds_known": sum(item["cpu_seconds"] for item in cpu_known),
        "cpu_scoring_receipts_known": len(cpu_known), "cpu_scoring_receipts_total": len(new_cpu),
        "cpu_attribution_unknown_count": sum(item.get("cpu_inside_gpu_lease") is None for item in cpu_known),
        "cpu_work_inside_gpu_lease_seconds": sum(item["cpu_seconds"] for item in cpu_known if item.get("cpu_inside_gpu_lease")),
        "scope": "Charges and bounded GPU occupation are distinct; a reconciled launcher closure is not a scientific failure. Round 8 total includes its control prefixes; do not add them again. Enclosed CPU wall is already within GPU occupation. Historical CPU work and unknown CPU receipts are not included."}


def engineering_summary(receipts):
    """Retain explicit qualification status and the measured prior executor benchmark."""
    qualifications = []
    for path in receipts:
        data = load(path)
        qualifications.append({"receipt": ref(path), "schema": data.get("schema"), "status": data.get("status"),
            "qualified": data.get("qualified"), "saved_config_reloaded": data.get("saved_config_reloaded"),
            "component_recording": data.get("component_recording"),
            "observational_noninterference": data.get("observational_noninterference")})
    benchmark_path = ROOT / "cases/turbulent_combustion/runs/coherence_adaptive_repair/round_8/assessment/Executor_Retention_Matched_J2_B64_v2/summary.json"
    benchmark = None
    if benchmark_path.is_file():
        data = load(benchmark_path)
        if data.get("schema") != "car_round8_executor_retention_readout_v1" or data.get("status") != "completed":
            raise ValueError("invalid retained Round 8 executor benchmark")
        benchmark = {"receipt": ref(benchmark_path), "means": data["means"], "scope": data["scope"],
                     "device": data["inputs"]["lease"]["device"]}
    return {"qualifications": qualifications, "round8_executor_benchmark": benchmark}


def trajectory_inputs(paths, campaign):
    """Collect only hash-bound completed stages from saved trajectory receipts."""
    root = (Path(campaign).resolve(strict=True) / "operations/trajectories").resolve()
    selected = {}
    for path in paths:
        path = Path(path).resolve(strict=True)
        if not path.is_relative_to(root):
            raise ValueError("trajectory receipt must belong to this campaign")
        trajectory = load(path)
        if (trajectory.get("schema") != "car_round9_trajectory_v2"
                or trajectory.get("status") not in {"completed", "failed_or_paused"}
                or trajectory.get("test_locked") is not True or not trajectory.get("arm")):
            raise ValueError("a stopped Round 9 trajectory receipt is required")
        arm = trajectory["arm"]
        for age_text, milestone in trajectory.get("milestones", {}).items():
            age = int(age_text)
            for kind in ("assessment", "probe", "tasks"):
                item = milestone.get(kind)
                if not item:
                    continue
                key = (arm, age, kind)
                if key in selected and selected[key] != item:
                    raise ValueError("trajectory receipts disagree about a completed milestone")
                target = checked_ref(item)
                payload = load(target)
                if (payload.get("epoch" if kind != "probe" else "reporting_epoch") != age
                        or kind != "probe" and payload.get("arm") != arm):
                    raise ValueError("trajectory milestone has a different arm or age")
                selected[key] = item
    assessments, probes, tasks = [], [], []
    for (arm, _, kind), item in sorted(selected.items()):
        path = checked_ref(item)
        if kind == "assessment":
            assessments.append(path)
        elif kind == "probe":
            probes.append((arm, path))
        else:
            tasks.append(path)
    return assessments, probes, tasks


def quality_benchmarks(endpoints, histories, decision_path, scheduled_ages):
    """Describe observed point benchmarks and measured complete-epoch lower bounds."""
    decision_path = Path(decision_path)
    if not decision_path.is_file():
        return {"status": "unavailable", "reason": "preregistered startup decision is unavailable"}
    decision = load(decision_path)
    definition = decision.get("time_to_quality_benchmarks", {})
    if (decision.get("schema") != "car_round9_startup_decision_v1" or decision.get("test_locked") is not True
            or decision.get("final_relative_allowance") != 0.1
            or definition.get("morphology") != "all five point member ratios<=1.10, PH fair improves>=5%, directPH nonworsening"
            or definition.get("broader_SSS") != "morphology benchmark plus nonworsening State and complete expanded Scale fair scores; position reported separately"):
        raise ValueError("startup decision differs from the implemented quality benchmarks")
    scheduled = sorted(set(scheduled_ages))
    if not scheduled or any(type(age) is not int or age <= 0 for age in scheduled):
        raise ValueError("positive scheduled assessment ages required")
    by_arm = defaultdict(list)
    for endpoint in endpoints:
        metrics = endpoint["metrics"]
        ratios = [float(field["member_ratio"]) for field in metrics["field"]]
        families = metrics["families"]
        ph_source, ph_child = (families["PH Shape"][side] for side in ("source_mean", "candidate_mean"))
        state_source, state_child = (families["State"][side] for side in ("source_mean", "candidate_mean"))
        scale_source, scale_child = (families["Complete expanded Scale"][side] for side in ("source_mean", "candidate_mean"))
        values = ratios + [ph_source[0], ph_source[2], ph_child[0], ph_child[2],
                           state_source[2], state_child[2], scale_source[2], scale_child[2]]
        if (len(ratios) != 5 or any(not math.isfinite(float(value)) for value in values)
                or endpoint["epoch"] not in scheduled):
            raise ValueError("five finite field ratios and scheduled finite A/R/S values required")
        fidelity = all(value <= 1.1 for value in ratios)
        direct_ph = ph_child[0] <= ph_source[0]
        fair_ph = ph_child[2] <= .95 * ph_source[2] if ph_source[2] > 0 else None
        state = state_child[2] <= state_source[2]
        scale = scale_child[2] <= scale_source[2]
        def conjunction(flags):
            return False if False in flags else None if None in flags else True
        morphology = conjunction([fidelity, direct_ph, fair_ph])
        broader = conjunction([morphology, state, scale])
        by_arm[endpoint["arm"]].append({"epoch": endpoint["epoch"], "morphology": morphology,
            "broader_SSS": broader, "criteria": {"all_five_field_ratios_at_most_1_10": fidelity,
            "ph_fair_improvement_at_least_5_percent": fair_ph, "direct_ph_nonworsening": direct_ph,
            "state_fair_nonworsening": state, "complete_scale_fair_nonworsening": scale}})
    results = {}
    for arm, observations in sorted(by_arm.items()):
        observations.sort(key=lambda item: item["epoch"])
        ages = [item["epoch"] for item in observations]
        if len(set(ages)) != len(ages) or arm not in histories:
            raise ValueError("one endpoint per arm and age and its training history are required")
        missing = [age for age in scheduled if age <= ages[-1] and age not in ages]
        benchmarks = {}
        for name in ("morphology", "broader_SSS"):
            qualifying = [item["epoch"] for item in observations if item[name] is True]
            first = qualifying[0] if qualifying else None
            later = [item for item in observations if first is not None and item["epoch"] > first]
            if not later:
                persists = None
            elif any(item[name] is False for item in later):
                persists = False
            elif any(item[name] is None for item in later):
                persists = None
            else:
                persists = True
            unavailable = not qualifying and any(item[name] is None for item in observations)
            observation_age = first if first is not None else ages[-1]
            times = [float(row["wall_seconds"]) for row in histories[arm]["complete_epoch_times"]
                     if row["epoch"] <= observation_age]
            if any(not math.isfinite(value) or value <= 0 for value in times):
                raise ValueError("invalid saved complete-epoch timing")
            benchmarks[name] = {"qualifying_observed_ages": qualifying, "first_observed_age": first,
                "right_censored_at_age": ages[-1] if first is None and not unavailable else None,
                "status": "observed" if first is not None else "indeterminate" if unavailable else "right_censored",
                "later_observed_ages": [item["epoch"] for item in later],
                "persists_at_all_later_observed_ages": persists,
                "time_observation_age": observation_age,
                "measured_training_seconds_lower_bound": sum(times) if times else None,
                "timed_complete_epochs": len(times)}
        results[arm] = {"observed_ages": ages, "unobserved_scheduled_ages": missing,
                        "observations": observations, "benchmarks": benchmarks}
    return {"status": "completed", "startup_decision": ref(decision_path), "definitions": definition,
        "scheduled_ages": scheduled, "arms": results,
        "scope": "Observed point rules on reused development VALIDATION; gaps are unobserved. Complete-epoch wall seconds are only a lower bound, excluding diagnosis, evaluation and unknown historical work. Not a population noninferiority claim."}


def attributable_quality_costs(quality, endpoints, trajectory_paths, campaign):
    """Bound recorded GPU occupation through the exact saved assessment stage."""
    if quality.get("status") != "completed":
        return
    unavailable = lambda reason: {"status": "unavailable", "reason": reason}
    endpoint_refs = {(row["arm"], row["epoch"]): row["receipt"] for row in endpoints}
    for item in quality["arms"].values():
        for benchmark in item["benchmarks"].values():
            benchmark["attributable_gpu_occupation"] = unavailable("stopped trajectory evidence not supplied")
    if not trajectory_paths:
        return
    try:
        campaign = Path(campaign).resolve(strict=True)
        ledger = load(campaign / "operations/gpu_ledger.json")
        closed = ledger["closed"]
        learning = [row for row in closed if row.get("phase") == "learning"]
        if not learning or any(not isinstance(row.get("start_unix"), (int, float))
                               or not math.isfinite(row["start_unix"]) for row in learning):
            raise ValueError("first closed learning lease is unavailable")
        first_learning = min(row["start_unix"] for row in learning)
        nonlearning = [row for row in closed if row.get("phase") != "learning"]
        if any(not isinstance(row.get("end_unix"), (int, float)) or not math.isfinite(row["end_unix"])
               for row in nonlearning):
            raise ValueError("non-learning lease completion time is unavailable")
        shared = _ledger_cost([row for row in nonlearning if row["end_unix"] <= first_learning])
        ledger_by_token = defaultdict(list)
        for row in closed:
            ledger_by_token[row.get("token")].append(row)
        matrix = load(campaign / "configs/run_matrix.json")
    except (AttributeError, KeyError, ValueError, TypeError, OSError, IndexError) as error:
        for item in quality["arms"].values():
            for benchmark in item["benchmarks"].values():
                benchmark["attributable_gpu_occupation"] = unavailable(str(error))
        return

    root = (campaign / "operations/trajectories").resolve()
    for arm, item in quality["arms"].items():
        try:
            candidates = []
            for raw_path in trajectory_paths:
                path = Path(raw_path).resolve(strict=True)
                if path.is_relative_to(root / arm):
                    candidates.append(path)
            if not candidates:
                raise ValueError("stopped trajectory evidence not supplied for arm")
            chains = []
            for path in candidates:
                chain, seen = [], set()
                while path is not None:
                    if path in seen or not path.is_relative_to(root / arm):
                        raise ValueError("invalid previous-trajectory chain")
                    seen.add(path)
                    attempt = load(path)
                    if (attempt.get("schema") != "car_round9_trajectory_v2" or attempt.get("arm") != arm
                            or attempt.get("status") not in {"completed", "failed_or_paused"}
                            or attempt.get("test_locked") is not True):
                        raise ValueError("trajectory attempt is not stopped and arm-bound")
                    chain.append((path, attempt))
                    previous = attempt.get("previous_trajectory")
                    path = checked_ref(previous) if previous else None
                chains.append(list(reversed(chain)))
            chain = max(chains, key=len)
            if any(path not in {entry[0] for entry in chain} for path in candidates):
                raise ValueError("supplied trajectory attempts do not share one immutable chain")
            token_stages = defaultdict(float)
            tokens = []
            for _, attempt in chain:
                token = attempt.get("lease_token")
                rows = ledger_by_token.get(token, [])
                if not token or len(rows) != 1 or rows[0].get("phase") != "learning":
                    raise ValueError("trajectory's closed learning lease is unavailable")
                tokens.append(token)
                for stage in attempt.get("stages", []):
                    seconds = stage.get("seconds")
                    if not isinstance(seconds, (int, float)) or not math.isfinite(seconds) or seconds < 0:
                        raise ValueError("trajectory stage duration is unavailable")
                    token_stages[token] += seconds
            # A reused token must remain contiguous; otherwise lease nesting and
            # the order of its unrecorded work cannot be established here.
            for token in set(tokens):
                positions = [index for index, value in enumerate(tokens) if value == token]
                if positions != list(range(positions[0], positions[-1] + 1)):
                    raise ValueError("noncontiguous shared lease ownership")
                for first, second in zip(positions, positions[1:]):
                    end = chain[first][1].get("end_unix")
                    start = chain[second][1].get("start_unix")
                    if (not isinstance(end, (int, float)) or not isinstance(start, (int, float))
                            or not math.isfinite(end) or not math.isfinite(start)):
                        raise ValueError("shared-lease attempt order is unavailable")
                    if end > start:
                        raise ValueError("shared-lease attempts overlap; stage wall cannot be added")
                row_cost = _ledger_cost(ledger_by_token[token])
                if token_stages[token] > row_cost["upper"]:
                    raise ValueError("recorded stages exceed the closed lease bound")
            historical = {"lower": 0., "upper": 0.}
            declaration = matrix.get("arms", {}).get(arm, {})
            if declaration.get("initial_age", 0) > 0:
                parent = load(checked_ref(declaration["parent_result"]))
                prior = campaign.parent.parent / "round_8" if campaign.parent.name == "_payloads" else campaign.parent / "round_8"
                prior_rows = load(prior / "operations/gpu_ledger.json")["closed"]
                prior_matches = [row for row in prior_rows if row.get("token") == parent.get("lease_token")]
                if len(prior_matches) != 1:
                    raise ValueError("historical control parent closed lease is unavailable")
                historical = _ledger_cost(prior_matches)
        except (AttributeError, KeyError, ValueError, TypeError, OSError, IndexError) as error:
            for benchmark in item["benchmarks"].values():
                benchmark["attributable_gpu_occupation"] = unavailable(str(error))
            continue

        for benchmark in item["benchmarks"].values():
            if benchmark["status"] == "indeterminate":
                benchmark["attributable_gpu_occupation"] = unavailable("quality observation is indeterminate")
                continue
            try:
                age = benchmark["time_observation_age"]
                expected = endpoint_refs[(arm, age)]
                milestone = chain[-1][1]["milestones"][str(age)]["assessment"]
                if milestone != expected:
                    raise ValueError("trajectory milestone differs from assessed endpoint")
                target = checked_ref(milestone)
                owner = None
                for attempt_index, (_, attempt) in enumerate(chain):
                    for stage_index, stage in enumerate(attempt.get("stages", [])):
                        command = stage.get("command", [])
                        if (stage.get("exit_code") != 0 or len(command) < 2
                                or Path(command[0]).name != "assess_car_round9.py"
                                or command[1] not in {"score", "reuse-control"} or "--attempt" not in command):
                            continue
                        option = command.index("--attempt")
                        if option + 1 >= len(command):
                            continue
                        filename = "round9_assessment.json" if command[1] == "score" else "reused_control.json"
                        if (Path(command[option + 1]) / filename).resolve() == target:
                            owner = (attempt_index, stage_index)
                            break
                    if owner is not None:
                        break
                if owner is None:
                    raise ValueError("successful assessment stage for milestone is unavailable")
                attempt_index, stage_index = owner
                owner_token = tokens[attempt_index]
                prior_tokens = set(tokens[:attempt_index]) - {owner_token}
                prior_cost = _ledger_cost([ledger_by_token[token][0] for token in prior_tokens])
                prefix = sum(stage["seconds"] for index, (_, attempt) in enumerate(chain[:attempt_index + 1])
                             if tokens[index] == owner_token
                             for stage in (attempt["stages"] if index < attempt_index else attempt["stages"][:stage_index + 1]))
                owner_cost = _ledger_cost(ledger_by_token[owner_token])
                slack = owner_cost["upper"] - token_stages[owner_token]
                benchmark["attributable_gpu_occupation"] = {"status": "bounded",
                    "lower_seconds": shared["lower"] + historical["lower"] + prior_cost["lower"] + prefix,
                    "upper_seconds": shared["upper"] + historical["upper"] + prior_cost["upper"] + prefix + slack,
                    "shared_preparation_lower_seconds": shared["lower"], "shared_preparation_upper_seconds": shared["upper"],
                    "historical_parent_lower_seconds": historical["lower"], "historical_parent_upper_seconds": historical["upper"],
                    "owner_lease_token": owner_token, "owner_stage_index": stage_index,
                    "unknown_costs": ["SOURCE pretraining", "older preparation", "older assessment"],
                    "scope": "Recorded attributable GPU occupation only; shared preparation is included for each arm and must not be summed across arms."}
            except (AttributeError, KeyError, ValueError, TypeError, OSError, IndexError) as error:
                benchmark["attributable_gpu_occupation"] = unavailable(str(error))


def build(receipts, *, campaign, probes=(), tasks=(), engineering=(), trajectory_paths=()):
    endpoints = [load_endpoint(path) for path in receipts]
    if not endpoints:
        raise ValueError("at least one completed matched assessment is required")
    first = endpoints[0]
    for endpoint in endpoints[1:]:
        check_common(first, endpoint)
    ids, fields = first["panel"]["sample_ids"], first["assessment"]["field_order"]
    indices = np.random.default_rng(BOOTSTRAP_SEED).integers(0, len(ids), size=(REPLICATES, len(ids)))
    measured, latest, summaries = {}, {}, []
    for endpoint in endpoints:
        key = (endpoint["arm"], endpoint["epoch"])
        if key in measured:
            raise ValueError("duplicate arm and age assessment")
        metrics, *arrays = endpoint_metrics(endpoint, indices)
        measured[key] = {"endpoint": endpoint, "arrays": arrays}
        if endpoint["arm"] not in latest or endpoint["epoch"] > latest[endpoint["arm"]]["epoch"]:
            latest[endpoint["arm"]] = endpoint
        summaries.append({"arm": endpoint["arm"], "epoch": endpoint["epoch"], "receipt": endpoint["wrapper"],
            "checkpoint": endpoint["plan"]["checkpoint"], "native_bank": endpoint["banks"]["native"]["ref"],
            "metrics": metrics})
    comparisons = []
    for age in sorted({age for _, age in measured}):
        for shape in ("BaseShape", "SpatialShape"):
            for seed in ("", "SecondSeed_"):
                left, right = f"{seed}ProgressiveBudget_{shape}", f"{seed}StaticBudget_{shape}"
                if (left, age) in measured and (right, age) in measured:
                    comparisons.append({"kind": "progressive_minus_static", "epoch": age, "left": left, "right": right,
                                        "metrics": _contrast(measured[(left, age)], measured[(right, age)], indices)})
        for budget in ("StaticBudget", "ProgressiveBudget"):
            left, right = f"{budget}_SpatialShape", f"{budget}_BaseShape"
            if (left, age) in measured and (right, age) in measured:
                comparisons.append({"kind": "spatial_minus_base", "epoch": age, "left": left, "right": right,
                                    "metrics": _contrast(measured[(left, age)], measured[(right, age)], indices)})
    histories = {arm: training_history(endpoint) for arm, endpoint in latest.items()}
    matrix_path = Path(campaign) / "configs/run_matrix.json"
    scheduled_ages = load(matrix_path)["checkpoint_ages"] if matrix_path.is_file() else [100, 200, 300, 400, 500]
    quality = quality_benchmarks(summaries, histories, Path(campaign) / "operations/startup_decision.json", scheduled_ages)
    attributable_quality_costs(quality, summaries, trajectory_paths, campaign)
    task_results = []
    for path in tasks:
        task = load(path)
        endpoint = measured.get((task.get("arm"), task.get("epoch")))
        if (task.get("schema") != "car_round9_validation_tasks_v1" or task.get("status") != "completed"
                or endpoint is None or task.get("child_native") != endpoint["endpoint"]["banks"]["native"]["ref"]):
            raise ValueError("task readout must bind an assessed endpoint native bank")
        data = load(checked_ref(task["tasks"]))
        if data.get("sample_ids") != ids or data.get("members") != 4:
            raise ValueError("task readout differs from the matched J4 panel")
        task_results.append({"arm": task["arm"], "epoch": task["epoch"], "paired": data["paired"], "receipt": ref(path)})
    return {"schema": "car_round9_learning_readout_v1", "status": "completed", "test_locked": True,
        "validation": {"sample_ids": ids, "field_order": fields, "field_units": first["assessment"]["field_units"],
            "physical_mask": first["assessment"]["physical_mask"], "members": 4,
            "example_selection": first["member"]["example_selection"],
            "bootstrap": {"replicates": REPLICATES, "seed": BOOTSTRAP_SEED, "unit": "paired condition; frames share one trajectory"},
            "interpretation": "Reused development VALIDATION; field limits are point rules, not population certification."},
        "endpoints": summaries, "comparisons": comparisons, "histories": histories, "time_to_quality": quality,
        "train64": probe_summary(probes, fields, histories), "online_early_area": online_early_area(histories),
        "tasks": task_results, "cost": cost_summary(campaign, receipts, tasks),
        "engineering": engineering_summary(engineering),
        "source_scope": "Native fields and separately generated selected support retain their declared physical masks, units and J4 member identities."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--assessment", type=Path, action="append", default=[])
    parser.add_argument("--trajectory", type=Path, action="append", default=[],
                        help="stopped trajectory receipt; reuse its hash-bound completed stages")
    parser.add_argument("--probe", action="append", default=[], metavar="ARM=RECEIPT")
    parser.add_argument("--task", type=Path, action="append", default=[])
    parser.add_argument("--engineering", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    probes = []
    for value in args.probe:
        if "=" not in value:
            parser.error("--probe requires ARM=RECEIPT")
        arm, path = value.split("=", 1)
        probes.append((arm, Path(path)))
    assessments, trajectory_probes, trajectory_tasks = trajectory_inputs(args.trajectory, args.campaign)
    assessments += args.assessment
    if not assessments:
        parser.error("at least one scored --assessment or --trajectory is required")
    data = build(assessments, campaign=args.campaign, probes=[*trajectory_probes, *probes],
                 tasks=[*trajectory_tasks, *args.task], engineering=args.engineering,
                 trajectory_paths=args.trajectory)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(args.output, flush=True)


if __name__ == "__main__":
    main()
