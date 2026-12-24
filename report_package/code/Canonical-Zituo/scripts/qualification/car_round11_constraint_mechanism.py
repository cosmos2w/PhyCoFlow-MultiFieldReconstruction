#!/usr/bin/env python3
"""TRAIN800 fixed-state ordinary/disabled feedback actions and coupled risk replay.

Historical checkpoints are read-only. Every batch/action restores its literal
SOURCE or Base300 state. The independent latent/complement replay retains the
action's observation tensors and selected support. No learning run is resumed.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

CODE = Path(__file__).resolve().parents[2]
ROOT = Path(os.environ.get("CAR_REPO_ROOT", str(CODE))).resolve()
sys.path[:0] = [str(CODE / "src"), str(CODE)]

import torch
import yaml

from phycoflow_reconstruction.data.training_batches import build_training_batch_source
from phycoflow_reconstruction.evaluation.adaptive_campaign import atomic_json, digest
from phycoflow_reconstruction.training.fidelity_quadrature import (
    rotating_field_risks,
    stratified_field_risks,
)
from phycoflow_reconstruction.training.model_lifecycle import load_training_aux_state
from phycoflow_reconstruction.training.post_training import _coherence_objective
from phycoflow_reconstruction.training.retention import post_training_mode
from phycoflow_reconstruction.training.scalable_fitting import _digest
from phycoflow_reconstruction.training.source import set_trainable_scope
from scripts.qualification import car_round11_action as action

INDEPENDENT_SEED_OFFSET = 13_000_031
METRICS = ("member_mse", "ensemble_mean_mse", "population_spread")


def json_tree(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, dict):
        return {key: json_tree(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_tree(item) for item in value]
    return value


def endpoint_risk_summary(endpoint, risks, complement, native_masses):
    """Reuse the physical quadrature for the exact member-MSE decomposition."""
    with torch.no_grad():
        selected = torch.stack(endpoint["members"], dim=1)
        other = torch.stack(endpoint["complement_members"], dim=1)
        selected_mean, other_mean = selected.mean(1, keepdim=True), other.mean(1, keepdim=True)
        common = (endpoint["query_indices"], complement, native_masses)
        mean_mse = stratified_field_risks(
            selected_mean, endpoint["target"], other_mean, endpoint["complement_target"],
            *common, metric="member_mse",
        )
        spread = stratified_field_risks(
            selected - selected_mean, torch.zeros_like(endpoint["target"]),
            other - other_mean, torch.zeros_like(endpoint["complement_target"]),
            *common, metric="member_mse",
        )
        residual = risks - mean_mse - spread
        selected_cpu, other_cpu = selected.detach().cpu(), other.detach().cpu()
        return {
            "member_mse": risks.detach().cpu(),
            "ensemble_mean_mse": mean_mse.detach().cpu(),
            "population_spread": spread.detach().cpu(),
            "decomposition_residual": residual.detach().cpu(),
            "endpoint_sha256": [_digest((selected_cpu[index], other_cpu[index]))
                                for index in range(selected.shape[0])],
            "member_count": selected.shape[1],
        }


def individual_field_products(gradient_rows, payload):
    """Raw-risk derivatives use the same full parameter order as the real action."""
    rows = gradient_rows.double()
    return {
        "gradient_norm": torch.linalg.vector_norm(rows, dim=1),
        "gradient_dot_composed_direction": rows @ payload["composed"].double(),
        "gradient_dot_clipped_direction": rows @ payload["clipped"].double(),
        "gradient_dot_actual_displacement": rows @ payload["displacement"].double(),
    }


def _coupling(batch, endpoint, complement, runtime):
    return {
        "sample_ids": list(batch.sample_ids),
        "observations": _digest([batch.obs_indices, batch.obs_field_ids, batch.obs_coords,
                                  batch.obs_values, batch.obs_valid_mask]),
        "selected": _digest(endpoint["query_indices"]), "complement": _digest(complement),
        "member_generator": endpoint["rollout_generator_state_sha256"],
        "query": _digest(asdict(runtime.batch)),
    }


@contextmanager
def _capture_action_risks(model, *, individual_gradients):
    """Instrument one diagnostic action without editing the production/helper route."""
    original = action.rotating_field_risks
    captured = {}

    def capture(candidate, endpoint, dataset, config, **kwargs):
        risks, complement = original(candidate, endpoint, dataset, config,
                                      **{**kwargs, "capture_endpoints": True})
        captured["summary"] = endpoint_risk_summary(endpoint, risks, complement, dataset.physical_weights)
        if individual_gradients:
            parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
            captured["field_gradient_rows"] = kwargs["endpoint_boundary"].rows(
                list(risks.mean(0).unbind()), parameters, chunk_size=1, include_complement=True,
            ).detach().cpu().double()
        return risks, complement

    action.rotating_field_risks = capture
    try:
        yield captured
    finally:
        action.rotating_field_risks = original


def observe(config, model, dataset, runtime, batch, checkpoint, scales, model_state, *, independent):
    """Score a restored model under fixed observations; vary only latent/complement draws."""
    model.load_state_dict(model_state, strict=True)
    load_training_aux_state(model, checkpoint)
    if runtime.batch is not None:
        runtime.finish_step(False)
    runtime.load_state_dict(deepcopy(checkpoint["scalable_runtime"]))
    step = int(checkpoint["global_step"])
    offset = INDEPENDENT_SEED_OFFSET if independent else 0
    seed = int(config["runtime"]["seed"]) + 1_000_003 + step + offset
    device = next(model.parameters()).device
    devices = [device] if device.type == "cuda" else []
    try:
        with torch.random.fork_rng(devices=devices), torch.no_grad():
            torch.random.default_generator.manual_seed(seed)
            if device.type == "cuda":
                with torch.cuda.device(device):
                    torch.cuda.manual_seed(seed)
            runtime.begin_step(step)
            endpoint, losses = {}, {}
            result, _ = _coherence_objective(
                model, batch, runtime.families, {name: None for name in runtime.families}, config,
                step=step, generator=torch.Generator(device=device).manual_seed(seed),
                family_scales=scales, family_losses=losses, endpoint_context=endpoint,
                scalable_runtime=runtime, scalable_probe=False,
            )
            risks, complement = rotating_field_risks(
                model, endpoint, dataset, config, absolute_step=step + offset,
                rollout_seed=seed, device=device, capture_endpoints=True,
            )
            return {
                "summary": endpoint_risk_summary(endpoint, risks, complement, dataset.physical_weights),
                "coupling": _coupling(batch, endpoint, complement, runtime),
                "family_values": {name: float((losses[name] * scales[name]
                    * float(getattr(runtime.families[name], "family_weight", 1.0))).detach())
                    for name in action.three_family_order(runtime.families)},
                "score_components": action.cpu_tree({name: {key: values[key] for key in
                    ("score_breakdown", "raw_score_breakdown") if key in values}
                    for name, values in result.diagnostics["families"].items()}),
                "latent_seed": seed, "complement_absolute_step": step + offset,
            }
    finally:
        if runtime.batch is not None:
            runtime.finish_step(False)


def require_coupling(observed, reference, *, independent):
    for key in ("sample_ids", "observations", "selected", "query"):
        if observed[key] != reference[key]:
            raise ValueError(f"risk replay changed {key}")
    if independent:
        if observed["member_generator"] == reference["member_generator"]:
            raise ValueError("independent latent replay reused the action generator")
        if observed["complement"] == reference["complement"]:
            raise ValueError("independent replay reused the action complement")
    elif observed != reference:
        raise ValueError("same-draw replay changed action coupling")


def metric_means(summary):
    return {key: summary[key].double().mean(0) for key in METRICS}


def metric_deltas(after, before):
    return {key: after[key].double() - before[key].double() for key in METRICS}


def condition_metrics(summary, index):
    return {**{key: summary[key][index] for key in (*METRICS, "decomposition_residual")},
            "endpoint_sha256": summary["endpoint_sha256"][index]}


def _output_path(output):
    campaign = (ROOT / "cases/turbulent_combustion/runs/coherence_adaptive_repair/round_11").resolve(strict=True)
    resolved = output.resolve()
    if resolved == campaign or not resolved.is_relative_to(campaign):
        raise ValueError("mechanism output must be a new case-owned Round11 attempt")
    resolved.mkdir(parents=True, exist_ok=False)
    return resolved


def run(args):
    if not os.environ.get("CAR_ROUND11_LEASE_TOKEN") or args.device.type != "cuda":
        raise ValueError("a measured Round11 CUDA preparation lease is required")
    output = _output_path(args.output)
    config_path = args.run / "resolved_config.yaml"
    backend = action.configure_backend(yaml.safe_load(config_path.read_text()))
    torch.set_num_threads(4)
    started = time.time()
    receipt = {
        "schema": "car_round11_train800_constraint_mechanism_v1", "status": "failed", "test_locked": True,
        "executor": args.executor, "config_sha256": digest(config_path),
        "source_checkpoint_sha256": digest(args.run / "checkpoints/epoch_000.pt"),
        "mature_checkpoint_sha256": digest(args.checkpoint), "device": str(args.device),
        "hardware": torch.cuda.get_device_name(args.device), "backend": backend,
        "panel": "existing immutable TRAIN800", "expected_conditions_per_state": 800,
        "batch_sizes": [64] * 12 + [32], "independent_seed_offset": INDEPENDENT_SEED_OFFSET,
        "forecast_work": {"restored_real_actions": 52, "additional_risk_and_score_replays": 130,
                          "individual_field_rows": 130, "prediction_paths_total": 182},
        "risk_metric": "physical_member_mse_model_units", "risk_decomposition":
            "member_mse = ensemble_mean_mse + population_spread; population divisor is J",
        "first_order_sign": "negative gradient_dot_actual_displacement predicts lower field risk",
        "direction_sign": "positive gradient_dot_composed/clipped_direction predicts descent before Adam",
        "source_first_action_rationale": "SOURCE starts with zero multipliers, so ordinary and disabled feedback omit the same primal field row; future PI feedback may differ from future disabled actions.",
        "scope": "independent one-action clones, not a training trajectory or held-out efficacy assessment",
        "states": {},
    }
    atomic_json(output / "predeclared_contract.json", receipt)
    dataset = source = None
    try:
        config, model, dataset, panel, initial, scales = action.load_context(config_path, args.device)
        post_training_mode(model, config)
        set_trainable_scope(model, config["trainable"])
        if (config["optimization"]["batch_size"] != 64
                or config["coherence"]["compute_budget"]["batch_size"] != 64):
            raise ValueError("the declared B64 ordinary action is required")
        runtime = action.production_runtime(config, model, dataset, initial)
        states = {
            "SOURCE": torch.load(args.run / "checkpoints/epoch_000.pt", map_location="cpu", weights_only=False),
            "R10_BaseShape300": torch.load(args.checkpoint, map_location="cpu", weights_only=False),
        }
        if states["SOURCE"]["global_step"] != 0 or states["R10_BaseShape300"]["global_step"] != 3600:
            raise ValueError("literal SOURCE and R10 Base300 checkpoints are required")
        if _digest(model.state_dict()) != _digest(states["SOURCE"]["model"]):
            raise ValueError("materialized SOURCE mismatch")
        parameter_names = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
        if parameter_names != json.loads((args.run / "artifacts/trainable_parameters.json").read_text())["names"]:
            raise ValueError("parameter ordering changed")
        receipt["panel_sha256"] = _digest((panel["sample_ids"], panel["sample_indices"]))
        receipt["field_order"] = list(states["SOURCE"]["external_policy"]["reference"]["field_names"])
        receipt["field_units_squared"] = states["SOURCE"]["external_policy"]["reference"].get(
            "field_units_squared", ["squared model units"] * len(receipt["field_order"]))
        if len(receipt["field_order"]) != 5:
            raise ValueError("this mechanism question requires the five declared fields")
        atomic_json(output / "panel.json", {"sample_ids": panel["sample_ids"],
                    "sample_indices": panel["sample_indices"], "split": "train"})
        with (output / "batches.jsonl").open("w") as batch_stream, (output / "per_condition.jsonl").open("w") as condition_stream:
            for label, state in states.items():
                multipliers = state["external_policy"]["multipliers"]
                if (label == "SOURCE") != all(value == 0 for value in multipliers):
                    raise ValueError("SOURCE must be zero-feedback and Base300 must have active feedback")
                ids = panel["sample_indices"]
                source = build_training_batch_source(dataset, [ids[start:start + 64] for start in range(0, 800, 64)],
                    config, query_points=4096, device=args.device, start_step=0)
                cursor, batch_rows = 0, []
                for batch_index, batch in enumerate(source):
                    batch_started = time.time()
                    count = len(batch.sample_ids)
                    if list(batch.sample_ids) != panel["sample_ids"][cursor:cursor + count]:
                        raise ValueError("TRAIN800 identity/order changed")
                    before_independent = observe(config, model, dataset, runtime, batch, state, scales,
                                                 state["model"], independent=True)
                    with _capture_action_risks(model, individual_gradients=True) as ordinary_capture:
                        ordinary = action.make_action(config, model, dataset, runtime, batch, state, scales,
                                                      args.executor)
                    before = ordinary_capture["summary"]
                    gradients = ordinary_capture["field_gradient_rows"]
                    require_coupling(before_independent["coupling"], ordinary["coupling"], independent=True)
                    after_ordinary = {
                        "action": observe(config, model, dataset, runtime, batch, state, scales,
                                          ordinary["model"], independent=False),
                        "independent": observe(config, model, dataset, runtime, batch, state, scales,
                                               ordinary["model"], independent=True),
                    }
                    with _capture_action_risks(model, individual_gradients=False) as disabled_capture:
                        disabled = action.make_action(config, model, dataset, runtime, batch, state, scales,
                                                      args.executor, disable_feedback=True)
                    require_coupling(disabled["coupling"], ordinary["coupling"], independent=False)
                    for key in METRICS:
                        if not torch.equal(disabled_capture["summary"][key], before[key]):
                            raise ValueError("ordinary/disabled pre-action field risk differs")
                    after_disabled = {
                        "action": observe(config, model, dataset, runtime, batch, state, scales,
                                          disabled["model"], independent=False),
                        "independent": observe(config, model, dataset, runtime, batch, state, scales,
                                               disabled["model"], independent=True),
                    }
                    for observed in (after_ordinary["action"], after_disabled["action"]):
                        require_coupling(observed["coupling"], ordinary["coupling"], independent=False)
                    for observed in (after_ordinary["independent"], after_disabled["independent"]):
                        require_coupling(observed["coupling"], before_independent["coupling"], independent=False)
                    source_equality = action.tensor_comparison(ordinary["displacement"], disabled["displacement"])
                    if label == "SOURCE" and not source_equality["passed"]:
                        raise ValueError("zero-multiplier SOURCE first actions differ")
                    row = {
                        "state": label, "batch": batch_index, "conditions": count,
                        "sample_ids": list(batch.sample_ids), "action_coupling": ordinary["coupling"],
                        "independent_coupling": before_independent["coupling"],
                        "independent_latent_seed": before_independent["latent_seed"],
                        "independent_complement_absolute_step": before_independent["complement_absolute_step"],
                        "multipliers_before": multipliers, "ordinary_disabled_displacement": source_equality,
                        "field_gradient_sha256": _digest(gradients),
                        "first_order": {"ordinary": individual_field_products(gradients, ordinary),
                                        "feedback_disabled": individual_field_products(gradients, disabled)},
                        "family_before": {"order": ordinary["family_order"], "values": ordinary["family_values"],
                                          "score_components": ordinary["score_components"]},
                        "family_before_independent": {key: before_independent[key] for key in ("family_values", "score_components")},
                        "draws": {}, "wall_seconds": time.time() - batch_started,
                    }
                    for draw, reference in (("action", before), ("independent", before_independent["summary"])):
                        ordinary_after, disabled_after = after_ordinary[draw], after_disabled[draw]
                        row["draws"][draw] = {
                            "before": metric_means(reference),
                            "ordinary_after": metric_means(ordinary_after["summary"]),
                            "feedback_disabled_after": metric_means(disabled_after["summary"]),
                            "ordinary_delta": {key: value.mean(0) for key, value in metric_deltas(ordinary_after["summary"], reference).items()},
                            "feedback_disabled_delta": {key: value.mean(0) for key, value in metric_deltas(disabled_after["summary"], reference).items()},
                            "ordinary_minus_disabled": {key: value.mean(0) for key, value in metric_deltas(ordinary_after["summary"], disabled_after["summary"]).items()},
                            "family_after": {"ordinary": {key: ordinary_after[key] for key in ("family_values", "score_components")},
                                             "feedback_disabled": {key: disabled_after[key] for key in ("family_values", "score_components")}},
                        }
                    for index, sample_id in enumerate(batch.sample_ids):
                        condition = {"state": label, "batch": batch_index, "sample_id": sample_id, "draws": {}}
                        for draw, reference in (("action", before), ("independent", before_independent["summary"])):
                            condition["draws"][draw] = {
                                "before": condition_metrics(reference, index),
                                "ordinary_after": condition_metrics(after_ordinary[draw]["summary"], index),
                                "feedback_disabled_after": condition_metrics(after_disabled[draw]["summary"], index),
                            }
                        condition_stream.write(json.dumps(json_tree(condition), allow_nan=False) + "\n")
                    batch_stream.write(json.dumps(json_tree(row), allow_nan=False) + "\n")
                    batch_stream.flush()
                    condition_stream.flush()
                    batch_rows.append(row)
                    cursor += count
                    receipt["states"][label] = {"completed_conditions": cursor, "completed_batches": len(batch_rows)}
                    atomic_json(output / "receipt.json", receipt)
                    del ordinary, disabled, gradients, ordinary_capture, disabled_capture
                source.close()
                source = None
                if cursor != 800 or len(batch_rows) != 13:
                    raise ValueError("the required matched TRAIN800 mechanism panel is incomplete")
                summary = {"conditions": cursor, "batches": len(batch_rows), "draws": {}}
                for draw in ("action", "independent"):
                    summary["draws"][draw] = {quantity: {metric: sum(
                        row["conditions"] * row["draws"][draw][quantity][metric] for row in batch_rows) / cursor
                        for metric in METRICS} for quantity in ("before", "ordinary_after", "feedback_disabled_after",
                            "ordinary_delta", "feedback_disabled_delta", "ordinary_minus_disabled")}
                receipt["states"][label].update(summary=json_tree(summary))
                atomic_json(output / "receipt.json", receipt)
        receipt.update(status="completed", complete=True)
    except BaseException as exc:
        receipt.update(error_type=type(exc).__name__, error=str(exc), complete=False)
        raise
    finally:
        if source is not None:
            source.close()
        if dataset is not None:
            dataset.close()
        receipt.update(wall_seconds=time.time() - started, end_unix=time.time())
        atomic_json(output / "receipt.json", receipt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", type=torch.device, required=True)
    parser.add_argument("--executor", choices=("factored", "joint_selected_family_field"), required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
