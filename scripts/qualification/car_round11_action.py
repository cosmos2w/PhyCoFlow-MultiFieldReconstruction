#!/usr/bin/env python3
"""Same-state R11 endpoint scheduling and actual Adam/PI qualification.

Loads historical artifacts read-only. Incumbent repeatability is recorded before
candidate inspection. This is a numerical action check, not learning evidence.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

CODE = Path(__file__).resolve().parents[2]
ROOT = Path(os.environ.get("CAR_REPO_ROOT", CODE)).resolve()
sys.path[:0] = [str(CODE / "src"), str(CODE)]

import torch
import yaml

from phycoflow_reconstruction.coherence.compose import three_family_order
from phycoflow_reconstruction.data.training_batches import build_training_batch_source
from phycoflow_reconstruction.evaluation.adaptive_campaign import atomic_json, digest
from phycoflow_reconstruction.training import fidelity_budget as policy_module
from phycoflow_reconstruction.training.fidelity_budget import ExternalPolicy, _flat_parameters
from phycoflow_reconstruction.training.fidelity_quadrature import rotating_field_risks
from phycoflow_reconstruction.training.model_lifecycle import load_training_aux_state
from phycoflow_reconstruction.training.multitask import (
    EndpointBoundary,
    FamilyScalarizer,
    OuterAggregator,
)
from phycoflow_reconstruction.training.post_training import (
    _coherence_objective,
    _scheduled_model_lr,
)
from phycoflow_reconstruction.training.retention import post_training_mode
from phycoflow_reconstruction.training.scalable_fitting import _digest
from phycoflow_reconstruction.training.scalable_runtime import ScalableRuntime
from phycoflow_reconstruction.training.source import set_trainable_scope
from scripts.qualification.car_round5_panel_replay import load_context
from scripts.qualification.car_round7_executor import configure_backend


def production_runtime(config, model, dataset, initial):
    """Reconstruct all current production runtime settings, including R10 Shape."""
    settings = config["coherence"]["scalable_anchored_coherence"]
    allocation = settings.get("allocation", {})
    runtime = ScalableRuntime(initial.artifacts, initial.families, steps_per_epoch=12,
        expected_provenance=initial.artifacts["provenance"],
        seed=int(config["runtime"]["seed"]) + 800048,
        scoring_mode="conditional" if model.capabilities.generative else "deterministic",
        allocation_mode=allocation.get("mode"), uniform_epochs=int(allocation.get("uniform_epochs", 0)),
        condition_query_groups=int(settings.get("condition_query_groups", 1)),
        scale_objective=settings.get("scale_objective", "composite"),
        scale_joint_kappa=settings.get("scale_joint_kappa", 1.0),
        shape_mixture=settings.get("shape_mixture"))
    declaration = settings["common_prefit"]
    if digest(Path(declaration["path"])) != declaration["sha256"]:
        raise ValueError("frozen prefit changed")
    runtime.calibration.load_prefit(json.loads(Path(declaration["path"]).read_text()))
    runtime.capture_score_components = True
    return runtime


def cpu_tree(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: cpu_tree(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(cpu_tree(item) for item in value)
    if isinstance(value, list):
        return [cpu_tree(item) for item in value]
    return deepcopy(value)


def tensor_comparison(actual, reference, *, atol=2e-7, rtol=2e-5):
    actual, reference = actual.double(), reference.double()
    delta = (actual - reference).abs()
    threshold = atol + rtol * reference.abs()
    near_zero = reference.abs() <= atol
    norm = float(reference.norm())
    return {"max_abs": float(delta.max()) if delta.numel() else 0.0,
        "relative_l2": float(delta.norm()) / norm if norm else None,
        "reference_l2": norm, "failed_elements": int((delta > threshold).sum()),
        "near_zero_elements": int(near_zero.sum()),
        "near_zero_max_abs": float(delta[near_zero].max()) if bool(near_zero.any()) else 0.0,
        "atol": atol, "rtol": rtol,
        "passed": bool(torch.isfinite(actual).all() and (delta <= threshold).all())}


def compare_tree(actual, reference, path="", *, atol=2e-7, rtol=2e-5):
    results = {}
    if isinstance(reference, torch.Tensor):
        results[path] = tensor_comparison(actual, reference, atol=atol, rtol=rtol)
    elif isinstance(reference, dict):
        if set(actual) != set(reference):
            raise ValueError(f"state keys differ at {path}")
        for key in reference:
            results.update(compare_tree(actual[key], reference[key], f"{path}/{key}", atol=atol, rtol=rtol))
    elif isinstance(reference, (list, tuple)):
        if len(actual) != len(reference):
            raise ValueError(f"state length differs at {path}")
        for index, value in enumerate(reference):
            results.update(compare_tree(actual[index], value, f"{path}/{index}", atol=atol, rtol=rtol))
    elif isinstance(reference, float):
        results[path] = tensor_comparison(torch.tensor(actual, dtype=torch.float64),
                                         torch.tensor(reference, dtype=torch.float64), atol=atol, rtol=rtol)
    elif actual != reference:
        raise ValueError(f"state value differs at {path}: {actual!r} vs {reference!r}")
    return results


class CapturedAggregator(OuterAggregator):
    def _aggregate(self, gradients, **kwargs):
        self.rows_cpu = cpu_tree(gradients)
        direction, diagnostics = super()._aggregate(gradients, **kwargs)
        self.direction_cpu = cpu_tree(direction)
        return direction, diagnostics


class CapturedBoundary(EndpointBoundary):
    def __init__(self):
        super().__init__()
        self.field_cpu = None

    def rows(self, losses, parameters, *, chunk_size, include_complement=False):
        rows = super().rows(losses, parameters, chunk_size=chunk_size, include_complement=include_complement)
        if include_complement:
            self.field_cpu = cpu_tree(rows[0])
        return rows

    def joint_selected_family_field_rows(self, family_losses, parameters, *, field_loss=None):
        rows, field = super().joint_selected_family_field_rows(family_losses, parameters, field_loss=field_loss)
        self.field_cpu = cpu_tree(field)
        return rows, field


def restore_objects(config, model, runtime, state, parameters):
    model.load_state_dict(state["model"], strict=True)
    load_training_aux_state(model, state)
    if runtime.batch is not None:
        runtime.finish_step(False)
    runtime.load_state_dict(deepcopy(state["scalable_runtime"]))
    optimizer = torch.optim.AdamW(parameters, lr=float(config["optimization"]["lr"]),
        weight_decay=float(config["optimization"].get("weight_decay", 0)),
        betas=tuple(config["optimization"].get("adam_betas", (0.9, 0.999))))
    optimizer.load_state_dict(deepcopy(state["optimizer"]))
    lr = _scheduled_model_lr(config["optimization"], state["global_step"], 12)
    for group in optimizer.param_groups:
        group["lr"] = float(config["optimization"]["lr"] if lr is None else lr)
    saved = state["external_policy"]
    policy = ExternalPolicy(saved["settings"], saved["reference"], parameters[0].device)
    policy.load_state_dict(deepcopy(saved))
    return optimizer, policy


def make_action(config, model, dataset, runtime, batch, state, scales, method, *, disable_feedback=False,
                capture_field_rows=False, capture_cotangents=True, restore_saved_rng=False):
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer, policy = restore_objects(config, model, runtime, state, parameters)
    if disable_feedback:
        with torch.no_grad():
            policy._multiplier.weight.zero_()
    step = int(state["global_step"])
    seed = int(config["runtime"]["seed"]) + 1_000_003 + step
    if restore_saved_rng:
        torch.set_rng_state(state["rng_state"]["torch_cpu"])
        torch.cuda.set_rng_state_all(state["rng_state"]["torch_cuda"])
    else:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    runtime.begin_step(step)
    boundary = CapturedBoundary()
    losses, endpoint = {}, {}
    result, _ = _coherence_objective(model, batch, runtime.families, {n: None for n in runtime.families}, config,
        step=step, generator=torch.Generator(device=parameters[0].device).manual_seed(seed),
        family_scales=scales, family_losses=losses, endpoint_context=endpoint,
        scalable_runtime=runtime, scalable_probe=False, endpoint_boundary=boundary)
    family, _ = FamilyScalarizer(config["optimization"]["multitask"]["family_scalarization"])(
        losses, scales=scales, weights={n: float(getattr(f, "family_weight", 1.0)) for n, f in runtime.families.items()})
    order = three_family_order(runtime.families)
    family = {n: family[n] for n in order}
    risks, complement = rotating_field_risks(model, endpoint, dataset, config, absolute_step=step,
        rollout_seed=seed, device=parameters[0].device, endpoint_boundary=boundary)
    risk = risks.mean(0)
    control, _, _ = policy._control_values(risk, policy.reference.violations(risk))
    active = any(x != 0 for x in policy._multipliers())
    field_loss = policy._lagrangian_objective(risk.new_zeros(()), control) if active else None
    leaves = [leaf for _, leaf in boundary.selected + boundary.complement]
    cotangents = ([torch.autograd.grad(loss, leaves, retain_graph=True, allow_unused=True)
                   for loss in [*family.values(), *([field_loss] if active else [])]]
                  if capture_cotangents else [])
    payload = {"family_values": cpu_tree(torch.stack(list(family.values()))), "risk": cpu_tree(risk),
        "endpoint_cotangents": cpu_tree(cotangents),
        "selected_endpoints": cpu_tree([x for x in endpoint["members"]]),
        "coupling": {"sample_ids": list(batch.sample_ids),
            "observations": _digest([batch.obs_indices, batch.obs_field_ids, batch.obs_coords, batch.obs_values, batch.obs_valid_mask]),
            "selected": _digest(endpoint["query_indices"]), "complement": _digest(complement),
            "member_generator": endpoint["rollout_generator_state_sha256"], "query": _digest(asdict(runtime.batch))},
        "family_order": list(order), "score_diagnostics": cpu_tree(result.diagnostics),
        "score_components": cpu_tree({name: {key: values[key] for key in
            ("score_breakdown", "raw_score_breakdown") if key in values}
            for name, values in result.diagnostics["families"].items()})}
    if capture_field_rows:
        active_fields = [name for name, multiplier in zip(policy.reference.field_names, policy._multipliers())
                         if multiplier != 0]
        payload["active_field_rows"] = {
            name: cpu_tree(row) for name, row in zip(active_fields, boundary.rows(
                [value for value, weight in zip(control.unbind(), policy._multipliers()) if weight != 0],
                parameters, chunk_size=1, include_complement=True,
            ))
        } if active_fields else {}
    aggregator = CapturedAggregator({"method": "torchjd_config", "family_vjp": method, "vjp_chunk_size": 2})
    before = _flat_parameters(parameters).cpu()
    assigned = {}
    assign = policy_module._assign_flat_gradient
    def capture_assign(params, direction):
        assigned["composed"] = cpu_tree(direction)
        return assign(params, direction)
    policy_module._assign_flat_gradient = capture_assign
    try:
        diagnostics = policy.update_with_coherence_aggregation(model, optimizer, family, risk,
            config["optimization"].get("grad_clip"), aggregator, endpoint_boundary=boundary)
    finally:
        policy_module._assign_flat_gradient = assign
    payload.update(family_rows=aggregator.rows_cpu, config_direction=aggregator.direction_cpu,
        field_row=boundary.field_cpu if boundary.field_cpu is not None else torch.zeros_like(aggregator.rows_cpu[0]),
        composed=assigned["composed"], clipped=cpu_tree(torch.cat([p.grad.reshape(-1) for p in parameters])),
        displacement=_flat_parameters(parameters).cpu() - before, model=cpu_tree(model.state_dict()),
        optimizer=cpu_tree(optimizer.state_dict()), next_pi=cpu_tree(policy.state_dict()), diagnostics=diagnostics)
    runtime.finish_step(False)
    return payload


def run(args):
    if not os.environ.get("CAR_ROUND11_LEASE_TOKEN") or args.device.type != "cuda":
        raise ValueError("a measured Round11 CUDA preparation lease is required")
    args.output.mkdir(parents=True, exist_ok=False)
    config_path = args.run / "resolved_config.yaml"
    backend = configure_backend(yaml.safe_load(config_path.read_text()))
    torch.set_num_threads(4)
    torch._C._debug_only_display_vmap_fallback_warnings(True)
    started = time.time()
    receipt = {"schema": "car_round11_actual_action_v1", "status": "failed", "test_locked": True,
        "tolerances_declared_before_candidate": {"action_atol": 2e-7, "action_rtol": 2e-5,
            "row_atol": 2e-7, "row_rtol": 2e-5,
            "basis": "existing fixed FP32 action contract; incumbent repeats assessed first; no relaxation"},
        "config_sha256": digest(config_path), "mature_checkpoint_sha256": digest(args.checkpoint),
        "source_checkpoint_sha256": digest(args.run / "checkpoints/epoch_000.pt"),
        "device": str(args.device), "hardware": torch.cuda.get_device_name(args.device), "backend": backend,
        "states": {}}
    atomic_json(args.output / "predeclared_contract.json", receipt)
    dataset = source = None
    try:
        config, model, dataset, panel, initial, scales = load_context(config_path, args.device)
        post_training_mode(model, config)
        set_trainable_scope(model, config["trainable"])
        runtime = production_runtime(config, model, dataset, initial)
        states = {"SOURCE": torch.load(args.run / "checkpoints/epoch_000.pt", map_location="cpu", weights_only=False),
                  "R10_BaseShape300": torch.load(args.checkpoint, map_location="cpu", weights_only=False)}
        if states["SOURCE"]["global_step"] != 0 or states["R10_BaseShape300"]["global_step"] != 3600:
            raise ValueError("SOURCE and exact mature epoch300 are required")
        if _digest(model.state_dict()) != _digest(states["SOURCE"]["model"]):
            raise ValueError("materialized SOURCE mismatch")
        names = [name for name, p in model.named_parameters() if p.requires_grad]
        if names != json.loads((args.run / "artifacts/trainable_parameters.json").read_text())["names"]:
            raise ValueError("parameter ordering changed")
        source = build_training_batch_source(dataset, [panel["sample_indices"][:64]], config,
                                             query_points=4096, device=args.device, start_step=0)
        batch = next(iter(source))
        if list(batch.sample_ids) != panel["sample_ids"][:64]:
            raise ValueError("matched TRAIN identity mismatch")
        comparison_keys = ("family_values", "score_components", "risk", "endpoint_cotangents", "selected_endpoints", "family_rows",
            "config_direction", "field_row", "composed", "clipped", "displacement", "model", "optimizer", "next_pi")
        all_qualified = True
        for name, state in states.items():
            baseline = None
            entries = []
            for label, method in (("Incumbent_Repeat1", "factored"), ("Incumbent_Repeat2", "factored"),
                                  ("Joint_Selected_Family_Field_VJP", "joint_selected_family_field")):
                torch.cuda.synchronize(args.device)
                torch.cuda.reset_peak_memory_stats(args.device)
                action_start = time.time()
                payload = make_action(config, model, dataset, runtime, batch, state, scales, method)
                torch.cuda.synchronize(args.device)
                torch.save(payload, args.output / f"{name}_{label}.pt")
                entry = {"setting": label, "seconds_instrumented": time.time() - action_start,
                    "peak_allocated_bytes": torch.cuda.max_memory_allocated(args.device),
                    "peak_reserved_bytes": torch.cuda.max_memory_reserved(args.device)}
                if baseline is None:
                    baseline = payload
                else:
                    if payload["coupling"] != baseline["coupling"]:
                        raise ValueError("incumbent/candidate inputs or draws differ")
                    comparisons = {key: compare_tree(payload[key], baseline[key], key) for key in comparison_keys}
                    entry["comparisons"] = comparisons
                    entry["qualified"] = all(item["passed"] for group in comparisons.values() for item in group.values())
                    entry["per_family_rows"] = {family: tensor_comparison(payload["family_rows"][i], baseline["family_rows"][i])
                                                  for i, family in enumerate(payload["family_order"])}
                    all_qualified &= entry["qualified"]
                entries.append(entry)
                receipt["states"][name] = entries
                atomic_json(args.output / "receipt.json", receipt)
                del payload
            del baseline
        receipt.update(status="completed", qualified=all_qualified,
            qualification_scope="same-state endpoint/family/field/ConFIG/composed/clipped/Adam/model/PI; no trajectory or timing claim")
    except BaseException as exc:
        receipt.update(error_type=type(exc).__name__, error=str(exc), qualified=False)
        raise
    finally:
        if source is not None:
            source.close()
        if dataset is not None:
            dataset.close()
        receipt.update(wall_seconds=time.time() - started, end_unix=time.time())
        atomic_json(args.output / "receipt.json", receipt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", type=torch.device, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
