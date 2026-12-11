#!/usr/bin/env python3
"""Replay fixed mature Round 1 actions on the frozen TRAIN conditions."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import defaultdict
from contextlib import ExitStack
from functools import wraps
from pathlib import Path
from statistics import mean
from time import perf_counter, time
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

import torch
import yaml

from phycoflow_reconstruction.coherence import (
    build_enabled_families,
    query_runtime,
    shape_compute,
    state_compute,
)
from phycoflow_reconstruction.coherence.query_sampling import full_target_query_batch
from phycoflow_reconstruction.data.training_batches import build_training_batch_source
from phycoflow_reconstruction.evaluation.adaptive_campaign import atomic_json, digest
from phycoflow_reconstruction.training.retention import post_training_mode
from phycoflow_reconstruction.training.source import load_source_model, set_trainable_scope
from scripts.qualification import car_round11_action as action
from scripts.qualification.car_round5_panel_replay import independent_query, load_replay_core
from scripts.qualification.car_round7_executor import configure_backend

TOLERANCE = {"atol": 2e-7, "rtol": 2e-5}
COMMON = ("family_values", "score_components", "risk", "endpoint_cotangents", "selected_endpoints",
          "family_rows", "config_direction", "field_row", "composed", "clipped", "displacement",
          "model", "optimizer", "next_pi")


def context(config, run, device):
    model, dataset, meta = load_source_model(config, device)
    post_training_mode(model, config)
    for key, value in config["optimization"].get("rollout_execution", {}).items():
        setattr(model, "rollout_" + key, value)
    names = set_trainable_scope(model, config["trainable"])
    if list(names) != json.loads((run / "artifacts/trainable_parameters.json").read_text())["names"]:
        raise ValueError("saved trainable parameter order changed")
    declaration = config["coherence"]["scalable_anchored_coherence"]["common_core"]
    panel_path = Path(declaration["source_panel_path"])
    if digest(panel_path) != declaration["source_panel_sha256"]:
        raise ValueError("frozen SOURCE TRAIN panel changed")
    panel = torch.load(panel_path, map_location="cpu", weights_only=True)
    if (panel["parameter_buffer_sha256"] != action._digest(model.state_dict())
            or panel["source_weight_view_sha256"] != meta["materialized_view_sha256"]):
        raise ValueError("SOURCE weights do not match frozen TRAIN panel")
    families = build_enabled_families(config["coherence"], dataset.data_spec, dataset.normalizer)
    for name, family in families.items():
        declaration = config["coherence"]["frozen_family_artifacts"][name]
        path = Path(declaration["path"])
        if digest(path) != declaration["sha256"]:
            raise ValueError(f"changed frozen {name} observer")
        family.load_state_artifact(torch.load(path, map_location="cpu", weights_only=True))
        families[name] = family.to(device)
    core = load_replay_core(run / "resolved_config.yaml", config)
    runtime = action.production_runtime(config, model, dataset,
                                        SimpleNamespace(artifacts=core, families=families))
    return model, dataset, panel, runtime


def profile_scopes(stack, runtime, device):
    times = defaultdict(float)
    calls = defaultdict(int)

    def timed(name, function):
        @wraps(function)
        def call(*args, **kwargs):
            torch.cuda.synchronize(device)
            started = perf_counter()
            value = function(*args, **kwargs)
            torch.cuda.synchronize(device)
            times[name] += perf_counter() - started
            calls[name] += 1
            return value
        return call

    score = runtime.score_family

    def score_family(name, *args, **kwargs):
        return timed(name, score)(name, *args, **kwargs)

    stack.enter_context(patch.object(runtime, "score_family", score_family))
    stack.enter_context(patch.object(state_compute, "_detached_cdf",
        timed("state_detached_cdf", state_compute._detached_cdf)))
    stack.enter_context(patch.object(shape_compute.LazyPooledShape, "score",
        timed("shape_pairing_reduction", shape_compute.LazyPooledShape.score)))
    model_rows = action.EndpointBoundary._model_rows
    scopes = {"round7_field_model_reverse", "round11_complement_model_reverse"}

    def reverse(*args, **kwargs):
        scope = kwargs["scope"]
        name = scope if scope in scopes else "selected_model_reverse"
        return timed(name, model_rows)(*args, **kwargs)

    stack.enter_context(patch.object(action.EndpointBoundary, "_model_rows", staticmethod(reverse)))
    return times, calls


def direct_scale(draws, target, **kwargs):
    kwargs.pop("band_power", None)
    return query_runtime.sampled_scale(draws, target, full_target_query_batch(draws.shape[-1]), **kwargs)


def vector_delta(value, reference):
    value, reference = value.double(), reference.double()
    norm, ref_norm = float(value.norm()), float(reference.norm())
    return {"l2": norm, "reference_l2": ref_norm, "delta_l2": float((value - reference).norm()),
            "relative_l2": float((value - reference).norm()) / ref_norm if ref_norm else None,
            "angle_degrees": math.degrees(math.acos(max(-1., min(1., float(value @ reference) /
                              (norm * ref_norm))))) if norm and ref_norm else None}


def comparisons(actual, expected, keys=COMMON):
    results = {key: action.compare_tree(actual[key], expected[key], key, **TOLERANCE) for key in keys}
    return {key: {"passed": all(row["passed"] for row in group.values()),
                  "max_abs": max((row["max_abs"] for row in group.values()), default=0.),
                  "failed": {path: row for path, row in group.items() if not row["passed"]}}
            for key, group in results.items()}


def run(args):
    started = time()
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    receipt = {"status": "running", "test_locked": True, "start_unix": started, "phase": args.phase,
               "checkpoint": str(args.checkpoint.resolve()), "checkpoint_sha256": args.sha256,
               "tolerance": TOLERANCE, "batches": []}
    dataset = stream = None
    try:
        if not os.environ.get("PHYCOFLOW_THEORY_REPAIR_GPU_LEASE_TOKEN") or digest(args.checkpoint) != args.sha256:
            raise ValueError("GPU lease and exact rolling parent hash are required")
        device = torch.device(args.device)
        torch.set_num_threads(4)
        config_path = args.run / "resolved_config.yaml"
        cfg = yaml.safe_load(config_path.read_text())
        backend = configure_backend(cfg)
        receipt.update(backend=backend, device=str(device), hardware=torch.cuda.get_device_name(device),
                       visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
                       topology_workers=int(os.environ.get("PHYCOFLOW_TOPOLOGY_WORKERS", "1")),
                       config_sha256=digest(config_path), torch=torch.__version__, cuda=torch.version.cuda)
        state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        step = args.epoch * 12
        if (state["global_step"] != step or state["scalable_runtime"]["step"] != step
                or state["external_policy"]["completed_updates"] != step
                or not any(state["external_policy"]["multipliers"])):
            raise ValueError("mature rolling checkpoint and nonzero active PI are required")
        model, dataset, panel, runtime = context(cfg, args.run, device)
        count = 2 if args.phase == "estimator" else 1
        indices = panel["sample_indices"]
        stream = build_training_batch_source(dataset, [indices[i*64:(i+1)*64] for i in range(count)],
                                             cfg, query_points=4096, device=device, start_step=step)
        method = cfg["optimization"]["multitask"]["coherence_aggregation"]["family_vjp"]
        receipt["executor"] = method
        exhaustive_means = []
        for index, batch in enumerate(stream):
            if list(batch.sample_ids) != panel["sample_ids"][index*64:(index+1)*64]:
                raise ValueError("TRAIN batch conditions differ from frozen panel")
            def replay(*, draw=0, mode="sampled", scalar=False, timing=False, field_rows=False,
                       current_batch=batch, original_begin=runtime.begin_step):
                def begin(step):
                    original_begin(step)
                    if draw:
                        runtime.batch = independent_query(runtime, draw)
                    runtime.scale_additive_mode = mode

                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
                start = perf_counter()
                runtime.begin_step = begin
                try:
                    with ExitStack() as stack:
                        if scalar:
                            stack.enter_context(patch.object(query_runtime, "exhaustive_additive_scale", direct_scale))
                        if timing:
                            times, calls = profile_scopes(stack, runtime, device)
                        payload = action.make_action(cfg, model, dataset, runtime, current_batch, state,
                            state["family_scales"], method, capture_field_rows=field_rows,
                            capture_cotangents=not timing, restore_saved_rng=True)
                finally:
                    runtime.begin_step = original_begin
                    runtime.scale_additive_mode = "sampled"
                    runtime.blocks.clear()
                    runtime.difficulties.clear()
                torch.cuda.synchronize(device)
                info = {"instrumented_seconds": perf_counter() - start,
                        "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
                        "peak_reserved_bytes": torch.cuda.max_memory_reserved(device)}
                if timing:
                    info.update(scope_seconds=dict(times), scope_calls=dict(calls))
                if not torch.count_nonzero(payload["field_row"]):
                    raise ValueError("active weighted field row did not reach model parameters")
                return payload, info

            if args.phase == "profile":
                replay(timing=True)
                _, measured = replay(timing=True)
                receipt["batches"].append({"conditions": list(batch.sample_ids), **measured})
                continue

            if args.phase == "shape_workers":
                baseline, previous = replay(field_rows=True)
                with patch.dict(os.environ, {"PHYCOFLOW_TOPOLOGY_WORKERS": "8"}):
                    replay(timing=True)
                    _, measured = replay(timing=True)
                    candidate, current = replay(field_rows=True)
                if baseline["coupling"] != candidate["coupling"] or not baseline["active_field_rows"]:
                    raise ValueError("worker comparison requires the same coupling and active field rows")
                report = comparisons(candidate, baseline, (*COMMON, "active_field_rows"))
                receipt["batches"].append({"conditions": list(batch.sample_ids), "workers": [4, 8],
                    "baseline": previous, "candidate": current, "candidate_profile": measured,
                    "comparison": report})
                if not all(result["passed"] for result in report.values()):
                    raise ValueError("topology worker schedule changed the numerical action")
                continue

            baseline, baseline_cost = replay()
            repeat, repeat_cost = replay()
            repeat_check = comparisons(repeat, baseline)
            if not all(row["passed"] for row in repeat_check.values()):
                raise ValueError("incumbent matched-draw repeatability exceeded tolerance")
            floor = vector_delta(repeat["displacement"], baseline["displacement"])
            row = {"conditions": list(batch.sample_ids), "baseline_cost": baseline_cost,
                   "repeat_cost": repeat_cost, "repeat_check": repeat_check,
                   "adam_repeatability_floor": floor, "draws": []}
            receipt["batches"].append(row)
            scale = baseline["family_order"].index("multiscale_spectrum")
            sampled_rows = []
            for draw in range(4):
                sampled = baseline if draw == 0 else replay(draw=draw)[0]
                enumerated, cost = replay(draw=draw, mode="exhaustive")
                if sampled["coupling"] != enumerated["coupling"]:
                    raise ValueError("sampled and exhaustive action coupling differs")
                if draw == 0:
                    scalar, scalar_cost = replay(mode="exhaustive", scalar=True)
                    if scalar["coupling"] != enumerated["coupling"]:
                        raise ValueError("direct enumerator coupling differs")
                    parity = comparisons(enumerated, scalar)
                    row.update(enumerator_parity=parity, scalar_reference_cost=scalar_cost,
                               complete_scale_value=float(enumerated["family_values"][scale]))
                    atomic_json(output / "receipt.json", receipt)
                    if not all(result["passed"] for result in parity.values()):
                        raise ValueError("vectorized estimator differs from scalar enumeration")
                    full_row = enumerated["family_rows"][scale]
                    exhaustive_means.append(full_row)
                sampled_row = sampled["family_rows"][scale]
                sampled_rows.append(sampled_row)
                row["draws"].append({"draw": draw, "coupling": sampled["coupling"], "cost": cost,
                    "scale_sampled_vs_full": vector_delta(sampled_row, enumerated["family_rows"][scale]),
                    "scale_full_vs_first_draw": vector_delta(enumerated["family_rows"][scale], full_row),
                    "conFIG": vector_delta(sampled["config_direction"], enumerated["config_direction"]),
                    "clipped": vector_delta(sampled["clipped"], enumerated["clipped"]),
                    "adam_displacement": vector_delta(sampled["displacement"], enumerated["displacement"])})
            sampled_rows = torch.stack(sampled_rows)
            row["scale_draw_rms_l2"] = float((sampled_rows - sampled_rows.mean(0)).square().sum(-1).mean().sqrt())
            row["scale_draw_norms_l2"] = [float(item.norm()) for item in sampled_rows]
            atomic_json(output / "receipt.json", receipt)
        if exhaustive_means:
            between = vector_delta(*exhaustive_means)
            receipt["between_condition_batches"] = between
            receipt["query_rms_to_between_batch_l2"] = mean(row["scale_draw_rms_l2"] for row in receipt["batches"]) / between["delta_l2"] if between["delta_l2"] else None
        if digest(args.checkpoint) != args.sha256:
            raise ValueError("active code changed protected rolling input")
        receipt["status"] = "completed"
    except BaseException as exc:
        receipt.update(status="failed", error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        if stream is not None:
            stream.close()
        if dataset is not None:
            dataset.close()
        receipt.update(end_unix=time(), wall_seconds=time() - started)
        atomic_json(output / "receipt.json", receipt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--epoch", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--phase", choices=("profile", "estimator", "shape_workers"), required=True)
    run(parser.parse_args())
