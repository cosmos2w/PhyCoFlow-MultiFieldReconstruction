#!/usr/bin/env python3
"""Qualify actual SOURCE J1 active-field factored or joint VJP actions."""
from __future__ import annotations

import argparse
import os
import sys
import time
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

CODE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(CODE / "src"), str(CODE)]
from phycoflow_reconstruction.evaluation.adaptive_campaign import atomic_json, digest
from scripts.posttraining.prepare_car_round12_senseiver import EXPECTED_SOURCE


def run(args):
    process_started = time.time()
    import torch
    import yaml

    from phycoflow_reconstruction.coherence import build_enabled_families
    from phycoflow_reconstruction.data.training_batches import build_training_batch_source
    from phycoflow_reconstruction.training.post_training import prepare_post_training_cuda_workspace
    from phycoflow_reconstruction.training.retention import post_training_mode
    from phycoflow_reconstruction.training.scalable_fitting import _digest
    from phycoflow_reconstruction.training.source import (
        load_source_model,
        set_trainable_scope,
        source_hashes,
    )
    from scripts.qualification import car_round11_action as action

    if not os.environ.get("CAR_ROUND12_LEASE_TOKEN"):
        raise ValueError("Round 12 preparation lease required")
    run = args.run.resolve(strict=True)
    config_path = run / "resolved_config.yaml"
    cfg = yaml.safe_load(config_path.read_text())
    aggregation = cfg["optimization"]["multitask"]["coherence_aggregation"]
    if (cfg["model"]["name"] != "senseiver" or source_hashes(cfg)["checkpoint"] != EXPECTED_SOURCE
            or aggregation.get("method") != "torchjd_config"
            or aggregation.get("family_vjp") != args.executor
            or aggregation.get("vjp_chunk_size") != 2):
        raise ValueError("actual Senseiver SOURCE configuration required")
    cfg["runtime"]["device"] = args.device
    prepare_post_training_cuda_workspace(cfg)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.set_num_threads(4)
    device = torch.device(args.device)
    state_path = run / "checkpoints/epoch_000.pt"
    state = torch.load(state_path, map_location="cpu", weights_only=False)
    if state["global_step"] != 0 or state["scalable_runtime"]["calibration"].get("version") != "internal_prefit_state_v1":
        raise ValueError("SOURCE epoch zero with frozen own prefit required")
    # This is an explicitly isolated initial policy state, not a continuation.
    state = deepcopy(state)
    state["external_policy"]["multipliers"] = [.2] * len(state["external_policy"]["reference"]["field_names"])
    args.output.mkdir(parents=True, exist_ok=False)
    receipt = {"schema": "car_round12_senseiver_actual_action_v1", "status": "running",
        "source_checkpoint_sha256": EXPECTED_SOURCE, "checkpoint": {"path": str(state_path), "sha256": digest(state_path)},
        "config": {"path": str(config_path), "sha256": digest(config_path)},
        "test_locked": True, "device": args.device, "start_unix": process_started,
        "hardware": torch.cuda.get_device_name(device), "lease_token": os.environ["CAR_ROUND12_LEASE_TOKEN"],
        "executor": args.executor,
        "strict_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cublas_workspace": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "occupied_gpu_seconds": "see enclosing lease completion receipt",
        "tolerances_declared_before_action": {"atol": 2e-7, "rtol": 2e-5},
        "policy_state": "isolated SOURCE epoch-zero PI multipliers set to 0.2 per field; no run state modified",
        "actions": []}
    atomic_json(args.output / "action_contract.json", receipt)
    dataset = source = None
    original_boundary = action.CapturedBoundary
    boundaries = []

    class CapturedBoundary(original_boundary):
        def __init__(self):
            super().__init__()
            boundaries.append(self)

    action.CapturedBoundary = CapturedBoundary
    try:
        model, dataset, _metadata = load_source_model(cfg, device)
        post_training_mode(model, cfg)
        names = set_trainable_scope(model, cfg["trainable"])
        import json
        if list(names) != json.loads((run / "artifacts/trainable_parameters.json").read_text())["names"]:
            raise ValueError("actual trainable parameter order differs from the qualification run")
        core_path = run / "artifacts/scalable_coherence.pt"
        core = torch.load(core_path, map_location="cpu", weights_only=True)
        settings = cfg["coherence"]["scalable_anchored_coherence"]
        panel_path = Path(settings["common_core"]["source_panel_path"])
        if digest(panel_path) != settings["common_core"]["source_panel_sha256"]:
            raise ValueError("prepared source panel changed")
        panel = torch.load(panel_path, map_location="cpu", weights_only=True)
        if (panel["members_count"] != 1 or panel["source_weight_view"] != "live"
                or panel["parameter_buffer_sha256"] != _digest(model.state_dict())
                or panel["provenance"]["source_checkpoint_sha256"] != EXPECTED_SOURCE
                or _digest(state["model"]) != _digest(model.state_dict())):
            raise ValueError("actual source model, source panel and epoch-zero state differ")
        families = build_enabled_families(cfg["coherence"], dataset.data_spec, dataset.normalizer)
        for name, family in families.items():
            declaration = cfg["coherence"]["frozen_family_artifacts"][name]
            if digest(Path(declaration["path"])) != declaration["sha256"]:
                raise ValueError("frozen family artifact changed")
            family.load_state_artifact(torch.load(declaration["path"], map_location="cpu", weights_only=True))
            families[name] = family.to(device)
        runtime = action.production_runtime(cfg, model, dataset, SimpleNamespace(artifacts=core, families=families))
        source = build_training_batch_source(dataset, [panel["sample_indices"][:64]], cfg,
            query_points=4096, device=device, start_step=0)
        batch = next(iter(source))
        if list(batch.sample_ids) != panel["sample_ids"][:64]:
            raise ValueError("matched actual TRAIN conditions differ")
        keys = ("family_values", "score_components", "risk", "endpoint_cotangents", "selected_endpoints",
            "complement_endpoints", "family_rows", "config_direction", "field_row", "composed", "clipped",
            "displacement", "model", "optimizer", "next_pi", "cpu_rng", "cuda_rng", "sampler_state")
        baseline = None
        methods = [("Factored_Repeat1", "factored"), ("Factored_Repeat2", "factored")]
        if args.executor == "joint_selected_family_field":
            methods.append(("Joint_Selected_Family_Field_VJP", "joint_selected_family_field"))
        for label, method in methods:
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            action_start = time.time()
            payload = action.make_action(cfg, model, dataset, runtime, batch, state, state["family_scales"], method)
            torch.cuda.synchronize(device)
            action_seconds = time.time() - action_start
            boundary = boundaries.pop()
            payload["complement_endpoints"] = action.cpu_tree([leaf for _, leaf in boundary.complement])
            payload["cpu_rng"] = torch.get_rng_state().clone()
            payload["cuda_rng"] = torch.cuda.get_rng_state(device).cpu().clone()
            sampler = runtime.state_dict()
            for timer in ("policy_seconds", "occupied_seconds", "sampler_seconds"):
                sampler.pop(timer, None)
            payload["sampler_state"] = action.cpu_tree(sampler)
            if (len(payload["selected_endpoints"]) != 1 or len(payload["complement_endpoints"]) != 1
                    or not torch.count_nonzero(payload["field_row"])):
                raise ValueError("J1 action did not exercise a nonzero active field row")
            torch.cuda.synchronize(device)
            peak_allocated = torch.cuda.max_memory_allocated(device)
            peak_reserved = torch.cuda.max_memory_reserved(device)
            torch.save(payload, args.output / f"{label}.pt")
            entry = {"label": label, "seconds_instrumented_device_synchronized": action_seconds,
                "seconds_instrumented_with_snapshot_and_serialization": time.time() - action_start,
                "timing_scope": "qualification instrumentation; not production speed",
                "peak_allocated_bytes": peak_allocated,
                "peak_reserved_bytes": peak_reserved, "coupling": payload["coupling"]}
            if baseline is None:
                baseline = payload
            else:
                if payload["coupling"] != baseline["coupling"] or payload["family_order"] != baseline["family_order"]:
                    raise ValueError("factored and joint action inputs differ")
                comparisons = {key: action.compare_tree(payload[key], baseline[key], key) for key in keys}
                entry["comparisons"] = comparisons
                entry["passed"] = all(value["passed"] for group in comparisons.values() for value in group.values())
                entry["per_family_rows"] = {name: action.tensor_comparison(payload["family_rows"][i],
                    baseline["family_rows"][i]) for i, name in enumerate(payload["family_order"])}
                if not entry["passed"]:
                    receipt["actions"].append(entry)
                    raise ValueError(f"{label} failed the declared action tolerance")
            receipt["actions"].append(entry)
            atomic_json(args.output / "receipt.json", receipt)
            del payload, boundary
        if source_hashes(cfg)["checkpoint"] != EXPECTED_SOURCE or digest(state_path) != receipt["checkpoint"]["sha256"]:
            raise ValueError("protected SOURCE or qualification checkpoint changed")
        scope = ("isolated active PI state, actual pretrained J1 B64; canonical incumbent factored repeats; "
                 "no joint-executor qualification or speed claim" if args.executor == "factored" else
                 "isolated active PI state, actual pretrained J1 B64; action parity only")
        receipt.update(status="completed", qualified=True, scope=scope)
    except BaseException as exc:
        receipt.update(status="failed", qualified=False, error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        action.CapturedBoundary = original_boundary
        if source is not None:
            source.close()
        if dataset is not None:
            dataset.close()
        receipt.update(end_unix=time.time(), wall_seconds=time.time() - process_started)
        atomic_json(args.output / "receipt.json", receipt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--executor", choices=("factored", "joint_selected_family_field"),
                        default="joint_selected_family_field")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
