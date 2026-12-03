#!/usr/bin/env python3
"""Round 11 bindings for the unchanged cached VALIDATION100/J4 observers."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from copy import deepcopy
from pathlib import Path

import yaml

CODE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(CODE / "src"), str(CODE)]
from scripts.posttraining import assess_car_round8 as engine
from scripts.posttraining import assess_car_round9 as historical

checked, load, ref, write = engine.checked, engine.load, engine.ref, engine.write

from scripts.posttraining.car_round11_field_readout import write_member_readout


def validate_observer_binding(config, spec):
    """Reuse the old observer check while keeping R11 allowance distinct."""
    epsilon = config["optimization"]["multitask"]["fidelity_budget"]["relative_increase"]
    if epsilon not in (.03, .05):
        raise ValueError("R11 requires the declared 3% or 5% member-risk allowance")
    observer_config = deepcopy(config)
    observer_config["optimization"]["multitask"]["fidelity_budget"]["relative_increase"] = .1
    historical._validate_observer_binding(observer_config, spec)


def prepare(args):
    from phycoflow_reconstruction.training.run_store import load_project_checkpoint

    campaign = args.campaign.resolve(strict=True)
    result = load(args.training_result)
    matrix_path = checked(result["matrix"])
    if matrix_path.parent != campaign / "configs":
        raise ValueError("matrix must belong to this Round 11 campaign")
    matrix = load(matrix_path)
    arm, epoch = result["arm"], result["target_epoch"] if args.epoch is None else args.epoch
    declaration = matrix["arms"][arm]
    if (matrix.get("schema") != "car_round11_run_matrix_v1" or not matrix.get("test_locked")
            or result.get("schema") != "car_round11_training_result_v1"
            or result.get("target_reached") is not True or result.get("disposition") != "target_reached"
            or result.get("test_locked") is not True or result.get("prepared_config") != declaration["config"]
            or type(epoch) is not int or epoch not in matrix["checkpoint_ages"]
            or epoch > result["reporting_epoch"] or epoch > declaration["maximum_selected_age"]
            or matrix.get("steps_per_epoch") != 12 or matrix.get("validation_count") != 100
            or matrix.get("validation_members") != 4):
        raise ValueError("completed declared Round 11 endpoint and matched panel required")
    run = Path(result["run_dir"]).resolve(strict=True)
    if not run.is_relative_to(campaign / "runs/formal" / arm):
        raise ValueError("endpoint run does not belong to this arm")
    saved_path = checked(result["saved_config"])
    if saved_path != run / "resolved_config.yaml":
        raise ValueError("saved configuration is outside its endpoint run")
    saved = yaml.safe_load(saved_path.read_text())
    prepared = yaml.safe_load(checked(declaration["config"]).read_text())
    for config in (saved, prepared):
        config["runtime"].pop("device", None)
    if saved != prepared:
        raise ValueError("saved scientific configuration differs from prepared recipe")
    checkpoint = (args.checkpoint.resolve(strict=True) if args.checkpoint else
                  checked(result["checkpoint"]) if epoch == result["target_epoch"] else
                  (run / f"checkpoints/epoch_{epoch:03d}.pt").resolve(strict=True))
    if not checkpoint.is_relative_to(run / "checkpoints"):
        raise ValueError("checkpoint must be a retained endpoint of this run")
    state = load_project_checkpoint(checkpoint)
    old_attempt = historical._historical_attempt(campaign, declaration["shape"])
    old_plan, old_spec, panel, source = engine.context(old_attempt)
    validate_observer_binding(saved, old_spec)
    if (state["global_step"] != epoch * 12
            or state.get("source_hashes", {}).get("checkpoint") != old_spec["source_checkpoint"]["sha256"]
            or state.get("external_policy", {}).get("settings") != saved["optimization"]["multitask"]["external_policy"]):
        raise ValueError("checkpoint age, SOURCE or scientific policy differs")
    del state
    attempt = args.attempt.resolve()
    if not attempt.is_relative_to(campaign / "assessment"):
        raise ValueError("assessment attempt must belong to Round 11")
    attempt.mkdir(parents=True, exist_ok=False)
    preserved = attempt / "endpoint_checkpoint.pt"
    shutil.copyfile(checkpoint, preserved)
    original, frozen = ref(checkpoint), ref(preserved)
    if original["sha256"] != frozen["sha256"]:
        raise ValueError("checkpoint changed during preservation")
    identity = attempt / "endpoint_identity.json"
    write(identity, {"schema": "car_round11_endpoint_identity_v1", "arm": arm, "epoch": epoch,
                         "checkpoint": original, "training_result": ref(args.training_result)})
    spec = deepcopy(old_spec)
    spec.update(campaign_root=str(campaign), run_config=ref(saved_path), checkpoint=frozen,
                reporting_epoch=epoch)
    engine.validate_spec(spec)
    spec_path = attempt / "validation_spec.json"
    write(spec_path, spec)
    baseline = load(checked(old_plan["source_baseline"]))
    engine.verify_bank(checked(old_plan["source_selected"]), spec, panel, source, "selected")
    if (baseline.get("status") != "completed" or baseline.get("binding") != engine.baseline_binding(spec)
            or baseline.get("sample_ids") != panel["sample_ids"]
            or baseline.get("source_native") != spec["source_native_receipt"]):
        raise ValueError("cached SOURCE transforms do not match the admitted observers")
    # This is the existing observer engine's plan contract. Round identity is
    # separately explicit; no historical receipt or prediction is rewritten.
    write(attempt / "plan.json", {"schema": "car_round8_validation_endpoint_plan_v1",
        "campaign_round": 11, "arm": arm, "epoch": epoch, "training_result": ref(identity), "prepared": ref(matrix_path),
        "checkpoint": frozen, "original_training_checkpoint": original, "round11_training_result": ref(args.training_result),
        "spec": ref(spec_path), "source_baseline": old_plan["source_baseline"],
        "source_selected": old_plan["source_selected"], "members": 4, "split": "validation",
        "supports": ["native", "selected"], "sample_ids": panel["sample_ids"],
        "position_fit": old_plan["position_fit"], "test_locked": True,
        "policy": "One raw matched VALIDATION100/J4 bank per support; fixed common observers; TEST locked."})
    print(attempt / "plan.json", flush=True)


def generate(args):
    token = os.environ.get("CAR_ROUND11_LEASE_TOKEN")
    if not token or os.environ.get("CAR_ROUND8_LEASE_TOKEN"):
        raise ValueError("generation requires one Round 11 GPU lease")
    os.environ["CAR_ROUND8_LEASE_TOKEN"] = token
    try:
        engine.generate(args)
    finally:
        os.environ.pop("CAR_ROUND8_LEASE_TOKEN", None)


def recover_generation(args):
    """Retain completed support from a failed attempt using the qualified path."""
    token = os.environ.get("CAR_ROUND11_LEASE_TOKEN")
    if not token or os.environ.get("CAR_ROUND9_LEASE_TOKEN"):
        raise ValueError("generation recovery requires one Round 11 lease")
    os.environ["CAR_ROUND9_LEASE_TOKEN"] = token
    try:
        historical.recover_generation(args)
    finally:
        os.environ.pop("CAR_ROUND9_LEASE_TOKEN", None)


def _cpu_lease(args):
    token = os.environ.get("CAR_ROUND11_LEASE_TOKEN")
    if token and (not args.allow_enclosed_cpu or os.environ.get("CUDA_VISIBLE_DEVICES") != ""):
        raise ValueError("enclosed CPU work requires --allow-enclosed-cpu and hidden CUDA")
    return token


def _record_cpu_invocation(attempt, kind, token):
    with (attempt / f"round11_{kind}_invocations.jsonl").open("a") as stream:
        stream.write(json.dumps({"start_unix": time.time(), "lease_token": token,
                                 "cpu_inside_gpu_lease": bool(token)}, allow_nan=False) + "\n")


def _cpu_origin(attempt, kind, wrapper):
    if wrapper.exists():
        value = load(wrapper)
    else:
        path = attempt / f"round11_{kind}_invocations.jsonl"
        rows = [json.loads(row) for row in path.read_text().splitlines() if row.strip()] if path.exists() else []
        value = rows[-1] if rows else {}
    return value.get("lease_token"), value.get("cpu_inside_gpu_lease")


def score(args):
    token = _cpu_lease(args)
    plan, spec, panel, source = engine.context(args.attempt)
    observers = historical._source_observers(Path(spec["campaign_root"]))
    if not (args.attempt / "assessment_result.json").exists():
        _record_cpu_invocation(args.attempt, "score", token)
        engine.score(argparse.Namespace(attempt=args.attempt, threads=args.threads,
            position_source_readout=observers["position"], relation_source_readout=observers["relation"],
            direct_source_companion=observers["direct"]))
    result = historical._scored_result(args.attempt, plan, spec, panel, source, observers)
    field_readout = write_member_readout(args.attempt, spec, assessment_path=checked(result["assessment"]))
    wrapper = args.attempt / "round11_assessment.json"
    token, inside_lease = _cpu_origin(args.attempt, "score", wrapper)
    historical._write_or_verify(wrapper, {
        "schema": "car_round11_validation_assessment_v1", "status": "completed", "arm": plan["arm"], "epoch": plan["epoch"],
        "assessment": ref(args.attempt / "assessment_result.json"), "field": field_readout, "legacy_10percent_field_summary": result["member_mse_summary"],
        "state_and_ph": result["assessment"], "scale": result["scale_summary"], "location": result["position_readout"],
        "relations": result["relation_context"], "sample_ids": panel["sample_ids"], "split": "validation", "members": 4,
        "additional_inference": False, "test_locked": True, "cpu_inside_gpu_lease": inside_lease, "lease_token": token,
        "cpu_seconds": result.get("cpu_seconds"), "wall_seconds": result.get("wall_seconds")})
    print(args.attempt / "round11_assessment.json", flush=True)


def tasks(args):
    token = _cpu_lease(args)
    plan, spec, _panel, _source = engine.context(args.attempt)
    if plan.get("campaign_round") != 11 or plan["epoch"] not in (100, 300, 500, 1000):
        raise ValueError("tasks require an admitted Round 11 nomination/endpoint age")
    generation = load(args.attempt / "generation_result.json")
    native = checked(generation["banks"]["native"])
    release = args.attempt / "round11_task_release.json"
    if not release.exists():
        write(release, {"schema": "car_round7_task_release_v1", "status": "sealed",
            "child_checkpoint_sha256": plan["checkpoint"]["sha256"],
            "child_native_receipt_sha256": ref(native)["sha256"], "split": "validation",
            "reason": "Round 11 workplan authorizes cached unoptimized tasks for nomination."})
    if not (args.attempt / "task_result.json").exists():
        _record_cpu_invocation(args.attempt, "tasks", token)
        engine.tasks(argparse.Namespace(attempt=args.attempt, decision=release, threads=args.threads))
    result = load(args.attempt / "task_result.json")
    if (result.get("status") != "completed" or result.get("plan") != ref(args.attempt / "plan.json")
            or result.get("native_bank") != generation["banks"]["native"]):
        raise ValueError("task outputs differ from the cached matched endpoint")
    wrapper = args.attempt / "round11_tasks.json"
    token, inside_lease = _cpu_origin(args.attempt, "tasks", wrapper)
    historical._write_or_verify(wrapper, {"schema": "car_round11_validation_tasks_v1",
        "status": "completed", "arm": plan["arm"], "epoch": plan["epoch"], "tasks": result["tasks"],
        "source_native": spec["source_native_receipt"], "child_native": result["native_bank"],
        "split": "validation", "members": 4, "additional_inference": False, "test_locked": True,
        "cpu_inside_gpu_lease": inside_lease, "lease_token": token,
        "cpu_seconds": result.get("cpu_seconds"), "wall_seconds": result.get("wall_seconds")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--campaign", type=Path, required=True)
    prep.add_argument("--training-result", type=Path, required=True)
    prep.add_argument("--attempt", type=Path, required=True)
    prep.add_argument("--epoch", type=int)
    prep.add_argument("--checkpoint", type=Path)
    generation = sub.add_parser("generate")
    generation.add_argument("--attempt", type=Path, required=True)
    generation.add_argument("--device", required=True)
    recovery = sub.add_parser("recover-generation")
    recovery.add_argument("--attempt", type=Path, required=True)
    recovery.add_argument("--recovery-attempt", type=Path, required=True)
    recovery.add_argument("--device", required=True)
    for name in ("score", "tasks"):
        command = sub.add_parser(name)
        command.add_argument("--attempt", type=Path, required=True)
        command.add_argument("--threads", type=int, default=2)
        command.add_argument("--allow-enclosed-cpu", action="store_true")
    args = parser.parse_args()
    {"prepare": prepare, "generate": generate, "recover-generation": recover_generation,
     "score": score, "tasks": tasks}[args.command](args)


if __name__ == "__main__":
    main()
