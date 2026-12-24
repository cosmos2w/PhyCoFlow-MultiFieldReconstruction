#!/usr/bin/env python3
"""Admit R11 extension assessments; reuse the unchanged qualified score engines."""
from __future__ import annotations

import argparse
import shutil
import sys
from copy import deepcopy
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from car_round11_extension import (
    ARM,
    bootstrap,
    checked,
    load,
    reference,
    validate_endpoint,
    validate_extension,
)


def admission(args, *, terminal=False):
    contract = validate_extension(args.campaign, args.authorization)
    if reference(__file__) != contract["operational_code"][Path(__file__).name]:
        raise ValueError("use the exact authorized assessment adapter")
    result = load(args.training_result)
    epoch = result.get("target_epoch")
    validate_endpoint(contract, result, epoch)
    if terminal and epoch != 1500:
        raise ValueError("the extension terminal TRAIN800/J4 bank belongs only to epoch 1500")
    bootstrap(contract)
    return contract, result


def prepare(args):
    admission(args)
    from scripts.posttraining import assess_car_round11 as frozen
    frozen.prepare(argparse.Namespace(campaign=args.campaign, training_result=args.training_result,
        attempt=args.attempt, epoch=None, checkpoint=None))


def tasks(args):
    # The frozen task release is age-enumerated. Its underlying engine and all
    # observables stay unchanged; only this explicit operational admission is new.
    contract = validate_extension(args.campaign, args.authorization)
    if reference(__file__) != contract["operational_code"][Path(__file__).name]:
        raise ValueError("use the exact authorized task adapter")
    bootstrap(contract)
    from scripts.posttraining import assess_car_round11 as frozen
    token = frozen._cpu_lease(args)
    plan, spec, _, _ = frozen.engine.context(args.attempt)
    if plan.get("campaign_round") != 11:
        raise ValueError("extension tasks require the matched R11 plan")
    result = load(checked(plan["round11_training_result"]))
    validate_endpoint(contract, result, plan["epoch"])
    generation = frozen.load(args.attempt / "generation_result.json")
    native = frozen.checked(generation["banks"]["native"])
    release = args.attempt / "round11_task_release.json"
    if not release.exists():
        frozen.write(release, {"schema": "car_round7_task_release_v1", "status": "sealed",
            "child_checkpoint_sha256": plan["checkpoint"]["sha256"],
            "child_native_receipt_sha256": reference(native)["sha256"], "split": "validation",
            "reason": "Explicit R11 extension authorizes cached unoptimized tasks at epochs 1250 and 1500."})
    if not (args.attempt / "task_result.json").exists():
        frozen._record_cpu_invocation(args.attempt, "tasks", token)
        frozen.engine.tasks(argparse.Namespace(attempt=args.attempt, decision=release, threads=args.threads))
    result = frozen.load(args.attempt / "task_result.json")
    if (result.get("status") != "completed" or result.get("plan") != reference(args.attempt / "plan.json")
            or result.get("native_bank") != generation["banks"]["native"]):
        raise ValueError("task output differs from the matched cached extension endpoint")
    wrapper = args.attempt / "round11_tasks.json"
    token, inside = frozen._cpu_origin(args.attempt, "tasks", wrapper)
    frozen.historical._write_or_verify(wrapper, {"schema": "car_round11_validation_tasks_v1",
        "status": "completed", "arm": plan["arm"], "epoch": plan["epoch"], "tasks": result["tasks"],
        "source_native": spec["source_native_receipt"], "child_native": result["native_bank"],
        "split": "validation", "members": 4, "additional_inference": False, "test_locked": True,
        "cpu_inside_gpu_lease": inside, "lease_token": token,
        "cpu_seconds": result.get("cpu_seconds"), "wall_seconds": result.get("wall_seconds")})


def prepare_transfer(args):
    contract, result = admission(args, terminal=True)
    import yaml

    from phycoflow_reconstruction.training.run_store import load_project_checkpoint
    from scripts.posttraining import car_round11_transfer as frozen
    campaign = frozen.campaign_path(args.campaign)
    checkpoint = checked(result["checkpoint"])
    config_path = checked(result["saved_config"])
    config = yaml.safe_load(config_path.read_text())
    template = frozen.engine.historical._historical_attempt(campaign, "BaseShape")
    old_plan, old_spec, _, _ = frozen.engine.historical.previous.context(template)
    frozen.validate_observer_binding(config, old_spec)
    state = load_project_checkpoint(checkpoint)
    if (state["global_step"] != 18000
            or state["source_hashes"]["checkpoint"] != old_spec["source_checkpoint"]["sha256"]):
        raise ValueError("terminal extension checkpoint age or SOURCE differs")
    del state
    attempt = args.attempt.resolve()
    if not attempt.is_relative_to(campaign / "assessment"):
        raise ValueError("terminal extension transfer must remain campaign-owned")
    attempt.mkdir(parents=True, exist_ok=False)
    preserved = attempt / "endpoint_checkpoint.pt"
    shutil.copyfile(checkpoint, preserved)
    if reference(preserved)["sha256"] != result["checkpoint"]["sha256"]:
        raise ValueError("terminal checkpoint changed while preserving its assessment copy")
    inputs = load(campaign / "sources/inherited_inputs.json")
    baseline_path = checked(inputs["historical_banks"]["SOURCE_TRAIN800_J4"])
    baseline = load(baseline_path)
    spec = deepcopy(old_spec)
    spec.update(split="train", campaign_root=str(campaign), panel=inputs["train_complete_panel"],
        source_native_receipt=baseline["source_native"], run_config=reference(config_path),
        checkpoint=reference(preserved), reporting_epoch=1500)
    panel, source = frozen.engine.engine.validate_spec(spec)
    if (baseline["binding"] != frozen.engine.engine.baseline_binding(spec)
            or baseline["sample_ids"] != panel["sample_ids"]):
        raise ValueError("cached TRAIN SOURCE observer identity differs")
    frozen.engine.engine.verify_bank(checked(baseline["source_selected"]), spec, panel, source, "selected")
    spec_path = attempt / "train_spec.json"
    frozen.engine.write(spec_path, spec)
    frozen.engine.write(attempt / "plan.json", {"schema": "car_round10_transfer_plan_v1", "campaign_round": 11,
        "label": ARM, "epoch": 1500, "spec": reference(spec_path), "checkpoint": reference(preserved),
        "training_result": reference(args.training_result), "extension_authorization": contract["authorization"],
        "source_baseline": reference(baseline_path), "source_selected": baseline["source_selected"],
        "position_fit": old_plan["position_fit"], "members": 4, "split": "train", "sample_ids": panel["sample_ids"],
        "interpretation": "Authorized terminal epoch-1500 fitting/held-out comparison on the exact original TRAIN800/J4/T256 law; distinct from startup J2.",
        "test_locked": True})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "prepare-transfer", "tasks"):
        command = sub.add_parser(name)
        for flag in ("campaign", "authorization", "attempt"):
            command.add_argument("--" + flag, type=Path, required=True)
        if name != "tasks":
            command.add_argument("--training-result", type=Path, required=True)
        else:
            command.add_argument("--threads", type=int, default=2)
            command.add_argument("--allow-enclosed-cpu", action="store_true")
    args = parser.parse_args()
    {"prepare": prepare, "prepare-transfer": prepare_transfer, "tasks": tasks}[args.command](args)


if __name__ == "__main__":
    main()
