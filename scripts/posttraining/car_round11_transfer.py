#!/usr/bin/env python3
"""Bind one selected R11 endpoint to the existing complete TRAIN800/J4 engine."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from copy import deepcopy
from pathlib import Path

CODE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(CODE / "src"), str(CODE)]
from phycoflow_reconstruction.evaluation.adaptive_campaign import atomic_json
from scripts.posttraining import car_round10_transfer as engine
from scripts.posttraining.assess_car_round11 import validate_observer_binding
from scripts.posttraining.car_round11_field_readout import write_member_readout
from scripts.posttraining.prepare_car_round10 import check, ref
from scripts.posttraining.prepare_car_round11 import campaign_path


def prepare(args):
    import yaml

    from phycoflow_reconstruction.training.run_store import load_project_checkpoint
    campaign = campaign_path(args.campaign)
    selection = json.loads((campaign / "operations/selected_continuation.json").read_text())
    result = json.loads(args.training_result.read_text())
    if (result.get("schema") != "car_round11_training_result_v1" or result.get("target_reached") is not True
            or result.get("arm") != selection["selected_arm"] or result.get("test_locked") is not True
            or result["target_epoch"] not in (300, 500, 1000)):
        raise ValueError("one selected completed R11 terminal endpoint required")
    epoch = result["target_epoch"]
    run = Path(result["run_dir"]).resolve(strict=True)
    if str(run) != selection["run_dir"] or not run.is_relative_to(campaign / "runs/formal"):
        raise ValueError("selected terminal run differs")
    checkpoint = check(result["checkpoint"])
    cfg_path = check(result["saved_config"])
    config = yaml.safe_load(cfg_path.read_text())
    template = engine.historical._historical_attempt(campaign, "BaseShape")
    old_plan, old_spec, _, _ = engine.historical.previous.context(template)
    validate_observer_binding(config, old_spec)
    state = load_project_checkpoint(checkpoint)
    if state["global_step"] != epoch*12 or state["source_hashes"]["checkpoint"] != old_spec["source_checkpoint"]["sha256"]:
        raise ValueError("terminal age or SOURCE differs")
    del state
    attempt = args.attempt.resolve()
    if not attempt.is_relative_to(campaign / "assessment"):
        raise ValueError("transfer attempt must belong to R11 assessment")
    attempt.mkdir(parents=True, exist_ok=False)
    preserved = attempt / "endpoint_checkpoint.pt"
    shutil.copyfile(checkpoint, preserved)
    if ref(checkpoint)["sha256"] != ref(preserved)["sha256"]:
        raise ValueError("checkpoint changed while preserving the endpoint")
    inputs = json.loads((campaign / "sources/inherited_inputs.json").read_text())
    baseline_path = check(inputs["historical_banks"]["SOURCE_TRAIN800_J4"])
    baseline = json.loads(baseline_path.read_text())
    spec = deepcopy(old_spec)
    spec.update(split="train", campaign_root=str(campaign), panel=inputs["train_complete_panel"],
        source_native_receipt=baseline["source_native"], run_config=ref(cfg_path), checkpoint=ref(preserved), reporting_epoch=epoch)
    panel, source = engine.engine.validate_spec(spec)
    if baseline["binding"] != engine.engine.baseline_binding(spec) or baseline["sample_ids"] != panel["sample_ids"]:
        raise ValueError("cached TRAIN SOURCE observer identity differs")
    engine.engine.verify_bank(check(baseline["source_selected"]), spec, panel, source, "selected")
    spec_path = attempt / "train_spec.json"
    engine.write(spec_path, spec)
    # The unchanged R10 engine reads its legacy envelope; campaign identity is explicit.
    engine.write(attempt / "plan.json", {"schema": "car_round10_transfer_plan_v1", "campaign_round": 11,
        "label": result["arm"], "epoch": epoch, "spec": ref(spec_path), "checkpoint": ref(preserved),
        "training_result": ref(args.training_result), "source_baseline": ref(baseline_path),
        "source_selected": baseline["source_selected"], "position_fit": old_plan["position_fit"],
        "members": 4, "split": "train", "sample_ids": panel["sample_ids"],
        "interpretation": "Single selected terminal fitting/held-out comparison, exact original TRAIN800/J4/T256 law; distinct from startup J2.", "test_locked": True})


def generate(args):
    token = os.environ.get("CAR_ROUND11_LEASE_TOKEN")
    if not token or os.environ.get("CAR_ROUND10_LEASE_TOKEN"):
        raise ValueError("one inclusive R11 generation lease required")
    if json.loads((args.attempt / "plan.json").read_text()).get("campaign_round") != 11:
        raise ValueError("R11-owned transfer plan required")
    os.environ["CAR_ROUND10_LEASE_TOKEN"] = token
    try:
        engine.generate(args)
    finally:
        os.environ.pop("CAR_ROUND10_LEASE_TOKEN", None)


def score(args):
    if os.environ.get("CAR_ROUND11_LEASE_TOKEN"):
        raise ValueError("release GPU before the CPU transfer scorer")
    plan, spec, _, _ = engine.context(args.attempt)
    if plan.get("campaign_round") != 11:
        raise ValueError("R11-owned transfer plan required")
    result_path = args.attempt / "transfer_result.json"
    if not result_path.is_file():
        engine.score(args)
    else:
        prior = json.loads(result_path.read_text())
        if prior.get("status") != "completed" or prior.get("plan") != ref(args.attempt / "plan.json"):
            raise ValueError("cached terminal transfer does not bind the selected plan")
    readout = write_member_readout(args.attempt, spec, assessment_path=args.attempt / "result/assessment.json")
    atomic_json(args.attempt / "round11_transfer.json", {"schema": "car_round11_transfer_result_v1",
        "status": "completed", "label": plan["label"], "epoch": plan["epoch"], "field": readout,
        "legacy_engine_result": ref(args.attempt / "transfer_result.json"), "test_locked": True})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--campaign", type=Path, required=True)
    prep.add_argument("--training-result", type=Path, required=True)
    prep.add_argument("--attempt", type=Path, required=True)
    for name in ("generate", "score"):
        child = sub.add_parser(name)
        child.add_argument("--attempt", type=Path, required=True)
        child.add_argument("--device", required=True) if name == "generate" else child.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    {"prepare": prepare, "generate": generate, "score": score}[args.command](args)


if __name__ == "__main__":
    main()
