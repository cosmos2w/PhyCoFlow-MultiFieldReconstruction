#!/usr/bin/env python3
"""Bind Round 9 endpoints to the existing matched J4 assessment machinery.

Preparation is CPU-only. Generation uses one native and one selected bank in a
Round 9 lease. Cached CPU scoring reuses the frozen SOURCE transforms. The two
unchanged age-100 controls are linked directly to their completed Round 8 banks.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from copy import deepcopy
from pathlib import Path

import yaml

CODE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(CODE / "src"), str(CODE)]

from scripts.posttraining import assess_car_round8 as previous
from scripts.posttraining.run_car_round9 import ARMS, matrix_path_for_arm

checked, load, ref, write = previous.checked, previous.load, previous.ref, previous.write


def _round8(campaign):
    campaign = Path(campaign).resolve(strict=True)
    return campaign.parent.parent / "round_8" if campaign.parent.name == "_payloads" else campaign.parent / "round_8"


def _attempt(campaign, destination):
    campaign = Path(campaign).resolve(strict=True)
    destination = Path(destination).resolve()
    if campaign / "assessment" not in destination.parents:
        raise ValueError("attempt must be a new directory inside the Round 9 assessment tree")
    destination.mkdir(parents=True, exist_ok=False)
    return destination


def _historical_attempt(campaign, shape):
    return _round8(campaign) / f"assessment/MemberMSE_{shape}_Epoch100_v1"


def _source_observers(campaign):
    assessment = _round8(campaign) / "assessment"
    return {
        "position": assessment / "SpatialShape_Common_VALIDATION100_v1/readout.json",
        "relation": assessment / "Support_State_Rho_VALIDATION100_v1/result/readout.json",
        "direct": assessment / "State_Scale_Direct_VALIDATION100_v1/source_companion.json",
    }


def _matrix(campaign, arm, requested=None):
    if arm not in ARMS:
        raise ValueError("declared Round 9 arm and matched VALIDATION100/J4 matrix required")
    path = matrix_path_for_arm(Path(campaign).resolve(strict=True), arm, requested)
    matrix = load(path)
    if (matrix.get("schema") != "car_round9_run_matrix_v1" or matrix.get("test_locked") is not True
            or matrix.get("validation_count") != 100 or matrix.get("validation_members") != 4
            or arm not in ARMS or arm not in matrix.get("arms", {})):
        raise ValueError("declared Round 9 arm and matched VALIDATION100/J4 matrix required")
    return path, matrix, matrix["arms"][arm]


def _validate_observer_binding(config, spec):
    budget = config["optimization"]["multitask"]["fidelity_budget"]
    scalable = config["coherence"]["scalable_anchored_coherence"]
    if (budget.get("metric") != "physical_member_mse_model_units"
            or budget.get("relative_increase") != 0.1 or budget.get("absolute_allowance", 0) != 0
            or budget.get("reference_artifact") != spec["training_law_reference"]
            or scalable["common_prefit"] != spec["prefit"]
            or scalable["adaptive"]["bank_artifact"] != spec["expanded_bank"]
            or scalable["common_core"]["sha256"] != spec["core"]["sha256"]
            or config["dataset"]["field_units"] != spec["field_units"]):
        raise ValueError("run configuration differs from the frozen SOURCE/observer contract")
    for name in ("training_law_reference", "prefit", "expanded_bank", "core"):
        checked(spec[name])


def prepare(args):
    """Preserve a real endpoint before the run's rolling checkpoint can change."""
    from phycoflow_reconstruction.training.run_store import load_project_checkpoint

    campaign = args.campaign.resolve(strict=True)
    result = load(args.training_result)
    arm = result.get("arm")
    matrix_path, matrix, declaration = _matrix(campaign, arm, checked(result["matrix"]))
    if (result.get("schema") != "car_round9_training_result_v1" or result.get("test_locked") is not True
            or result.get("disposition") != "target_reached" or result.get("target_reached") is not True
            or result.get("prepared_config") != declaration["config"]
            or result.get("matrix") != ref(matrix_path)):
        raise ValueError("completed, prepared Round 9 training endpoint required")
    epoch = result["target_epoch"] if args.epoch is None else args.epoch
    if (type(epoch) is not int or epoch not in matrix["checkpoint_ages"]
            or epoch > result["reporting_epoch"] or epoch > declaration["final_age"]
            or epoch < declaration["initial_age"]):
        raise ValueError("an achieved declared cumulative-age checkpoint is required")
    if epoch == 100 and arm.startswith("StaticBudget_"):
        raise ValueError("use reuse-control for the unchanged historical age-100 bank")
    run = Path(result["run_dir"]).resolve(strict=True)
    if campaign / "runs" not in run.parents:
        raise ValueError("Round 9 endpoints must use a campaign-owned run")
    saved_config, prepared_config = checked(result["saved_config"]), checked(declaration["config"])
    if saved_config != (run / "resolved_config.yaml").resolve(strict=True):
        raise ValueError("saved configuration does not belong to the endpoint run")
    saved, prepared = yaml.safe_load(saved_config.read_text()), yaml.safe_load(prepared_config.read_text())
    saved["runtime"].pop("device", None)
    prepared["runtime"].pop("device", None)
    if saved != prepared:
        raise ValueError("saved scientific configuration differs from the prepared arm")
    milestone = (run / f"checkpoints/epoch_{epoch:03d}.pt").resolve()
    rolling_snapshot = (run / f"checkpoints/round9_epoch_{epoch:03d}_rolling.pt").resolve()
    if args.checkpoint is not None:
        checkpoint = args.checkpoint.resolve(strict=True)
        if checkpoint not in {milestone, rolling_snapshot}:
            raise ValueError("explicit checkpoint must be the run's immutable epoch milestone or rolling snapshot")
        if epoch == result["target_epoch"] and ref(checkpoint)["sha256"] != result["checkpoint"]["sha256"]:
            raise ValueError("explicit checkpoint differs from the bound target endpoint")
    elif epoch == result["target_epoch"]:
        checkpoint = checked(result["checkpoint"])
        choices = {(run / "checkpoints/last.pt").resolve(), milestone, rolling_snapshot}
        if checkpoint not in choices:
            raise ValueError("bound checkpoint is not the completed run's retained endpoint")
    else:
        checkpoint = (rolling_snapshot if rolling_snapshot.is_file() else milestone).resolve(strict=True)
    old_attempt = _historical_attempt(campaign, declaration["shape"])
    old_plan, old_spec, panel, source = previous.context(old_attempt)
    _validate_observer_binding(saved, old_spec)
    checkpoint_state = load_project_checkpoint(checkpoint)
    if (checkpoint_state.get("global_step") != epoch * matrix["steps_per_epoch"]
            or checkpoint_state.get("source_hashes", {}).get("checkpoint") != old_spec["source_checkpoint"]["sha256"]
            or checkpoint_state.get("external_policy", {}).get("settings")
            != saved["optimization"]["multitask"]["external_policy"]):
        raise ValueError("checkpoint age, SOURCE identity, or fidelity policy differs from the requested endpoint")
    del checkpoint_state
    if len(panel["sample_ids"]) != 100 or old_spec["split"] != "validation":
        raise ValueError("the matched VALIDATION100 panel is required")
    attempt = _attempt(campaign, args.attempt)
    preserved = attempt / "endpoint_checkpoint.pt"
    with checkpoint.open("rb") as source_file, preserved.open("xb") as target:
        shutil.copyfileobj(source_file, target)
    original, frozen = ref(checkpoint), ref(preserved)
    if original["sha256"] != frozen["sha256"]:
        raise ValueError("checkpoint changed during endpoint preservation")
    identity_path = attempt / "endpoint_identity.json"
    write(identity_path, {"schema": "car_round9_endpoint_identity_v1", "arm": arm, "epoch": epoch,
                          "checkpoint": original, "training_result": ref(args.training_result)})
    spec = deepcopy(old_spec)
    spec.update(campaign_root=str(campaign), run_config=ref(saved_config), checkpoint=frozen,
                reporting_epoch=epoch)
    spec_path = attempt / "validation_spec.json"
    previous.validate_spec(spec)
    write(spec_path, spec)
    baseline = load(checked(old_plan["source_baseline"]))
    selected = checked(old_plan["source_selected"])
    previous.verify_bank(selected, spec, panel, source, "selected")
    if (baseline.get("status") != "completed" or baseline.get("binding") != previous.baseline_binding(spec)
            or baseline.get("sample_ids") != panel["sample_ids"]
            or baseline.get("source_native") != spec["source_native_receipt"]):
        raise ValueError("cached SOURCE transforms differ from the frozen endpoint observer")
    for path in _source_observers(campaign).values():
        ref(path)
    # Round 8's scorer consumes this backward-compatible plan and remains the
    # sole implementation of the native/selected scoring methods.
    plan = {"schema": "car_round8_validation_endpoint_plan_v1", "arm": arm, "epoch": epoch,
        "training_result": ref(identity_path), "prepared": ref(matrix_path), "checkpoint": frozen,
        "original_training_checkpoint": original, "round9_training_result": ref(args.training_result),
        "spec": ref(spec_path), "source_baseline": old_plan["source_baseline"],
        "source_selected": old_plan["source_selected"], "members": 4, "split": "validation",
        "supports": ["native", "selected"], "sample_ids": panel["sample_ids"],
        "position_fit": old_plan["position_fit"], "test_locked": True,
        "policy": "One raw matched VALIDATION100/J4 assessment; cached SOURCE; TEST locked."}
    write(attempt / "plan.json", plan)
    print(attempt / "plan.json", flush=True)


def reuse_control(args):
    """Bind, without inference, an unchanged age-100 control's R8 evidence."""
    campaign = args.campaign.resolve(strict=True)
    _matrix_path, _matrix_value, declaration = _matrix(campaign, args.arm)
    if declaration["initial_age"] != 100 or not args.arm.startswith("StaticBudget_"):
        raise ValueError("historical age-100 reuse is available only for static controls")
    old_attempt = _historical_attempt(campaign, declaration["shape"])
    plan, spec, panel, source = previous.context(old_attempt)
    parent = load(checked(declaration["parent_result"]))
    generation = load(old_attempt / "generation_result.json")
    assessment = load(old_attempt / "assessment_result.json")
    if (parent.get("target_epoch") != 100 or parent["checkpoint"]["sha256"] != plan["checkpoint"]["sha256"]
            or generation.get("status") != "completed" or assessment.get("status") != "completed"
            or assessment.get("sample_ids") != panel["sample_ids"] or len(panel["sample_ids"]) != 100):
        raise ValueError("historical endpoint identity or cached assessment differs")
    for support in ("native", "selected"):
        path = checked(generation["banks"][support])
        _, bank = previous.verify_bank(path, spec, panel, source, support)
        if bank.get("checkpoint_sha256") != plan["checkpoint"]["sha256"]:
            raise ValueError("historical bank does not match the age-100 control checkpoint")
    for key in ("assessment", "member_mse_summary", "scale_summary", "position_readout", "relation_context"):
        checked(assessment[key])
    attempt = _attempt(campaign, args.attempt)
    receipt = {"schema": "car_round9_reused_control_assessment_v1", "status": "completed", "arm": args.arm,
        "epoch": 100, "checkpoint": plan["checkpoint"], "generation": ref(old_attempt / "generation_result.json"),
        "banks": generation["banks"], "historical_assessment": ref(old_attempt / "assessment_result.json"),
        "field": assessment["member_mse_summary"], "state_and_ph": assessment["assessment"],
        "scale": assessment["scale_summary"], "location": assessment["position_readout"],
        "relations": assessment["relation_context"], "sample_ids": panel["sample_ids"],
        "split": "validation", "members": 4, "test_locked": True, "additional_inference": False}
    write(attempt / "reused_control.json", receipt)
    print(attempt / "reused_control.json", flush=True)


def generate(args):
    token = os.environ.get("CAR_ROUND9_LEASE_TOKEN")
    if not token or os.environ.get("CAR_ROUND8_LEASE_TOKEN"):
        raise ValueError("generation requires one enclosing Round 9 GPU lease")
    os.environ["CAR_ROUND8_LEASE_TOKEN"] = token
    try:
        previous.generate(args)
    finally:
        os.environ.pop("CAR_ROUND8_LEASE_TOKEN", None)


def recover_generation(args):
    """Retain verified banks and generate only missing support in a new attempt."""
    import time

    failed = args.attempt.resolve(strict=True)
    plan, spec, panel, source = previous.context(failed)
    old_receipt_path = failed / "generation_result.json"
    old_receipt = load(old_receipt_path) if old_receipt_path.is_file() else None
    if old_receipt and old_receipt.get("status") == "completed":
        raise ValueError("a completed generation needs no recovery")
    if old_receipt and old_receipt.get("plan") != ref(failed / "plan.json"):
        raise ValueError("failed generation receipt does not bind this endpoint plan")
    available = {}
    for support in ("native", "selected"):
        prior_ref = (old_receipt or {}).get("banks", {}).get(support)
        path = checked(prior_ref) if prior_ref else failed / f"{support}_bank/receipt.json"
        if not path.is_file():
            continue
        candidate = load(path)
        if candidate.get("status") != "completed":
            if prior_ref:
                raise ValueError("recorded reusable bank is no longer completed")
            continue
        _, candidate = previous.verify_bank(path, spec, panel, source, support)
        if (candidate.get("checkpoint_sha256") != plan["checkpoint"]["sha256"]
                or candidate.get("spec_sha256") != plan["spec"]["sha256"]
                or candidate.get("run_config_sha256") != spec["run_config"]["sha256"]):
            raise ValueError("completed bank differs from this endpoint or saved configuration")
        available[support] = ref(path)
    missing = [support for support in ("native", "selected") if support not in available]
    token = os.environ.get("CAR_ROUND9_LEASE_TOKEN")
    if missing and (not token or os.environ.get("CAR_ROUND7_LEASE_TOKEN") or os.environ.get("CAR_ROUND8_LEASE_TOKEN")):
        raise ValueError("missing bank generation requires one enclosing Round 9 GPU lease")
    recovery = _attempt(Path(spec["campaign_root"]), args.recovery_attempt)
    # Keep the original immutable checkpoint/spec references so the existing
    # bank compatibility checks apply equally to old and new support receipts.
    shutil.copyfile(failed / "plan.json", recovery / "plan.json")
    started = time.time()
    receipt = {"schema": "car_round8_validation_generation_v1", "status": "failed",
        "plan": ref(recovery / "plan.json"), "lease_token": token, "start_unix": started,
        "banks": dict(available), "test_locked": True,
        "recovered_from": ref(old_receipt_path) if old_receipt_path.is_file() else ref(failed / "plan.json"),
        "reused_supports": sorted(available), "generated_supports": []}
    if missing:
        os.environ["CAR_ROUND7_LEASE_TOKEN"] = token
    try:
        for support in missing:
            output = recovery / f"{support}_bank"
            previous.generate_round7(argparse.Namespace(spec=checked(plan["spec"]), output=output,
                support=support, device=args.device), spec, panel, source)
            path = output / "receipt.json"
            _, bank = previous.verify_bank(path, spec, panel, source, support)
            if (bank.get("checkpoint_sha256") != plan["checkpoint"]["sha256"]
                    or bank.get("spec_sha256") != plan["spec"]["sha256"]
                    or bank.get("run_config_sha256") != spec["run_config"]["sha256"]):
                raise ValueError("recovered bank differs from the endpoint")
            receipt["banks"][support] = ref(path)
            receipt["generated_supports"].append(support)
        receipt["status"] = "completed"
    except BaseException as error:
        receipt.update(error_type=type(error).__name__, error=str(error))
        raise
    finally:
        if missing:
            os.environ.pop("CAR_ROUND7_LEASE_TOKEN", None)
        receipt.update(end_unix=time.time(), wall_seconds=time.time()-started)
        write(recovery / "generation_result.json", receipt)
    print(recovery / "generation_result.json", flush=True)


def _cpu_lease(args):
    token = os.environ.get("CAR_ROUND9_LEASE_TOKEN")
    if token and (not getattr(args, "allow_enclosed_cpu", False) or os.environ.get("CUDA_VISIBLE_DEVICES") != ""):
        raise ValueError("CPU work within a Round 9 lease requires --allow-enclosed-cpu and CUDA_VISIBLE_DEVICES=''")
    return token


def _scored_result(attempt, plan, spec, panel, source, observers):
    """Validate a completed R8 score so an interrupted wrapper can be rebuilt."""
    generation_path = attempt / "generation_result.json"
    generation = load(generation_path)
    if (generation.get("status") != "completed" or generation.get("plan") != ref(attempt / "plan.json")
            or set(generation.get("banks", {})) != {"native", "selected"}):
        raise ValueError("completed matched generation is required for scoring")
    for support in ("native", "selected"):
        _, bank = previous.verify_bank(checked(generation["banks"][support]), spec, panel, source, support)
        if (bank.get("checkpoint_sha256") != plan["checkpoint"]["sha256"]
                or bank.get("spec_sha256") != plan["spec"]["sha256"]):
            raise ValueError("saved bank differs from this endpoint")
    result = load(attempt / "assessment_result.json")
    if (result.get("schema") != "car_round8_validation_assessment_v1" or result.get("status") != "completed"
            or result.get("arm") != plan["arm"] or result.get("epoch") != plan["epoch"]
            or result.get("plan") != ref(attempt / "plan.json") or result.get("generation") != ref(generation_path)
            or result.get("sample_ids") != panel["sample_ids"] or result.get("members") != 4
            or result.get("split") != "validation" or result.get("test_locked") is not True):
        raise ValueError("saved completed scoring result differs from the endpoint")
    for key in ("assessment", "member_mse_summary", "scale_summary", "position_readout", "relation_context"):
        checked(result[key])
    assessment, member = (load(checked(result[key])) for key in ("assessment", "member_mse_summary"))
    position, relation = (load(checked(result[key])) for key in ("position_readout", "relation_context"))
    if (assessment.get("status") != "completed" or assessment.get("spec") != plan["spec"]
            or assessment.get("sample_ids") != panel["sample_ids"]
            or assessment.get("child_native") != generation["banks"]["native"]
            or assessment.get("child_selected") != generation["banks"]["selected"]
            or assessment.get("source_selected") != plan["source_selected"]
            or assessment.get("source_baseline") != plan["source_baseline"]
            or member.get("inputs", {}).get("assessment") != result["assessment"]
            or position.get("fit") != plan["position_fit"] or position.get("cached_source") != ref(observers["position"])
            or relation.get("endpoint_label") != plan["arm"]
            or relation.get("inputs", {}).get("assessment") != result["assessment"]
            or relation.get("inputs", {}).get("source_readout") != ref(observers["relation"])
            or relation.get("inputs", {}).get("source_companion") != ref(observers["direct"])):
        raise ValueError("saved scoring outputs differ from the matched observer or banks")
    return result


def _write_or_verify(path, value):
    if path.exists():
        if load(path) != value:
            raise ValueError("existing Round 9 wrapper differs from the completed evidence")
        return
    write(path, value)


def _record_cpu_invocation(attempt, kind, token):
    import time
    with (attempt / f"round9_{kind}_invocations.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"start_unix": time.time(), "lease_token": token,
                                 "cpu_inside_gpu_lease": bool(token)}, allow_nan=False) + "\n")


def _cpu_origin(attempt, kind):
    path = attempt / f"round9_{kind}_invocations.jsonl"
    if not path.exists():
        return None, None
    values = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return (values[-1]["lease_token"], values[-1]["cpu_inside_gpu_lease"]) if values else (None, None)


def score(args):
    token = _cpu_lease(args)
    plan, spec, panel, source = previous.context(args.attempt)
    observers = _source_observers(Path(spec["campaign_root"]))
    if not (args.attempt / "assessment_result.json").exists():
        _record_cpu_invocation(args.attempt, "score", token)
        previous.score(argparse.Namespace(attempt=args.attempt, threads=args.threads,
            position_source_readout=observers["position"], relation_source_readout=observers["relation"],
            direct_source_companion=observers["direct"]))
    result = _scored_result(args.attempt, plan, spec, panel, source, observers)
    # Preserve the lease that performed the original scoring on a later retry.
    existing_wrapper = args.attempt / "round9_assessment.json"
    if existing_wrapper.exists():
        old = load(existing_wrapper)
        token = old.get("lease_token")
        inside_lease = old.get("cpu_inside_gpu_lease")
    else:
        token, inside_lease = _cpu_origin(args.attempt, "score")
    _write_or_verify(existing_wrapper, {"schema": "car_round9_validation_assessment_v1",
        "status": "completed", "arm": plan["arm"], "epoch": plan["epoch"],
        "assessment": ref(args.attempt / "assessment_result.json"),
        "field": result["member_mse_summary"], "state_and_ph": result["assessment"],
        "scale": result["scale_summary"], "location": result["position_readout"],
        "relations": result["relation_context"], "sample_ids": result["sample_ids"],
        "split": "validation", "members": 4, "additional_inference": False, "test_locked": True,
        "cpu_inside_gpu_lease": inside_lease, "lease_token": token,
        "cpu_seconds": result.get("cpu_seconds"), "wall_seconds": result.get("wall_seconds")})


def tasks(args):
    """Automatically bind the already authorized terminal/seed-300 task readout."""
    token = _cpu_lease(args)
    plan, _spec, _panel, _source = previous.context(args.attempt)
    if (args.role == "seed_300" and (plan["epoch"] != 300 or not plan["arm"].startswith("SecondSeed_"))
            or args.role == "terminal" and plan["epoch"] != 500):
        raise ValueError("task readout is predeclared for the terminal age or seed-300 endpoint")
    generation = load(args.attempt / "generation_result.json")
    native = checked(generation["banks"]["native"])
    release_path = args.attempt / "round9_task_compatibility.json"
    if not release_path.exists():
        write(release_path, {"schema": "car_round7_task_release_v1", "status": "sealed",
            "child_checkpoint_sha256": plan["checkpoint"]["sha256"],
            "child_native_receipt_sha256": ref(native)["sha256"], "split": "validation",
            "reason": "Round 9 workplan authorizes cached terminal/seed-300 event and regional readouts."})
    if not (args.attempt / "task_result.json").exists():
        _record_cpu_invocation(args.attempt, "tasks", token)
        previous.tasks(argparse.Namespace(attempt=args.attempt, decision=release_path, threads=args.threads))
    task_result = load(args.attempt / "task_result.json")
    task = load(checked(task_result["tasks"]))
    if (task_result.get("schema") != "car_round8_validation_task_assessment_v1"
            or task_result.get("status") != "completed" or task_result.get("arm") != plan["arm"]
            or task_result.get("epoch") != plan["epoch"] or task_result.get("plan") != ref(args.attempt / "plan.json")
            or task_result.get("generation") != ref(args.attempt / "generation_result.json")
            or task_result.get("checkpoint") != plan["checkpoint"] or task_result.get("release") != ref(release_path)
            or task_result.get("native_bank") != generation["banks"]["native"]
            or task.get("sample_ids") != _panel["sample_ids"] or task.get("members") != 4
            or task.get("spec") != plan["spec"] or task.get("child_native") != generation["banks"]["native"]
            or task.get("source_native") != _spec["source_native_receipt"]):
        raise ValueError("saved task result differs from the matched endpoint")
    existing_wrapper = args.attempt / "round9_tasks.json"
    if existing_wrapper.exists():
        old = load(existing_wrapper)
        token = old.get("lease_token")
        inside_lease = old.get("cpu_inside_gpu_lease")
    else:
        token, inside_lease = _cpu_origin(args.attempt, "tasks")
    _write_or_verify(existing_wrapper, {"schema": "car_round9_validation_tasks_v1", "status": "completed",
        "arm": plan["arm"], "epoch": plan["epoch"], "role": args.role,
        "tasks": task_result["tasks"], "source_native": _spec["source_native_receipt"],
        "child_native": task_result["native_bank"], "split": "validation", "members": 4,
        "additional_inference": False, "test_locked": True,
        "cpu_inside_gpu_lease": inside_lease, "lease_token": token,
        "cpu_seconds": task_result.get("cpu_seconds"), "wall_seconds": task_result.get("wall_seconds")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--campaign", type=Path, required=True)
    prep.add_argument("--training-result", type=Path, required=True)
    prep.add_argument("--attempt", type=Path, required=True)
    prep.add_argument("--epoch", type=int)
    prep.add_argument("--checkpoint", type=Path)
    reuse = sub.add_parser("reuse-control")
    reuse.add_argument("--campaign", type=Path, required=True)
    reuse.add_argument("--arm", choices=ARMS, required=True)
    reuse.add_argument("--attempt", type=Path, required=True)
    generation = sub.add_parser("generate")
    generation.add_argument("--attempt", type=Path, required=True)
    generation.add_argument("--device", required=True)
    recovery = sub.add_parser("recover-generation")
    recovery.add_argument("--attempt", type=Path, required=True, help="failed or interrupted generation attempt")
    recovery.add_argument("--recovery-attempt", type=Path, required=True, help="new immutable assessment attempt")
    recovery.add_argument("--device", required=True)
    scoring = sub.add_parser("score")
    scoring.add_argument("--attempt", type=Path, required=True)
    scoring.add_argument("--threads", type=int, default=2)
    scoring.add_argument("--allow-enclosed-cpu", action="store_true")
    task = sub.add_parser("tasks")
    task.add_argument("--attempt", type=Path, required=True)
    task.add_argument("--role", choices=("terminal", "seed_300"), required=True)
    task.add_argument("--threads", type=int, default=2)
    task.add_argument("--allow-enclosed-cpu", action="store_true")
    args = parser.parse_args()
    {"prepare": prepare, "reuse-control": reuse_control, "generate": generate, "recover-generation": recover_generation,
     "score": score, "tasks": tasks}[args.command](args)


if __name__ == "__main__":
    main()
