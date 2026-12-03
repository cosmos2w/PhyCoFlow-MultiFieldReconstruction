#!/usr/bin/env python3
"""Train one R11 milestone under a lease, preserving saved config and journals."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import sys
import time
from copy import deepcopy
from pathlib import Path

CODE = Path(__file__).resolve().parents[2]
ROOT = Path(os.environ.get("CAR_REPO_ROOT", CODE)).resolve()
sys.path[:0] = [str(CODE / "src"), str(CODE)]
from phycoflow_reconstruction.evaluation.adaptive_campaign import atomic_json
from scripts.posttraining.prepare_car_round10 import check, ref
from scripts.posttraining.prepare_car_round11 import RECIPES, campaign_path, validate_recipe
from scripts.posttraining.run_car_round9 import (
    arm_writer,
    execution_environment,
    preserve_checkpoint,
)


def continuation(campaign, arm, matrix, path, resume, age):
    """A coordinator decision selects one arm; scientific scores do not auto-gate."""
    if path is None:
        raise ValueError("beyond age 300 requires a recorded coordinator selection/review")
    path = path.resolve(strict=True)
    if not path.is_relative_to(campaign / "operations"):
        raise ValueError("continuation decision must belong to Round 11 operations")
    decision = json.loads(path.read_text())
    selected_path = campaign / "operations/selected_continuation.json"
    selected = json.loads(selected_path.read_text())
    if (decision.get("schema") != "car_round11_continuation_decision_v1"
            or decision.get("selected_arm") != arm or selected.get("selected_arm") != arm
            or decision.get("matrix") != ref(matrix) or selected.get("matrix") != ref(matrix)
            or decision.get("through_epoch") != age or age not in (500, 1000)
            or not decision.get("reason") or not decision.get("evidence")
            or decision.get("test_locked") is not True or selected.get("test_locked") is not True
            or resume is None or decision.get("run_dir") != str(resume)
            or selected.get("run_dir") != str(resume)):
        raise ValueError("a useful recorded continuation question for the single selected arm is required")
    for evidence in decision["evidence"]:
        check(evidence)
    preserved = check(decision["start_checkpoint"])
    if not preserved.is_relative_to(resume / "checkpoints"):
        raise ValueError("preserved continuation checkpoint must belong to the same run")
    if decision["start_checkpoint"]["sha256"] != ref(resume / "checkpoints/last.pt")["sha256"]:
        raise ValueError("continuation checkpoint differs from the recorded decision; record a recovery decision")
    return ref(path)


def run(args):
    if type(args.stop_epoch) is not int or args.stop_epoch not in (50, 100, 300, 500, 1000):
        raise ValueError("only declared Round 11 milestones through epoch 1000 are authorized")
    import torch
    import yaml

    from phycoflow_reconstruction.training.post_training import run_post_training
    from phycoflow_reconstruction.training.run_store import load_project_checkpoint

    campaign = campaign_path(args.campaign)
    token = os.environ.get("CAR_ROUND11_LEASE_TOKEN")
    if not token:
        raise ValueError("training requires the inclusive Round 11 lease")
    matrix_path = args.matrix.resolve(strict=True)
    matrix = json.loads(matrix_path.read_text())
    if (matrix_path.parent != campaign / "configs" or matrix.get("schema") != "car_round11_run_matrix_v1"
            or matrix.get("steps_per_epoch") != 12 or matrix.get("test_locked") is not True
            or args.arm not in RECIPES or args.arm not in matrix["arms"]
            or args.stop_epoch not in (50, 100, 300, 500, 1000)):
        raise ValueError("declared Round 11 matrix, arm and epoch milestone required")
    declaration = matrix["arms"][args.arm]
    cfg = yaml.safe_load(check(declaration["config"]).read_text())
    validate_recipe(cfg)
    if args.result.exists() or not args.result.resolve().is_relative_to(campaign / "operations"):
        raise ValueError("result must be a new Round 11 operation receipt")
    with arm_writer(campaign, args.arm):
        resume = args.resume.resolve(strict=True) if args.resume else None
        start_step = 0
        if resume:
            if not resume.is_relative_to(campaign / "runs/formal" / args.arm):
                raise ValueError("only this R11 arm can be resumed")
            saved = yaml.safe_load((resume / "resolved_config.yaml").read_text())
            expected, actual = deepcopy(cfg), deepcopy(saved)
            expected["runtime"].pop("device", None)
            actual["runtime"].pop("device", None)
            if expected != actual:
                raise ValueError("saved scientific config differs; never rewrite old journals")
            cfg = saved
            start_step = int(load_project_checkpoint(resume / "checkpoints/last.pt")["global_step"])
        else:
            output = (ROOT / "cases/turbulent_combustion/runs" / cfg["output"]["experiment_name"]).resolve()
            if not output.is_relative_to(campaign / "runs/formal" / args.arm):
                raise ValueError("output must remain inside the campaign arm")
            if output.exists() and any(output.iterdir()):
                raise ValueError("arm already exists; resume its retained state")
        if start_step >= args.stop_epoch * 12:
            raise ValueError("requested milestone already reached")
        decision = (continuation(campaign, args.arm, matrix_path, args.continuation_decision,
                                 resume, args.stop_epoch) if args.stop_epoch > 300 else None)
        saved_ref = ref(resume / "resolved_config.yaml") if resume else None
        cfg["runtime"]["device"] = args.device
        requested = False
        def stop_signal(_sig, _frame):
            nonlocal requested
            requested = True
        signal.signal(signal.SIGTERM, stop_signal)
        signal.signal(signal.SIGINT, stop_signal)
        stop_at = float(os.environ["CAR_ROUND11_LEASE_STOP_AT"])
        torch.set_num_threads(4)
        started = time.time()
        run_dir = run_post_training(cfg, case_dir=ROOT / "cases/turbulent_combustion", resume=resume,
            budget_stop_requested=lambda step, _: requested or step >= args.stop_epoch*12 or time.time() >= stop_at,
            capture_score_components=True,
            **({"execution_end_epoch": args.stop_epoch} if args.stop_epoch > 300 else {}))
        if saved_ref and ref(run_dir / "resolved_config.yaml") != saved_ref:
            raise ValueError("resume modified saved config bytes")
        rolling = run_dir / "checkpoints/last.pt"
        final_step = int(load_project_checkpoint(rolling)["global_step"])
        reached = final_step == args.stop_epoch * 12
        suffix = f"epoch_{args.stop_epoch:03d}" if reached else (
            f"paused_{hashlib.sha256(token.encode()).hexdigest()[:16]}_step_{final_step:08d}")
        preserved = preserve_checkpoint(rolling, run_dir / f"checkpoints/round11_{suffix}_rolling.pt")
        atomic_json(args.result, {"schema": "car_round11_training_result_v1", "arm": args.arm,
            "run_dir": str(run_dir), "target_epoch": args.stop_epoch, "start_step": start_step,
            "global_step": final_step, "reporting_epoch": final_step/12, "new_epoch_exposures": (final_step-start_step)/12,
            "condition_visits": (final_step-start_step)*64, "dataset_pass_equivalents": (final_step-start_step)*64/8000,
            "target_reached": reached, "disposition": "target_reached" if reached else "budget_paused",
            "checkpoint": ref(preserved), "saved_config": ref(run_dir / "resolved_config.yaml"),
            "prepared_config": declaration["config"], "matrix": ref(matrix_path), "continuation_decision": decision,
            "lease_token": token, "start_unix": started, "end_unix": time.time(), "test_locked": True,
            "execution_environment": execution_environment(torch, args.device),
            "memory": {"peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                        "peak_reserved_bytes": torch.cuda.max_memory_reserved()}})
        print(args.result, flush=True)
        if not reached:
            raise RuntimeError("paused before milestone; preserve recovery state and consumed cost")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument("--arm", choices=RECIPES, required=True)
    parser.add_argument("--stop-epoch", type=int, required=True)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--continuation-decision", type=Path)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
