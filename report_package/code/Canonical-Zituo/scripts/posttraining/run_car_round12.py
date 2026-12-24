#!/usr/bin/env python3
"""Run one declared R12 FFM or genuine-J1 Senseiver learning segment.

The invocation horizon is separate from saved scientific schedules. All new
learning is lease-accounted; a stop preserves the actual checkpoint and history.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import sys
import time
from pathlib import Path

CODE = Path(__file__).resolve().parents[2]
ROOT = Path(os.environ.get("CAR_REPO_ROOT", CODE)).resolve()
sys.path[:0] = [str(CODE / "src"), str(CODE)]


def reference(path):
    path = Path(path).resolve(strict=True)
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def validate_segment(config, lane, start_step, stop_epoch):
    """Protect the declared method and useful learning endpoints before CUDA."""
    opt, coherence = config["optimization"], config["coherence"]
    multitask = opt["multitask"]
    budget = multitask["fidelity_budget"]
    pi = multitask["external_policy"]["lagrangian"]
    families = coherence["families"]
    # The scalable deterministic dispatcher fixes J=1 from model capabilities.
    # Legacy per-family conditional_draws keys apply to generative execution;
    # preserve those saved inactive keys and their fitted artifact bindings.
    member_law = (
        config["model"]["name"] == "gl_rbf_cq"
        and families["global_distribution"]["conditional_draws"] == 2
        and families["multiscale_spectrum"]["objective"]["conditional_draws"] == 2
        if lane == "ffm" else
        config["model"]["name"] == "senseiver"
        and coherence["scalable_anchored_coherence"]["enabled"]
        and coherence["scalable_anchored_coherence"]["source_members"] == 1
        and config["evaluation"]["members"] == 1
    )
    if (opt["batch_size"] != 64 or opt["steps_per_epoch"] != 12
            or opt["train_fraction"] != 1.0 or opt["sampling"] != "full_pass"
            or coherence["compute_budget"]["batch_size"] != 64
            or coherence["compute_budget"]["point_count"] != 4096
            or not member_law
            or budget["metric"] != "physical_member_mse_model_units"
            or budget["relative_increase"] != .03 or budget["absolute_allowance"] != 0
            or budget["rotating_complement"]["points"] != 512
            or pi["control_schedule"] != "epoch_smoothstep"
            or pi["control_release_epochs"] != 100
            or pi["epoch_calibrated_pi"]["steps_per_epoch"] != 12
            or multitask["coherence_aggregation"]["method"] != "torchjd_config"
            or config["runtime"]["plot_every_steps"] != 10
            or not config["evaluation"]["external_assessment"]):
        raise ValueError("R12 requires the declared B64, J1/J2, fresh ConFIG and 3% member-MSE PI law")
    if config["evaluation"]["split"] != "validation":
        raise ValueError("R12 learning may not request TEST")
    if (config["observation_consistency"]["mode"] != "endpoint_smooth"
            or config["observation_consistency"]["strength"] != 1.0
            or config["observation_consistency"]["sigma"] != .05
            or config["observation_consistency"]["final_clamp"] is not True):
        raise ValueError("the processed endpoint law must be retained")
    allowed = (2000,) if lane == "ffm" else (100, 500, 1000, 2000)
    if stop_epoch not in allowed or start_step >= stop_epoch * 12:
        raise ValueError("segment must advance to a declared R12 epoch")
    if lane == "ffm" and not 1500 * 12 <= start_step < 2000 * 12:
        raise ValueError("default FFM lane must continue the accepted cumulative-1500 state")


def run(args):
    token = os.environ.get("CAR_ROUND12_LEASE_TOKEN")
    if not token or "CAR_ROUND12_LEASE_STOP_AT" not in os.environ:
        raise ValueError("R12 learning requires its inclusive campaign lease")
    import torch
    import yaml

    from phycoflow_reconstruction.evaluation.adaptive_campaign import atomic_json
    from phycoflow_reconstruction.training.post_training import (
        prepare_post_training_cuda_workspace,
        run_post_training,
    )
    from phycoflow_reconstruction.training.run_store import load_project_checkpoint
    from scripts.posttraining.run_car_round9 import execution_environment, preserve_checkpoint

    campaign = args.campaign.resolve(strict=True)
    scope = json.loads((campaign / "operations/execution_scope.json").read_text())
    if scope["test_locked"] is not True or scope["occupied_gpu_hours_cap"] != 48:
        raise ValueError("the declared R12 execution scope is required")
    if args.lane == "senseiver" and args.stop_epoch > 500:
        if args.continuation_decision is None:
            raise ValueError("Senseiver extensions require a measured learning/budget decision")
        decision = json.loads(args.continuation_decision.read_text())
        if (decision.get("through_epoch") != args.stop_epoch or decision.get("test_locked") is not True
                or not decision.get("question") or not decision.get("forecast_gpu_hours")
                or not decision.get("evidence")):
            raise ValueError("extension decision must name its question, evidence and complete budget")
    output = args.result.resolve()
    if output.exists() or not output.is_relative_to(campaign / "operations"):
        raise ValueError("use a fresh campaign-owned training result")
    path = args.resume / "resolved_config.yaml" if args.resume else args.config
    config = yaml.safe_load(path.read_text())
    original_config = reference(path)
    formal_root = campaign / "runs/formal" / args.arm
    if args.resume:
        args.resume = args.resume.resolve(strict=True)
        if not args.resume.is_relative_to(formal_root):
            raise ValueError("resume must belong to this declared formal arm")
    else:
        configured_output = (ROOT / "cases/turbulent_combustion/runs"
                             / config["output"]["experiment_name"]).resolve()
        if configured_output != formal_root or (formal_root.exists() and any(formal_root.iterdir())):
            raise ValueError("fresh learning requires this unused formal arm output")
    start_step = int(load_project_checkpoint(args.resume / "checkpoints/last.pt")["global_step"]) if args.resume else 0
    validate_segment(config, args.lane, start_step, args.stop_epoch)
    if args.lane == "ffm":
        from scripts.posttraining.prepare_car_round12 import ACCEPTED_SHA256, ARM

        if args.resume is None:
            raise ValueError("FFM must resume the separate exact-state continuation child")
        manifest = json.loads((args.resume / "run_manifest.json").read_text())
        parent = manifest.get("continuation_parent", {})
        if (args.arm != ARM or parent.get("start_epoch") != 1500
                or parent.get("checkpoint", {}).get("sha256") != ACCEPTED_SHA256):
            raise ValueError("FFM must bind the separate child of the protected accepted1500 state")
        if start_step == 18000 and reference(args.resume / "checkpoints/last.pt")["sha256"] != ACCEPTED_SHA256:
            raise ValueError("FFM initial state differs from the exact accepted1500 checkpoint")
    else:
        from phycoflow_reconstruction.training.source import source_hashes
        from scripts.posttraining.prepare_car_round12_senseiver import EXPECTED_SOURCE, NAME

        if (args.arm != NAME or config["source_checkpoint"] != "best.pt"
                or source_hashes(config)["checkpoint"] != EXPECTED_SOURCE):
            raise ValueError("Senseiver requires its declared formal arm and native best.pt SOURCE")
    config["runtime"]["device"] = args.device
    prepare_post_training_cuda_workspace(config)
    requested = False

    def stop(_sig, _frame):
        nonlocal requested
        requested = True

    old = {sig: signal.signal(sig, stop) for sig in (signal.SIGTERM, signal.SIGINT)}
    torch.set_num_threads(4)
    started = time.time()
    run_dir = args.resume
    receipt = {"schema": "car_round12_training_result_v1", "lane": args.lane,
        "arm": args.arm, "target_epoch": args.stop_epoch, "start_step": start_step,
        "test_locked": True, "lease_token": token, "start_unix": started,
        "input_config": original_config, "status": "failed",
        "continuation_decision": reference(args.continuation_decision) if args.continuation_decision else None}
    try:
        # For an early review, stop at the reporting-epoch boundary without
        # replacing the scientific horizon or replaying startup schedules.
        early_review = args.stop_epoch < config["optimization"]["epochs"]
        end = None if early_review else args.stop_epoch
        run_dir = run_post_training(config, case_dir=ROOT / "cases/turbulent_combustion",
            resume=args.resume, execution_end_epoch=end, capture_score_components=True,
            budget_stop_requested=lambda step, _: requested or (early_review and step >= args.stop_epoch * 12)
                or time.time() >= float(os.environ["CAR_ROUND12_LEASE_STOP_AT"]))
        final_step = int(load_project_checkpoint(run_dir / "checkpoints/last.pt")["global_step"])
        if not start_step <= final_step <= args.stop_epoch * 12:
            raise ValueError("worker exceeded the declared cumulative endpoint")
        reached = final_step == args.stop_epoch * 12
        name = f"round12_epoch_{args.stop_epoch:04d}_rolling.pt" if reached else f"round12_paused_{token[:12]}_step_{final_step:08d}.pt"
        checkpoint = preserve_checkpoint(run_dir / "checkpoints/last.pt", run_dir / "checkpoints" / name)
        if args.resume and reference(run_dir / "resolved_config.yaml") != original_config:
            raise ValueError("resume rewrote the saved scientific configuration")
        receipt.update(status="completed" if reached else "paused", run_dir=str(run_dir),
            global_step=final_step, reporting_epoch=final_step / 12, target_reached=reached,
            checkpoint=reference(checkpoint), saved_config=reference(run_dir / "resolved_config.yaml"),
            new_epochs=(final_step-start_step) / 12, condition_visits=(final_step-start_step)*64,
            dataset_pass_equivalents=(final_step-start_step)*64/8000,
            execution_environment=execution_environment(torch, args.device),
            memory={"peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                    "peak_reserved_bytes": torch.cuda.max_memory_reserved()})
        if not reached:
            raise RuntimeError("segment paused before its declared endpoint; preserve and diagnose")
    except BaseException as exc:
        receipt.update(error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        for sig, previous in old.items():
            signal.signal(sig, previous)
        receipt.update(end_unix=time.time(), wall_seconds=time.time()-started)
        if run_dir is not None:
            receipt["run_dir"] = str(run_dir)
        atomic_json(output, receipt)
    print(output, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--lane", choices=("ffm", "senseiver"), required=True)
    parser.add_argument("--arm", required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--resume", type=Path)
    source.add_argument("--config", type=Path)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--stop-epoch", type=int, required=True)
    parser.add_argument("--continuation-decision", type=Path)
    parser.add_argument("--device", default="cuda:0")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
