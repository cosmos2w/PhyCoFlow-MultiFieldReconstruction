#!/usr/bin/env python3
"""Qualify the actual frozen J1 recipe by fresh-process pause and resume."""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

CODE = Path(__file__).resolve().parents[2]
ROOT = Path(os.environ.get("CAR_REPO_ROOT", CODE)).resolve()
sys.path[:0] = [str(CODE / "src"), str(CODE)]
from phycoflow_reconstruction.evaluation.adaptive_campaign import atomic_json, digest
from scripts.posttraining.prepare_car_round12_senseiver import EXPECTED_SOURCE, NAME
from scripts.posttraining.qualify_car_round2_resume import rows
from scripts.qualification.car_round8_production_resume import compare, compare_epoch_one
from scripts.qualification.car_round11_production_resume import compare_components


def validate(cfg, expected_executor="joint_selected_family_field"):
    from phycoflow_reconstruction.config.validate import validate_config
    validate_config(cfg)
    opt, coh = cfg["optimization"], cfg["coherence"]
    settings = coh["scalable_anchored_coherence"]
    budget = opt["multitask"]["fidelity_budget"]
    pi = opt["multitask"]["external_policy"]["lagrangian"]
    if (cfg["model"]["name"] != "senseiver" or cfg["source_checkpoint"] != "best.pt"
            or opt["epochs"] != 500 or opt["batch_size"] != 64 or opt["steps_per_epoch"] != 12
            or coh["compute_budget"]["batch_size"] != 64 or settings["source_members"] != 1
            or not settings.get("common_prefit") or settings["condition_query_groups"] != 8
            or budget["metric"] != "physical_member_mse_model_units" or budget["relative_increase"] != .03
            or budget["reference_law"] != "training_selected_complement_v1"
            or pi["control_release_epochs"] != 100 or opt["lr_warmup"]["epochs"] != 50
            or pi["epoch_calibrated_pi"] != {"gamma": 11.621005062848388, "tau_epochs": 1.,
                                               "horizon_epochs": 10., "steps_per_epoch": 12}
            or opt["multitask"]["coherence_aggregation"]["method"] != "torchjd_config"
            or opt["multitask"]["coherence_aggregation"]["family_vjp"] != expected_executor
            or opt["multitask"]["coherence_aggregation"]["vjp_chunk_size"] != 2
            or cfg["runtime"]["plot_every_steps"] != 10 or not cfg["runtime"].get("strict_algorithms")
            or cfg["observation_consistency"]["mode"] != "endpoint_smooth"
            or cfg["observation_consistency"]["strength"] != 1.
            or cfg["observation_consistency"]["sigma"] != .05
            or not cfg["observation_consistency"]["final_clamp"]):
        raise ValueError("actual frozen J1 B64/12 progressive recipe required")


def worker(args):
    process_started = time.time()
    import torch
    import yaml

    from phycoflow_reconstruction.training.post_training import (
        prepare_post_training_cuda_workspace,
        run_post_training,
    )
    from phycoflow_reconstruction.training.run_store import load_project_checkpoint
    from phycoflow_reconstruction.training.source import source_hashes

    torch.set_num_threads(4)
    config_path = args.resume / "resolved_config.yaml" if args.resume else args.config
    cfg = yaml.safe_load(config_path.read_text())
    validate(cfg, args.executor)
    cfg["runtime"]["device"] = args.device
    if source_hashes(cfg)["checkpoint"] != EXPECTED_SOURCE:
        raise ValueError("literal SOURCE changed")
    if args.resume is None:
        qualifier = "Factored_Executor_FreshProcess_v1" if args.executor == "factored" else "FreshProcess"
        cfg["output"]["experiment_name"] = f"coherence_adaptive_repair/round_12/runs/qualification/{NAME}_{qualifier}"
    saved_before = digest(config_path) if args.resume else None
    prepare_post_training_cuda_workspace(cfg)
    torch.cuda.init()
    device = torch.device(args.device)
    torch.cuda.reset_peak_memory_stats(device)
    started = time.time()
    stop_at = float(os.environ["CAR_ROUND12_LEASE_STOP_AT"])
    run = run_post_training(cfg, case_dir=ROOT / "cases/turbulent_combustion", resume=args.resume,
        budget_stop_requested=lambda step, _run: step >= args.stop_action or time.time() >= stop_at,
        capture_score_components=True)
    torch.cuda.synchronize(device)
    checkpoint = load_project_checkpoint(run / "checkpoints/last.pt")
    if checkpoint["global_step"] != args.stop_action:
        raise RuntimeError("lease ended before the requested epoch; retained checkpoint can be diagnosed")
    saved_after = digest(run / "resolved_config.yaml")
    if saved_before and saved_after != saved_before:
        raise ValueError("resume rewrote its saved configuration")
    atomic_json(args.output, {"run_dir": str(run), "pid": os.getpid(), "config": str(config_path),
        "resume": str(args.resume) if args.resume else None, "stop_action": args.stop_action,
        "saved_config_sha256_before_resume": saved_before, "saved_config_sha256_after": saved_after,
        "source_sha256_after": source_hashes(cfg)["checkpoint"], "start_unix": started,
        "end_unix": time.time(), "process_start_unix": process_started,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
        "peak_scope": "after CUDA initialization, including model and artifact setup and training",
        "hardware": torch.cuda.get_device_name(device),
        "occupied_gpu_seconds": "see enclosing lease completion receipt",
        "strict_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cublas_workspace": os.environ.get("CUBLAS_WORKSPACE_CONFIG")})


def orchestrate(args):
    import torch
    import yaml
    if not os.environ.get("CAR_ROUND12_LEASE_TOKEN"):
        raise ValueError("Round 12 preparation lease required")
    cfg = yaml.safe_load(args.config.read_text())
    validate(cfg, args.executor)
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.time()
    receipt = {"schema": "car_round12_senseiver_resume_v1", "status": "failed",
        "qualified": False, "config_sha256": digest(args.config), "members": 1, "executor": args.executor,
        "start_unix": started, "lease_token": os.environ["CAR_ROUND12_LEASE_TOKEN"], "test_locked": True}
    processes = []
    try:
        for label, stop, resume in (("continuous", 24, False), ("pause", 12, False), ("resume", 24, True)):
            output = args.output / f"{label}.json"
            command = [sys.executable, str(Path(__file__).resolve()), "--worker", "--config", str(args.config),
                "--output", str(output), "--device", args.device, "--stop-action", str(stop),
                "--executor", args.executor]
            if resume:
                command += ["--resume", processes[1]["run_dir"]]
            with (args.output / f"{label}.log").open("x") as log:
                subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
            processes.append(json.loads(output.read_text()))
        if (len({row["pid"] for row in processes}) != 3 or processes[2]["run_dir"] != processes[1]["run_dir"]
                or any(row["source_sha256_after"] != EXPECTED_SOURCE for row in processes)):
            raise ValueError("fresh processes, saved-run resume and unchanged SOURCE required")
        continuous, resumed = (Path(processes[index]["run_dir"]) for index in (0, 2))
        receipt["epoch_one_boundary"] = compare_epoch_one(continuous, resumed, steps_per_epoch=12)
        if receipt["epoch_one_boundary"]["status"] != "matched":
            raise ValueError("epoch-one scientific state differs")
        receipt.update(compare(continuous, resumed, steps_per_epoch=12, members=1))
        receipt["component_recording"] = compare_components(continuous, resumed, steps_per_epoch=12,
            expected_mixture=cfg["coherence"]["scalable_anchored_coherence"]["shape_mixture"])
        prefit_path = Path(cfg["coherence"]["scalable_anchored_coherence"]["common_prefit"]["path"])
        prefit = json.loads(prefit_path.read_text())
        for run in (continuous, resumed):
            ckpt = torch.load(run / "checkpoints/last.pt", map_location="cpu", weights_only=False)
            calibration = ckpt["scalable_runtime"]["calibration"]
            if (calibration.get("version") != "internal_prefit_state_v1" or calibration.get("artifact") != prefit
                    or ckpt["scalable_runtime"]["step"] != 24):
                raise ValueError("frozen prefitted coefficients or runtime cursor changed")
            coupling = rows(run / "metrics/training_coupling.jsonl")
            if (len(coupling) != 24 or any(len(row["sample_ids"]) != 64 or len(row["member_seeds"]) != 1
                                           or not row["accepted"] for row in coupling)):
                raise ValueError("24 accepted full B64 genuine-J1 actions required")
        history = rows(continuous / "logs/history.jsonl")
        if (len(history) != 2 or any(row["family_gradient_evaluations"] != 3
                or row["fidelity_estimator"]["members"] != 1 for row in history)):
            raise ValueError("three-family genuine-J1 actions were not recorded")
        norms = [row["constraint_gradient_norm"] for row in history]
        if not all(isinstance(value, (int, float)) and math.isfinite(value) and value >= 0 for value in norms):
            raise ValueError("invalid weighted field-gradient recording")
        # Recovery can be valid while a fresh controller legitimately retains
        # zero multipliers. The separately required isolated active-state
        # action qualifies the field branch without altering this trajectory.
        observed_active_field = any(value > 0 for value in norms)
        timing = rows(continuous / "logs/epoch_timing.jsonl")
        receipt.update(status="completed", qualified=True, saved_config_reloaded=True,
            pause_reporting_epoch=1, final_reporting_epoch=2, steps_per_epoch=12,
            frozen_prefit=cfg["coherence"]["scalable_anchored_coherence"]["common_prefit"],
            weighted_field_gradient_epoch_means=norms, full_epoch_timing=timing,
            observed_active_field=observed_active_field,
            separate_active_state_action_required=True,
            process_records=processes, comparison_atol=1e-7, comparison_rtol=1e-6)
    except BaseException as exc:
        receipt.update(error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        receipt.update(end_unix=time.time(), wall_seconds=time.time() - started)
        atomic_json(args.output / "receipt.json", receipt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--executor", choices=("factored", "joint_selected_family_field"),
                        default="joint_selected_family_field")
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--stop-action", type=int)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    (worker if args.worker else orchestrate)(args)


if __name__ == "__main__":
    main()
