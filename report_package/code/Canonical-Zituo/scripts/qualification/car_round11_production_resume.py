#!/usr/bin/env python3
"""Qualify real B64/J2 feedback, recording and fresh-process recovery.

Two trajectories cover two epochs each, one resumed after epoch one.
An additional one-epoch sibling omits component capture to test observational
noninterference. Run under a Round 11 lease; this does not assess models or TEST.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

CODE = Path(__file__).resolve().parents[2]
ROOT = Path(os.environ.get("CAR_REPO_ROOT", CODE)).resolve()
sys.path[:0] = [str(CODE / "src"), str(CODE)]

from phycoflow_reconstruction.evaluation.adaptive_campaign import atomic_json, digest
from scripts.posttraining.qualify_car_round2_resume import (
    differences,
    rows,
    scientific_checkpoint_view,
    scientific_history_view,
)
from scripts.qualification.car_round8_production_resume import (
    compare as compare_resume,
)
from scripts.qualification.car_round8_production_resume import (
    compare_epoch_one,
    validate_qualification_horizon,
)


def validate_recipe(config, budget_mode="progressive", *, horizon_extension=False):
    from phycoflow_reconstruction.config.validate import validate_config

    if budget_mode not in {"progressive", "static"}:
        raise ValueError("budget mode must be progressive or static")
    if horizon_extension:
        if config["optimization"].get("epochs") != 1:
            raise ValueError("horizon qualification requires the saved one-epoch fixture")
    else:
        validate_qualification_horizon(config)
    validate_config(config)
    optimization = config["optimization"]
    coherence = config["coherence"]
    multitask = optimization["multitask"]
    budget = multitask["fidelity_budget"]
    lagrangian = multitask["external_policy"]["lagrangian"]
    aggregation = multitask["coherence_aggregation"]
    families = coherence["families"]
    if (optimization["batch_size"] != 64 or coherence["compute_budget"]["batch_size"] != 64
            or families["global_distribution"]["conditional_draws"] != 2
            or families["multiscale_spectrum"]["objective"]["conditional_draws"] != 2):
        raise ValueError("production qualification requires the unchanged B64/J2 member law")
    if (budget.get("metric") != "physical_member_mse_model_units"
            or budget.get("relative_increase") not in (0.03, 0.05)
            or budget.get("absolute_allowance", 0.0) != 0.0
            or budget.get("rotating_complement") is None):
        raise ValueError("production qualification requires the 3% or 5% SOURCE-relative member-MSE budget")
    if lagrangian.get("epoch_calibrated_pi") is None:
        raise ValueError("production qualification requires the epoch-calibrated PI")
    if (budget_mode == "progressive" and (lagrangian.get("control_schedule") != "epoch_smoothstep"
            or lagrangian.get("control_release_epochs") != 100)):
        raise ValueError("Round 11 requires the 100-epoch fidelity release")
    if budget_mode == "static" and "control_schedule" in lagrangian:
        raise ValueError("static qualification requires control_schedule to be absent")
    if aggregation.get("method") != "torchjd_config" or aggregation.get("family_vjp") not in ("factored", "joint_selected_family_field"):
        raise ValueError("production qualification requires fresh ConFIG with a declared Round 11 VJP")


def worker(args):
    import torch
    import yaml

    from phycoflow_reconstruction.training.post_training import (
        prepare_post_training_cuda_workspace,
        run_post_training,
        strict_post_training_algorithms,
    )
    from phycoflow_reconstruction.training.run_store import load_project_checkpoint

    torch.set_num_threads(4)
    path = args.resume / "resolved_config.yaml" if args.resume else args.config
    config = yaml.safe_load(path.read_text())
    if args.horizon_extension and args.resume is None:
        validate_recipe(config, args.budget_mode)
        # This isolated qualification deliberately saves a one-epoch horizon.
        # All actual recipe schedules, batches and recording definitions remain.
        config["optimization"]["epochs"] = 1
    validate_recipe(config, args.budget_mode, horizon_extension=args.horizon_extension)
    if args.device is not None:
        config["runtime"]["device"] = args.device
    if args.resume is None:
        config["output"]["experiment_name"] = f"coherence_adaptive_repair/round_11/runs/qualification/{args.name}"
    original_saved_config = digest(path) if args.resume else None
    device = torch.device(config["runtime"]["device"])
    requested_strict = strict_post_training_algorithms(config)
    if device.type == "cuda":
        prepare_post_training_cuda_workspace(config)
        torch.cuda.init()
        torch.cuda.reset_peak_memory_stats(device)
    stop_at = float(os.environ.get("CAR_ROUND11_LEASE_STOP_AT", "inf"))
    started = time.time()
    horizon_options = ({"max_steps": args.stop_action, "execution_end_epoch": args.execution_end_epoch}
                       if args.horizon_extension else {})
    run = run_post_training(
        config, case_dir=ROOT / "cases/turbulent_combustion", resume=args.resume,
        budget_stop_requested=lambda step, _run: (not args.horizon_extension and step >= args.stop_action)
                                                or time.time() >= stop_at,
        capture_score_components=not args.no_capture,
        **horizon_options,
    )
    actual_step = load_project_checkpoint(run / "checkpoints/last.pt")["global_step"]
    peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
    atomic_json(args.output, {"run_dir": str(run), "pid": os.getpid(), "config": str(path),
        "resume": str(args.resume) if args.resume else None, "stop_action": args.stop_action,
        "actual_step": actual_step, "capture_score_components": not args.no_capture,
        "budget_mode": args.budget_mode, "declared_horizon_epochs": int(config["optimization"]["epochs"]),
        "execution_end_epoch": args.execution_end_epoch if args.horizon_extension else None,
        "saved_config_sha256_before_resume": original_saved_config,
        "saved_config_sha256_after": digest(run / "resolved_config.yaml"),
        "start_unix": started, "end_unix": time.time(), "peak_allocated_bytes": peak,
        "peak_scope": "entire fresh worker, including model/artifact setup and training",
        "numerical_runtime": {"strict_requested": requested_strict,
            "strict_algorithms_enabled": torch.are_deterministic_algorithms_enabled(),
            "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
            "cudnn_deterministic": torch.backends.cudnn.deterministic}})
    if actual_step != args.stop_action:
        raise RuntimeError("lease deadline interrupted the qualification; saved recovery checkpoint retained")
    if original_saved_config and original_saved_config != digest(run / "resolved_config.yaml"):
        raise ValueError("resume modified the qualification's saved config bytes")


def _history_view(run, definitions):
    history = scientific_history_view(rows(run / "logs/history.jsonl"), definitions)
    for row in history:
        if isinstance(row.get("round7_executor"), dict):
            row["round7_executor"].pop("field_reference_sha256", None)
    return history


def compare_observational_noninterference(captured, plain, *, steps_per_epoch):
    """Compare the two saved epoch-one scientific states before either resumes."""
    import torch

    runs = (Path(captured), Path(plain))
    checkpoints = [torch.load(run / "checkpoints/last.pt", map_location="cpu", weights_only=False)
                   for run in runs]
    if any(checkpoint["global_step"] != steps_per_epoch for checkpoint in checkpoints):
        raise ValueError("observational comparison requires two epoch-one checkpoints")
    differences_found = differences(*(scientific_checkpoint_view(value) for value in checkpoints),
                                    path="captured_vs_plain_checkpoint")
    definitions = [json.loads((run / "logs/recording_definitions.json").read_text()) for run in runs]
    differences_found += differences(*definitions, path="recording_definitions")
    histories = [_history_view(run, definition) for run, definition in zip(runs, definitions, strict=True)]
    differences_found += differences(*histories, path="captured_vs_plain_history")
    for relative in ("logs/epoch_calibrated_pi_updates.jsonl", "metrics/training_coupling.jsonl"):
        values = [rows(run / relative) for run in runs]
        if any([row["step"] for row in value] != list(range(1, steps_per_epoch + 1)) for value in values):
            raise ValueError(f"observational comparison requires contiguous actions: {relative}")
        differences_found += differences(*values, path=relative)
    if (runs[1] / "logs/score_components.jsonl").exists():
        raise ValueError("non-capture sibling unexpectedly wrote component records")
    if differences_found:
        raise ValueError("score-component capture changed scientific state: " + "; ".join(differences_found[:20]))
    return {"status": "matched", "reporting_epoch": 1,
            "capture_checkpoint_sha256": digest(runs[0] / "checkpoints/last.pt"),
            "plain_checkpoint_sha256": digest(runs[1] / "checkpoints/last.pt"),
            "comparison_atol": 1e-7, "comparison_rtol": 1e-6}


def compare_components(uninterrupted, resumed, *, steps_per_epoch, expected_mixture=None,
                       expected_position=False):
    runs = (Path(uninterrupted), Path(resumed))
    definitions = [json.loads((run / "logs/score_component_recording_definitions.json").read_text()) for run in runs]
    values = [rows(run / "logs/score_components.jsonl") for run in runs]
    expected_steps = 2 * steps_per_epoch
    for definition, action_rows in zip(definitions, values, strict=True):
        if (definition.get("schema") not in {"score_component_recording_v1", "score_component_recording_v2"}
                or definition.get("start_step") != 0 or definition.get("steps_per_epoch") != steps_per_epoch):
            raise ValueError("component definitions do not bind the new-run reporting clock")
        columns = definition["columns"]
        names = [column["name"] for column in columns]
        if (not names or len(set(names)) != len(names) or names != definition["accumulation_order"]
                or any(set(column) != {"name", "dtype", "units", "meaning"} for column in columns)):
            raise ValueError("component definitions require unique ordered typed and meaningful columns")
        if expected_mixture is not None:
            if definition["schema"] != "score_component_recording_v2":
                raise ValueError("explicit Shape mixtures require v2 component recording")
            required = {f"shape_mixture/{name}" for name in (
                "ph_coefficient", "location_coefficient", "effective_location_coefficient",
                "reporting_epoch", "ramp_fraction")}
            if (not required.issubset(names)
                    or not any(name.startswith("shape.") and ".ph." in name
                               and name.endswith("/score/raw_observer_units") for name in names)
                    or not any(name.startswith("shape.") and ".ph." in name
                               and name.endswith("/score/weighted_contribution") for name in names)):
                raise ValueError("v2 journal is missing PH or mixture telemetry")
            position_names = [name for name in names if name.startswith("shape.") and ".position/" in name]
            if expected_position and not all(any(name.endswith(suffix) for name in position_names)
                    for suffix in ("/score/raw_observer_units", "/score/normalized_observer_units",
                                   "/score/weighted_contribution")):
                raise ValueError("spatial v2 journal is missing raw, normalized or weighted position")
            if not expected_position and position_names:
                raise ValueError("PH-only Base journal unexpectedly contains position telemetry")
        if [row["step"] for row in action_rows] != list(range(1, expected_steps + 1)):
            raise ValueError("component history must append every accepted action")
        for row in action_rows:
            if (row["epoch"] != row["step"] / steps_per_epoch or list(row["values"]) != names
                    or any(not isinstance(value, (int, float)) or not math.isfinite(value)
                           for value in row["values"].values())):
                raise ValueError("component row has an invalid clock, column order or value")
            if expected_mixture is not None:
                age = (row["step"] - 1) / steps_per_epoch
                progress = min(1., age / float(expected_mixture["ramp_epochs"]))
                fraction = progress * progress * (3. - 2. * progress)
                expected = {"ph_coefficient": float(expected_mixture["ph_coefficient"]),
                            "location_coefficient": float(expected_mixture["location_coefficient"]),
                            "effective_location_coefficient": float(expected_mixture["location_coefficient"]) * fraction,
                            "reporting_epoch": age, "ramp_fraction": fraction}
                if any(not math.isclose(row["values"][f"shape_mixture/{key}"], value,
                                        rel_tol=1e-6, abs_tol=1e-7)
                       for key, value in expected.items()):
                    raise ValueError("v2 recorded mixture differs from the accepted-action clock")
    diff = differences(*definitions, path="score_component_definitions")
    diff += differences(*values, path="score_component_actions")
    if diff:
        raise ValueError("component capture differs after fresh-process recovery: " + "; ".join(diff[:20]))
    return {"status": "matched", "action_count": expected_steps,
            "component_definitions_sha256": [digest(run / "logs/score_component_recording_definitions.json") for run in runs],
            "component_rows_sha256": [digest(run / "logs/score_components.jsonl") for run in runs]}


def orchestrate(args):
    import yaml
    if not os.environ.get("CAR_ROUND11_LEASE_TOKEN"):
        raise ValueError("run under the Round 11 preparation lease")
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]+", args.name):
        raise ValueError("use a descriptive qualification name")
    config = yaml.safe_load(args.config.read_text())
    validate_recipe(config, args.budget_mode)
    steps = config["optimization"]["multitask"]["external_policy"]["lagrangian"]["epoch_calibrated_pi"]["steps_per_epoch"]
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.time()
    receipt = {"schema": "car_round11_production_resume_v1", "status": "failed",
               "config_sha256": digest(args.config), "members": 2, "start_unix": started,
               "budget_mode": args.budget_mode, "declared_horizon_epochs": int(config["optimization"]["epochs"])}
    processes = []
    try:
        segments = (("continuous", 2 * steps, False, False), ("pause", steps, False, False),
                    ("resume", 2 * steps, True, False)) if args.horizon_extension else (
                    ("continuous", 2 * steps, False, False), ("pause", steps, False, False),
                    ("plain", steps, False, True), ("resume", 2 * steps, True, False))
        for label, stop, resume, no_capture in segments:
            if resume and not args.horizon_extension:
                receipt["observational_noninterference"] = compare_observational_noninterference(
                    processes[1]["run_dir"], processes[2]["run_dir"], steps_per_epoch=steps)
            output = args.output / f"{label}.json"
            command = [sys.executable, str(Path(__file__).resolve()), "--worker", "--name", args.name,
                       "--config", str(args.config), "--output", str(output), "--stop-action", str(stop),
                       "--budget-mode", args.budget_mode]
            if args.device is not None:
                command += ["--device", args.device]
            if args.horizon_extension:
                command += ["--horizon-extension"]
                if label in ("continuous", "resume"):
                    command += ["--execution-end-epoch", "2"]
            if no_capture:
                command.append("--no-capture")
            if resume:
                command += ["--resume", processes[1]["run_dir"]]
            with (args.output / f"{label}.log").open("x") as log:
                subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
            processes.append(json.loads(output.read_text()))
        resumed_index = 2 if args.horizon_extension else 3
        required_processes = 3 if args.horizon_extension else 4
        if (len({process["pid"] for process in processes}) != required_processes
                or processes[resumed_index]["run_dir"] != processes[1]["run_dir"]):
            raise ValueError("distinct fresh processes and the same saved-run resume are required")
        uninterrupted, resumed = (Path(processes[index]["run_dir"]) for index in (0, resumed_index))
        receipt["epoch_one_boundary"] = compare_epoch_one(uninterrupted, resumed, steps_per_epoch=steps)
        receipt.update(compare_resume(uninterrupted, resumed, steps_per_epoch=steps, members=2))
        scalable = config["coherence"]["scalable_anchored_coherence"]
        mixture = scalable.get("shape_mixture")
        receipt["component_recording"] = compare_components(
            uninterrupted, resumed, steps_per_epoch=steps, expected_mixture=mixture,
            expected_position=bool(mixture and mixture["location_coefficient"] > 0),
        )
        if receipt["epoch_one_boundary"]["status"] == "different":
            raise ValueError("epoch-one scientific checkpoint states differ")
        if args.horizon_extension and (
                processes[1]["declared_horizon_epochs"] != 1
                or processes[1]["execution_end_epoch"] is not None
                or processes[resumed_index]["declared_horizon_epochs"] != 1
                or processes[resumed_index]["execution_end_epoch"] != 2
                or processes[1]["saved_config_sha256_after"] != processes[resumed_index]["saved_config_sha256_after"]):
            raise ValueError("one-epoch terminal config was not preserved across the two-epoch execution override")
        receipt.update(status="completed", qualified=True, pause_reporting_epoch=1,
            final_reporting_epoch=2, steps_per_epoch=steps, saved_config_reloaded=True,
            device=args.device, test_locked=True, process_records=processes,
            completed_epoch_exposures=4 if args.horizon_extension else 5,
            horizon_extension=args.horizon_extension, comparison_atol=1e-7, comparison_rtol=1e-6)
    except BaseException as exc:
        receipt.update(error_type=type(exc).__name__, error=str(exc), qualified=False)
        raise
    finally:
        receipt.update(end_unix=time.time(), wall_seconds=time.time() - started)
        atomic_json(args.output / "receipt.json", receipt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--device", help="runtime device override")
    parser.add_argument("--budget-mode", choices=("progressive", "static"), default="progressive",
                        help="validate the corresponding fidelity control recipe (default: progressive)")
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--stop-action", type=int)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--no-capture", action="store_true")
    parser.add_argument("--horizon-extension", action="store_true",
                        help="qualify a saved epoch-one horizon followed by a runtime epoch-two override")
    parser.add_argument("--execution-end-epoch", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    (worker if args.worker else orchestrate)(args)


if __name__ == "__main__":
    main()
