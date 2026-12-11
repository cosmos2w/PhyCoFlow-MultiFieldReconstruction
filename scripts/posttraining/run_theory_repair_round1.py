#!/usr/bin/env python3
"""Execute or qualify a Round 1 fork through the saved public trainer configuration."""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
from pathlib import Path
from statistics import mean
from time import time

ROOT = Path(__file__).resolve().parents[2]
CASE = ROOT / "cases/turbulent_combustion"
CAMPAIGN = "02_Posttrained/_Campaigns/Theory_Repair/Round_01"
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from phycoflow_reconstruction.evaluation.adaptive_campaign import atomic_json, digest
from scripts.posttraining.qualify_car_round2_resume import (
    differences,
    rows,
    scientific_checkpoint_view,
    scientific_history_view,
)


def train(args):
    import torch
    import yaml

    from phycoflow_reconstruction.training.post_training import (
        prepare_post_training_cuda_workspace,
        run_post_training,
    )
    from phycoflow_reconstruction.training.run_store import load_project_checkpoint

    run = args.run.resolve(strict=True)
    config_path = run / "resolved_config.yaml"
    config = yaml.safe_load(config_path.read_text())
    config_hash = digest(config_path)
    origin = load_project_checkpoint(run / "checkpoints/last.pt")["global_step"]
    steps = config["optimization"]["steps_per_epoch"]
    end = args.stop_epoch * steps
    if not (steps == 12 and origin < end <= config["optimization"]["epochs"] * steps):
        raise ValueError("segment must start at the saved cursor and end within the child horizon")
    target_pause = args.stop_epoch < config["optimization"]["epochs"]
    config["runtime"]["device"] = args.device
    prepare_post_training_cuda_workspace(config)
    torch.set_num_threads(4)
    device = torch.device(args.device)
    workers = int(os.environ.get("PHYCOFLOW_TOPOLOGY_WORKERS", "4"))
    stop_requested = False

    def stop(*_):
        nonlocal stop_requested
        stop_requested = True

    handlers = {sig: signal.signal(sig, stop) for sig in (signal.SIGINT, signal.SIGTERM)}
    started = time()
    receipt = {"status": "failed", "run": str(run), "pid": os.getpid(), "test_locked": True,
               "start_unix": started, "start_step": origin, "target_epoch": args.stop_epoch,
               "config_sha256": config_hash, "program": str(Path(__file__).resolve()),
               "device": str(device), "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
               "topology_workers": workers, "torch": torch.__version__, "cuda": torch.version.cuda}
    try:
        if device.type != "cuda" or not os.environ.get("PHYCOFLOW_THEORY_REPAIR_GPU_LEASE_TOKEN"):
            raise ValueError("Round 1 CUDA lease required")
        torch.cuda.init()
        props = torch.cuda.get_device_properties(device)
        torch.cuda.reset_peak_memory_stats(device)
        receipt.update(hardware=props.name, capacity_bytes=props.total_memory,
                       device_uuid=str(getattr(props, "uuid", "recorded by enclosing lease")))
        atomic_json(args.output, receipt | {"status": "running"})
        run_post_training(config, case_dir=CASE, resume=run, capture_score_components=True,
            budget_stop_requested=lambda step, _: stop_requested
            or (target_pause and step >= end) or time() >= args.deadline_unix)
        torch.cuda.synchronize(device)
        path = run / "checkpoints/last.pt"
        step = load_project_checkpoint(path)["global_step"]
        if step < origin or step > end or digest(config_path) != config_hash:
            raise ValueError("trainer exceeded its segment or changed the saved configuration")
        occupied_until = time()
        timing = [row for row in rows(run / "logs/epoch_timing.jsonl") if origin < row["step"] <= step]
        history = [row for row in rows(run / "logs/history.jsonl") if origin < row["step"] <= step]
        coupled = [row for row in rows(run / "metrics/training_coupling.jsonl")
                   if origin < row["step"] <= step and row["accepted"]]
        visits = sum(len(row["sample_ids"]) for row in coupled)
        receipt.update(status="target_reached" if step == end else "budget_paused",
            actual_step=step, actual_epoch=step / steps, completed_new_epochs=step // steps - origin // steps,
            condition_visits=visits, train_dataset_pass_equivalents=visits/8000,
            checkpoint={"path": str(path), "sha256": digest(path)},
            peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
            peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
            timed_epochs=timing, training_update_seconds=sum((row.get("update_seconds") or 0)*row["batches"] for row in history),
            data_wait_seconds=sum((row.get("data_wait_seconds") or 0)*row["batches"] for row in history)
                if history and any(row.get("data_wait_seconds") is not None for row in history) else None,
            trainer_occupied_seconds=occupied_until-started)
        if step > origin and any(not (run / "logs" / f"loss_history.{suffix}").is_file()
                                 for suffix in ("png", "pdf")):
            raise ValueError("the trainer did not save pause or completion loss curves")
    except BaseException as exc:
        receipt.update(status="failed", error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)
        receipt.update(end_unix=time(), process_wall_seconds=time() - started)
        atomic_json(args.output, receipt)


def compare_resume(first, second, origin, members):
    import torch

    paths = [Path(item["run"]) for item in (first, second)]
    loaded = [torch.load(run / "checkpoints/last.pt", map_location="cpu", weights_only=False)
              for run in paths]
    states = [scientific_checkpoint_view(state) for state in loaded]
    for state in states:
        state["fork_origin"].pop("child_config_sha256", None)
    diff = differences(*states, path="rolling_checkpoint")
    definitions = [json.loads((run / "logs/recording_definitions.json").read_text()) for run in paths]
    diff += differences(*definitions, path="recording_definitions")
    columns = [column["name"] for column in definitions[0]["columns"]]
    hist = [rows(run / "logs/history.jsonl") for run in paths]
    for history in hist:
        tail = history[-2:]
        if (len(history) != origin//12 + 2 or [row["step"] for row in tail] != [origin+12, origin+24]
                or any(list(row) != columns or row["batches"] != 12
                    or row["scale_exhaustive_self_condition_leaves"] != 12*320
                    or row["scale_exhaustive_pair_condition_leaves"] != 12*640 for row in tail)):
            raise ValueError("history append order, exposure or completed epoch changed")
    diff += differences(*(scientific_history_view(history, definition)
                          for history, definition in zip(hist, definitions)), path="epoch_history")
    score_definitions = [json.loads((run / "logs/score_component_recording_definitions.json").read_text())
                         for run in paths]
    diff += differences(*score_definitions, path="score_component_recording_definitions")
    for name in ("logs/epoch_calibrated_pi_updates.jsonl", "logs/scalable_updates.jsonl",
                 "logs/score_components.jsonl", "metrics/training_coupling.jsonl"):
        journals = [[row for row in rows(run / name) if row["step"] > origin] for run in paths]
        if any([row["step"] for row in journal] != list(range(origin+1, origin+25)) for journal in journals):
            raise ValueError(f"incomplete saved-process append journal: {name}")
        if name.startswith("metrics/") and any(len(row["member_seeds"]) != members
                or len(row["sample_ids"]) != 64 or not row["accepted"] for journal in journals for row in journal):
            raise ValueError("training member law, condition counts or accepted updates changed")
        diff += differences(*journals, path=name)
    if diff:
        raise ValueError("resumed scientific state or recording differs: " + " | ".join(diff[:20]))
    return {"status": "matched", "checkpoint_sha256": [digest(run / "checkpoints/last.pt") for run in paths],
            "ordered_columns": columns, "recording_definitions_sha256": [digest(run / "logs/recording_definitions.json") for run in paths]}


def qualify(args):
    from phycoflow_reconstruction.training.fork_control import create_scale_fork

    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    started = time()
    receipt = {"status": "running", "test_locked": True, "start_unix": started, "attempts": {}}
    prefix = f"{CAMPAIGN}/runs/qualification/{args.name}"
    try:
        runs = {}
        stages = [
            ("Sampled_Incumbent_First", "sampled", 1, 4),
            ("Exhaustive_Continuous", "exhaustive", 2, 4),
            ("Exhaustive_Pause", "exhaustive", 1, 4),
            ("Exhaustive_Resume", "exhaustive", 2, 4),
            ("Sampled_Incumbent_Last", "sampled", 1, 4),
        ]
        if args.compare_shape_workers:
            stages.insert(1, ("Shape_Workers_First", "sampled", 1, 8))
            stages.insert(-1, ("Shape_Workers_Last", "sampled", 1, 8))
        for label, mode, delta, workers in stages:
            if label == "Exhaustive_Resume":
                run = runs["Exhaustive_Pause"]
            else:
                run = create_scale_fork(CASE, args.parent_run, parent_checkpoint=args.checkpoint,
                    parent_checkpoint_sha256=args.sha256, experiment_name=f"{prefix}_{label}",
                    start_epoch=args.start_epoch, end_epoch=args.start_epoch+3,
                    scale_additive_mode=mode, device=args.device)
            runs[label] = run
            stage = output / f"{label}.json"
            command = [sys.executable, str(Path(__file__).resolve()), "train", "--run", str(run),
                       "--device", args.device, "--stop-epoch", str(args.start_epoch+delta),
                       "--output", str(stage), "--deadline-unix", str(args.deadline_unix)]
            with (output / f"{label}.log").open("x") as log:
                subprocess.run(command, env={**os.environ, "PHYCOFLOW_TOPOLOGY_WORKERS": str(workers)},
                               stdout=log, stderr=subprocess.STDOUT, check=True)
            info = json.loads(stage.read_text())
            expected_epochs = 2 if label == "Exhaustive_Continuous" else 1
            if (info["status"] != "target_reached" or len(info["timed_epochs"]) != expected_epochs
                    or any(not item["complete_epoch_duration"]
                    or item["accepted_updates"] != 12 for item in info["timed_epochs"])):
                raise ValueError(f"qualification did not complete the requested matched epoch: {label}")
            receipt["attempts"][label] = info
            atomic_json(output / "receipt.json", receipt)
        attempts = receipt["attempts"]
        if len({item["pid"] for item in attempts.values()}) != len(stages):
            raise ValueError("qualification stages must run in distinct fresh processes")
        receipt["resume_parity"] = compare_resume(attempts["Exhaustive_Continuous"],
            attempts["Exhaustive_Resume"], args.start_epoch*12, args.members)
        coupling = []
        for run in runs.values():
            path = run / "metrics/training_coupling.jsonl"
            coupling.append([row for row in rows(path) if args.start_epoch*12 < row["step"] <= (args.start_epoch+1)*12])
        if len(coupling[0]) != 12 or any(value != coupling[0] for value in coupling[1:]):
            raise ValueError("conditions, observation, endpoints or draws differ in matched timing epochs")
        def times(keys, name):
            return [attempts[key]["timed_epochs"][0][name] for key in keys]

        sampled_keys = ("Sampled_Incumbent_First", "Sampled_Incumbent_Last")
        exhaustive_keys = ("Exhaustive_Continuous", "Exhaustive_Pause")
        sampled = times(sampled_keys, "train_seconds")
        exhaustive = times(exhaustive_keys, "train_seconds")
        receipt.update(status="completed", matched_coupling=True,
            sampled_seconds_per_train_epoch=sampled, exhaustive_seconds_per_train_epoch=exhaustive,
            sampled_seconds_per_complete_epoch=times(sampled_keys, "wall_seconds"),
            exhaustive_seconds_per_complete_epoch=times(exhaustive_keys, "wall_seconds"),
            exhaustive_relative_epoch_cost=mean(exhaustive)/mean(sampled)-1,
            timing_scope="12 accepted actions including data wait; epoch wall and pause, checkpoint and plot work recorded by stage")
        if args.compare_shape_workers:
            worker_keys = ("Shape_Workers_First", "Shape_Workers_Last")
            incumbent = times(sampled_keys, "wall_seconds")
            candidate = times(worker_keys, "wall_seconds")
            receipt["shape_worker_cost"] = {
                "four_workers_complete_epoch_seconds": incumbent,
                "eight_workers_complete_epoch_seconds": candidate,
                "complete_epoch_reduction_fraction": 1 - mean(candidate)/mean(incumbent),
                "epochs_clear_observed_variability": max(candidate) < min(incumbent),
            }
    except BaseException as exc:
        receipt.update(status="failed", error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        receipt.update(end_unix=time(), wall_seconds=time() - started)
        atomic_json(output / "receipt.json", receipt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    trainer = modes.add_parser("train")
    trainer.add_argument("--run", type=Path, required=True)
    trainer.add_argument("--stop-epoch", type=int, required=True)
    audit = modes.add_parser("qualify")
    audit.add_argument("--parent-run", type=Path, required=True)
    audit.add_argument("--checkpoint", type=Path, required=True)
    audit.add_argument("--sha256", required=True)
    audit.add_argument("--name", required=True)
    audit.add_argument("--start-epoch", type=int, required=True)
    audit.add_argument("--members", type=int, choices=(1, 2), required=True)
    audit.add_argument("--compare-shape-workers", action="store_true")
    for mode in (trainer, audit):
        mode.add_argument("--output", type=Path, required=True)
        mode.add_argument("--device", default="cuda:0")
        mode.add_argument("--deadline-unix", type=float, required=True)
    args = parser.parse_args()
    (train if args.mode == "train" else qualify)(args)
