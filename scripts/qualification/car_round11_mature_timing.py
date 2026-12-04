#!/usr/bin/env python3
"""Balanced independently restored Base300 complete epochs; no historical writes."""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from copy import deepcopy
from pathlib import Path

CODE = Path(__file__).resolve().parents[2]
ROOT = Path(os.environ.get("CAR_REPO_ROOT", CODE)).resolve()
sys.path[:0] = [str(CODE / "src"), str(CODE)]
from phycoflow_reconstruction.evaluation.adaptive_campaign import atomic_json
from scripts.posttraining.prepare_car_round10 import check, ref
from scripts.posttraining.prepare_car_round11 import campaign_path
from scripts.posttraining.run_car_round9 import execution_environment


def completed_epoch_evidence(run, origin, final):
    """Validate the existing complete-epoch and PI logs, without GPU access."""
    paths = {name: Path(run) / "logs" / filename for name, filename in (
        ("timing", "epoch_timing.jsonl"), ("actions", "epoch_calibrated_pi_updates.jsonl"),
        ("history", "history.jsonl"))}
    rows = {name: [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
            for name, path in paths.items()}
    timing, actions, history = rows["timing"], rows["actions"], rows["history"]
    active_actions = sum(bool(row.get("multipliers_before"))
        and all(math.isfinite(float(value)) for value in row["multipliers_before"])
        and any(float(value) != 0 for value in row["multipliers_before"]) for row in actions)
    if (len(timing) != 1 or timing[0]["step"] != origin+12 or timing[0]["timed_updates"] != 12
            or timing[0].get("accepted_updates") != 12 or not timing[0]["complete_epoch_duration"]
            or [row.get("step") for row in actions] != list(range(origin+1, origin+13))
            or active_actions != 12 or len(history) != 1
            or history[0].get("step") != origin+12 or history[0].get("batches") != 12
            or not history[0].get("epoch_complete")
            or history[0].get("round7_active_field_row_fraction") != 1.0
            or history[0].get("finite_counts", {}).get("constraint_gradient_norm") != 12
            or not math.isfinite(float(history[0].get("constraint_gradient_norm") or 0))
            or float(history[0].get("constraint_gradient_norm") or 0) <= 0
            or final["global_step"] != origin+12 or final["external_policy"]["completed_updates"] != origin+12
            or final["scalable_runtime"]["step"] != origin+12):
        raise ValueError("a complete 12-action mature epoch with active field feedback is required")
    return {"epoch_timing": timing[0], "actions_with_active_field_gradient": 12,
        "pre_action_feedback_actions": active_actions, "active_field_row_fraction": 1.0,
        "constraint_gradient_finite_count": 12, "recorded_constraint_gradient_norm": history[0]["constraint_gradient_norm"],
        "complete_epoch_evidence": {name: ref(path) for name, path in paths.items()}}


def worker(args):
    import torch
    import yaml

    from phycoflow_reconstruction.training.post_training import run_post_training
    from phycoflow_reconstruction.training.run_store import RunStore, load_project_checkpoint
    from phycoflow_reconstruction.training.scalable_fitting import _digest

    campaign = campaign_path(args.campaign)
    inputs = json.loads((campaign / "sources/inherited_inputs.json").read_text())
    parent = Path(inputs["mature_run"])
    checkpoint_path = check(inputs["mature_checkpoint"])
    cfg = yaml.safe_load(check(inputs["mature_saved_config"]).read_text())
    checkpoint = load_project_checkpoint(checkpoint_path)
    origin = int(checkpoint["global_step"])
    if (origin != 300*12 or checkpoint["external_policy"]["completed_updates"] != origin
            or checkpoint["scalable_runtime"]["step"] != origin
            or checkpoint["training_monitor"]["step"] != origin
            or checkpoint["training_monitor"]["batch_count"] != 0):
        raise ValueError("literal mature Base300 model/Adam/PI/sampler epoch boundary required")
    # Both methods use exactly the parent's 10% objective and learned PI state.
    cfg["optimization"]["multitask"]["coherence_aggregation"]["family_vjp"] = args.method
    cfg["runtime"]["device"] = args.device
    cfg["output"]["experiment_name"] = f"coherence_adaptive_repair/round_11/runs/qualification/{args.name}_{args.label}"
    torch.set_num_threads(4)
    run = run_post_training(cfg, case_dir=ROOT / "cases/turbulent_combustion", prepare_only=True)
    store = RunStore.resume(run, cfg)
    manifest = json.loads((run / "run_manifest.json").read_text())
    core = torch.load(run / "artifacts/scalable_coherence.pt", map_location="cpu", weights_only=True)
    old_core = torch.load(parent / "artifacts/scalable_coherence.pt", map_location="cpu", weights_only=True)
    def frozen(value):
        selected = {key: deepcopy(value[key]) for key in ("state_bank", "shape_artifact", "priorities", "units", "active", "adaptive_bank") if key in value}
        selected["shape_artifact"]["provenance"].pop("config_sha256", None)
        return selected
    if (_digest(frozen(core)) != _digest(frozen(old_core))
            or checkpoint["family_scales"] != manifest["coherence_family_scales"]):
        raise ValueError("isolated preparation changed frozen observer values or family scales")
    checkpoint["scalable_runtime"]["provenance"] = deepcopy(core["provenance"])
    checkpoint["scalable_runtime"]["artifact_sha256"] = core["sha256"]
    checkpoint["coherence_calibration_sha256"] = manifest["coherence_calibration_sha256"]
    checkpoint["config_sha256"] = store.config_hash
    checkpoint["fork_origin"] = {"parent_run": str(parent), "parent_checkpoint_sha256": inputs["mature_checkpoint"]["sha256"],
        "absolute_step": origin, "scientific_transition": "round11_exact_executor_timing_only"}
    store.save_checkpoint("last", checkpoint)
    store.update_manifest(fork_origin=checkpoint["fork_origin"])
    store.set_status("fork_initialized", global_step=origin, reporting_epoch=0, absolute_reporting_epoch=300)
    torch.cuda.reset_peak_memory_stats(args.device)
    started = time.time()
    stop_at = float(os.environ["CAR_ROUND11_LEASE_STOP_AT"])
    run = run_post_training(cfg, case_dir=ROOT / "cases/turbulent_combustion", resume=run,
        budget_stop_requested=lambda step, _: step >= origin+12 or time.time() >= stop_at,
        capture_score_components=True)
    final = load_project_checkpoint(run / "checkpoints/last.pt")
    evidence = completed_epoch_evidence(run, origin, final)
    atomic_json(args.output, dict(schema="car_round11_mature_epoch_v1", status="completed", label=args.label,
        method=args.method, run=str(run), parent_checkpoint=inputs["mature_checkpoint"], **evidence,
        wall_seconds=time.time()-started,
        peak_allocated_bytes=torch.cuda.max_memory_allocated(args.device),
        peak_reserved_bytes=torch.cuda.max_memory_reserved(args.device),
        execution_environment=execution_environment(torch, args.device), test_locked=True))


def orchestrate(args):
    if not os.environ.get("CAR_ROUND11_LEASE_TOKEN"):
        raise ValueError("mature timing requires the Round 11 preparation lease")
    campaign = campaign_path(args.campaign)
    if not args.output.resolve().is_relative_to(campaign / "operations"):
        raise ValueError("timing receipts must belong to R11 operations")
    args.output.mkdir(parents=True, exist_ok=False)
    inputs = json.loads((campaign / "sources/inherited_inputs.json").read_text())
    started = time.time()
    receipt = {"schema": "car_round11_mature_timing_v1", "status": "failed", "attempts": [], "test_locked": True,
        "scope": "two restored complete epochs per executor in balanced order; identical historical Base300 10% objective and state",
        "parent_checkpoint": inputs["mature_checkpoint"], "start_unix": started}
    try:
        for index, method in enumerate(("factored", "joint_selected_family_field", "joint_selected_family_field", "factored"), 1):
            label = f"Epoch_{index:02d}_{method}"
            output = args.output / f"{label}.json"
            command = [sys.executable, str(Path(__file__).resolve()), "--worker", "--campaign", str(campaign),
                "--output", str(output), "--name", args.name, "--device", args.device, "--label", label, "--method", method]
            with (args.output / f"{label}.log").open("x") as log:
                subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
            receipt["attempts"].append(json.loads(output.read_text()))
        keys = ("step", "sample_ids", "observation_sha256", "query_sha256", "member_seeds",
                "first_member_generator_state_sha256", "field_complement_sha256")
        coupling = []
        for row in receipt["attempts"]:
            rows = [json.loads(line) for line in (Path(row["run"]) / "metrics/training_coupling.jsonl").read_text().splitlines() if line.strip()]
            if len(rows) != 12:
                raise ValueError("exactly twelve coupled action records required")
            coupling.append([{key: item.get(key) for key in keys} for item in rows])
        if any(rows != coupling[0] for rows in coupling[1:]):
            raise ValueError("restored condition/query/observation/member/complement coupling differs")
        check(inputs["mature_checkpoint"])
        means = {method: sum(row["epoch_timing"]["wall_seconds"] for row in receipt["attempts"] if row["method"] == method)/2
                 for method in ("factored", "joint_selected_family_field")}
        receipt.update(status="completed", matched_coupling=True, parent_checkpoint_unchanged=True,
            mean_complete_epoch_seconds=means,
            measured_epoch_reduction_fraction=1-means["joint_selected_family_field"]/means["factored"])
    except BaseException as exc:
        receipt.update(error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        receipt.update(end_unix=time.time(), wall_seconds=time.time()-started)
        atomic_json(args.output / "receipt.json", receipt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--label")
    parser.add_argument("--method", choices=("factored", "joint_selected_family_field"))
    args = parser.parse_args()
    (worker if args.worker else orchestrate)(args)


if __name__ == "__main__":
    main()
