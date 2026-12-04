#!/usr/bin/env python3
"""Prepare DATA2-owned Round 11 recipes and exact inherited evidence; CPU only."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from copy import deepcopy
from pathlib import Path

CODE = Path(__file__).resolve().parents[2]
ROOT = Path(os.environ.get("CAR_REPO_ROOT", CODE)).resolve()
sys.path[:0] = [str(CODE / "src"), str(CODE)]
import yaml

from phycoflow_reconstruction.config.validate import validate_config
from phycoflow_reconstruction.evaluation.adaptive_campaign import atomic_json
from scripts.posttraining.prepare_car_round10 import check, ref, scientific_refs

RECIPES = {"Progressive100_MemberMSE05_BaseShape": .05,
           "Progressive100_MemberMSE03_BaseShape": .03}
EXECUTORS = ("factored", "joint_selected_family_field")
STORAGE = Path("/data2/wanglz/PhyCoFlow-MultiFieldReconstruction")
LOGICAL = ROOT / "cases/turbulent_combustion/runs/coherence_adaptive_repair/round_11"


def campaign_path(path, *, existing=True):
    storage = STORAGE.resolve(strict=True)
    parent = path.parent.resolve(strict=True)
    if not parent.is_relative_to(storage) or not os.path.ismount("/data2"):
        raise ValueError("campaign parent must resolve to the mounted DATA2 project")
    resolved = path.resolve(strict=existing)
    if resolved != LOGICAL.resolve(strict=False):
        raise ValueError("use the declared stable Round 11 case path")
    if not resolved.is_relative_to(storage):
        raise ValueError("Round 11 cannot fall back to HOME storage")
    if not os.access(parent, os.W_OK):
        raise PermissionError("DATA2 campaign parent is not writable")
    return resolved


def validate_recipe(cfg):
    validate_config(cfg)
    opt = cfg["optimization"]
    coh = cfg["coherence"]
    budget = opt["multitask"]["fidelity_budget"]
    pi = opt["multitask"]["external_policy"]["lagrangian"]
    agg = opt["multitask"]["coherence_aggregation"]
    scalable = coh["scalable_anchored_coherence"]
    if (opt["epochs"] != 300 or opt["batch_size"] != 64 or opt["steps_per_epoch"] != 12
            or opt["train_fraction"] != 1.0 or opt["sampling"] != "full_pass"
            or coh["compute_budget"]["batch_size"] != 64 or cfg["rollout"]["steps"] != 4
            or coh["families"]["global_distribution"]["conditional_draws"] != 2
            or coh["families"]["multiscale_spectrum"]["objective"]["conditional_draws"] != 2
            or budget["metric"] != "physical_member_mse_model_units"
            or budget["relative_increase"] not in RECIPES.values()
            or budget.get("absolute_allowance", 0) != 0
            or budget["rotating_complement"]["points"] != 512
            or pi["control_schedule"] != "epoch_smoothstep" or pi["control_release_epochs"] != 100
            or pi["epoch_calibrated_pi"]["steps_per_epoch"] != 12
            or opt["lr_warmup"]["epochs"] != 50 or opt["lr"] != 5e-5
            or cfg["runtime"]["seed"] != 47 or cfg["runtime"]["plot_every_steps"] != 10
            or scalable["reference_seed"] != 47
            or scalable["shape_mixture"]["location_coefficient"] != 0
            or agg["method"] != "torchjd_config" or agg["family_vjp"] not in EXECUTORS):
        raise ValueError("configuration differs from the declared Round 11 scientific recipe")


def configured(inherited, name, executor):
    cfg = deepcopy(inherited)
    cfg["optimization"]["epochs"] = 300
    cfg["optimization"]["multitask"]["fidelity_budget"]["relative_increase"] = RECIPES[name]
    cfg["optimization"]["multitask"]["coherence_aggregation"]["family_vjp"] = executor
    cfg["runtime"]["plot_every_steps"] = 10
    cfg["checkpointing"].update(every_epochs=25, epochs=[50, 100, 300, 500, 1000], panel_milestones_only=True)
    cfg["output"]["experiment_name"] = f"coherence_adaptive_repair/round_11/runs/formal/{name}"
    validate_recipe(cfg)
    return cfg


def prepare(args):
    campaign = campaign_path(args.campaign, existing=False)
    if campaign.exists():
        raise FileExistsError("Round 11 campaign already exists; preserve its immutable preparation")
    free = shutil.disk_usage(campaign.parent).free
    if free < 100 * 1024**3:
        raise ValueError("less than 100 GiB free on DATA2; do not launch")
    parent = campaign.parent
    previous = parent / "round_10"
    old_receipt = json.loads((previous / "configs/Progressive100_BaseShape.json").read_text())
    old_path = check(old_receipt["config"])
    inherited = yaml.safe_load(old_path.read_text())
    refs = scientific_refs(inherited)
    if refs["source_checkpoint"]["sha256"] != "2d1da713538f6e9613560f3a7eb4a9df2a95d1ad1f56dd11a1a8a4f9ef65050c":
        raise ValueError("literal SOURCE differs from Round 11 workplan")
    old_attempt = previous / "assessment/Progressive100_BaseShape_Epoch300_Primary_v1"
    old_plan = json.loads((old_attempt / "plan.json").read_text())
    mature = check(old_plan["original_training_checkpoint"])
    mature_run = mature.parent.parent
    validation_path = parent / "round_2/configs/panels/validation.json"
    train_path = parent / "round_2/configs/panels/train.json"
    validation, train = (json.loads(path.read_text()) for path in (validation_path, train_path))
    if (validation["sample_ids"] != [f"trajectory_000000:{index}" for index in range(8000, 8100)]
            or len(train["sample_ids"]) != 800 or len(set(train["sample_ids"])) != 800):
        raise ValueError("exact VALIDATION100 and TRAIN800 panels required")
    risk = json.loads(check(refs["training_law"]).read_text())["risk_reference_panel"]
    draws = check(risk["draw_manifest"])
    startup_source = previous / "assessment/Source_TRAIN800_v1/result.json"
    startup = json.loads(startup_source.read_text())
    if (risk["sample_count"] != 800 or risk["members"] != 2 or startup["status"] != "completed"
            or startup["binding"]["manifest_sha256"] != risk["draw_manifest"]["sha256"]):
        raise ValueError("original J2 startup manifest and cached SOURCE must match")
    configs = {}
    for name in RECIPES:
        configs[name] = configured(inherited, name, args.executor)
    campaign.mkdir()
    for group in ("configs", "operations", "sources", "runs/formal", "runs/qualification", "artifacts",
                  "assessment", "reports", "cache", "_bk"):
        (campaign / group).mkdir(parents=True)
    matrix = {"schema": "car_round11_run_matrix_v1", "arms": {}, "steps_per_epoch": 12,
        "validation_count": 100, "validation_members": 4, "checkpoint_ages": [100, 300, 500, 1000],
        "initial_endpoint_epoch": 300, "maximum_selected_endpoint_epoch": 1000,
        "max_selected_continuations": 1, "test_locked": True}
    for name, cfg in configs.items():
        path = campaign / "configs" / f"{name}.yaml"
        with path.open("x") as stream:
            yaml.safe_dump(cfg, stream, sort_keys=False)
        matrix["arms"][name] = {"config": ref(path), "shape": "BaseShape", "initial_age": 0,
            "final_age": 300, "maximum_selected_age": 1000, "relative_member_mse_allowance": RECIPES[name]}
    atomic_json(campaign / "configs/run_matrix.json", matrix)
    banks = {}
    for label, path in {
        "SOURCE_VALIDATION100": Path(old_plan["source_baseline"]["path"]),
        "SOURCE_TRAIN800_J4": parent / "round_7/assessment/SOURCE_Baseline_TRAIN800_v1/baseline.json",
        "SOURCE_TRAIN800_J2": startup_source,
        "R9_StaticBase300": parent / "round_9/assessment/StaticBudget_BaseShape_Epoch300_StaticMain_v2/plan.json",
        "R9_StaticBase500": parent / "round_9/assessment/StaticBudget_BaseShape_Epoch500_StaticMain_v2/plan.json",
        **{f"R10_Base{epoch}": previous / f"assessment/Progressive100_BaseShape_Epoch{epoch}_{suffix}_v1/plan.json"
           for epoch, suffix in ((300, "Primary"), (500, "Primary"), (1000, "Extension"))},
    }.items():
        banks[label] = ref(path)
    provenance = {"schema": "car_round11_inherited_inputs_v1", "scientific_inputs": refs,
        "historical_base_config": ref(old_path), "historical_recipe": ref(previous / "configs/Progressive100_BaseShape.json"),
        "mature_run": str(mature_run), "mature_checkpoint": ref(mature), "mature_saved_config": ref(mature_run / "resolved_config.yaml"),
        "validation_panel": ref(validation_path), "train_complete_panel": ref(train_path),
        "startup_risk_panel": risk, "startup_draw_manifest": ref(draws), "startup_source": ref(startup_source),
        "historical_banks": banks, "test_locked": True}
    atomic_json(campaign / "sources/inherited_inputs.json", provenance)
    atomic_json(campaign / "operations/runtime_gpu0.json", {"schema": "car_round11_runtime_v1",
        "cuda_visible_devices": "0", "purpose": "Runtime device selection only; no UUID restriction."})
    atomic_json(campaign / "operations/preparation.json", {"schema": "car_round11_cpu_preparation_v1",
        "created_unix": time.time(), "campaign": str(campaign), "logical_campaign": str(LOGICAL), "data2_free_bytes": free,
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=CODE, text=True).strip(),
        "python": sys.executable, "executor": args.executor, "gpu_work_launched": False,
        "test_locked": True, "matrix": ref(campaign / "configs/run_matrix.json")})
    atomic_json(campaign / "operations/forecast.json", {"schema": "car_round11_forecast_v1",
        "inclusive_gpu_hours": 48, "planning_seconds_per_epoch": 95, "initial_epochs_each": 300,
        "maximum_selected_epoch": 1000, "largest_learning_epochs": 1300, "learning_gpu_hours": 1300*95/3600,
        "shared_preparation_gpu_hours": 6, "assessment_gpu_hours": 2, "reserve_gpu_hours": 48-6-2-1300*95/3600,
        "cpu_scoring_workers": 2, "library_threads_per_worker": 2, "added_evaluation_wall_target_hours": 1300*95/3600*.2,
        "cpu_tail_reserve_hours": 2, "costs_are_forecasts": True, "test_locked": True})
    (campaign / "README.md").write_text("# Round 11 campaign\n\nPrepared only; no GPU work launched by preparation. The reviewed protocol is `UpdatePlans/_Plans/Coherence_Adaptive_Repair/Round_11/WORKPLAN.md`.\n\n`configs/run_matrix.json` owns the two fresh SOURCE recipes through epoch 300. Only one coordinator-selected recipe may continue through 500 and at most 1000. `sources/inherited_inputs.json` binds the literal SOURCE, mature checkpoint, separate J2 startup and J4 complete panels, and cached historical banks. `operations/forecast.json` forecasts the inclusive 48-hour envelope; `operations/gpu_ledger.json` records actual leases when execution begins.\n\nUse `Round11_Luna_RunMonitor`, model `gpt-6-luna`, reasoning `low`, following the mandatory monitoring policy in `AGENTS.md`. Schedule startup bank/review notifications near epochs 50 (1.32 h), 100 (2.64 h) and 300 (7.92 h) from each fresh launch. The selected continuation reviews are near age 500 (5.28 h after age 300) and 1000 (18.47 h after age 300), adjusted from scheduled observations and assessment time. No primary polling.\n\nRetain all named attempts, failed receipts, complete logs and ten-epoch PDF/PNG curves. Generated payloads stay on DATA2. TEST remains locked.\n")
    print(campaign / "configs/run_matrix.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, default=LOGICAL)
    parser.add_argument("--executor", choices=EXECUTORS, default="factored")
    prepare(parser.parse_args())


if __name__ == "__main__":
    main()
