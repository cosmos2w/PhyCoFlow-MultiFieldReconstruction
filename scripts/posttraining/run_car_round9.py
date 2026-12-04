#!/usr/bin/env python3
"""Prepare or run the bounded Round 9 matrix using the existing trainer.

Controls resume byte-preserved copies of Round 8 runs. Scheduled arms start at
SOURCE. No command in this driver admits a trajectory beyond 500 epochs.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path

CODE = Path(__file__).resolve().parents[2]
ROOT = Path(os.environ.get("CAR_REPO_ROOT", CODE)).resolve()
sys.path[:0] = [str(CODE / "src"), str(CODE)]
from phycoflow_reconstruction.evaluation.adaptive_campaign import atomic_json, digest

SHAPES = ("BaseShape", "SpatialShape")
PRIMARY_ARMS = tuple(f"{budget}_{shape}" for shape in SHAPES for budget in ("StaticBudget", "ProgressiveBudget"))
ARMS = PRIMARY_ARMS + tuple(f"SecondSeed_{name}" for name in PRIMARY_ARMS)
PROBE_AGES = (25, 50, 75, 100, 150, 200, 250, 300, 350, 400, 450, 500)


@contextmanager
def arm_writer(campaign, arm):
    """Hold one arm lock across all child stages, including on other devices."""
    lock_path = campaign / "operations/locks" / f"{arm}.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    inherited = os.environ.get("CAR_ROUND9_ARM_LOCK_FD")
    if inherited is not None:
        descriptor = int(inherited)
        opened, expected = os.fstat(descriptor), lock_path.stat()
        if (opened.st_dev, opened.st_ino) != (expected.st_dev, expected.st_ino):
            raise ValueError("inherited arm writer lock does not match the requested arm")
        # The descriptor is passed from the trajectory's locked open file.
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield descriptor
        return
    with lock_path.open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(f"another writer owns arm {arm}") from exc
        try:
            yield stream.fileno()
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def lease_stop_at():
    deadline = float(os.environ["CAR_ROUND9_LEASE_DEADLINE"])
    return float(os.environ.get("CAR_ROUND9_LEASE_STOP_AT", deadline - 180.0))


def execution_environment(torch, device):
    """Identify the current worker, leaving historical environment files intact."""
    receipt = CODE / "execution_receipt.json"
    return {
        "python_executable": sys.executable,
        "python_version": sys.version,
        "torch_version": str(torch.__version__),
        "cuda_runtime_version": torch.version.cuda,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "runtime_device": str(device),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "deterministic_warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "code_root": str(CODE),
        "execution_receipt": ref(receipt) if receipt.is_file() else None,
    }


def ref(path):
    path = Path(path).resolve(strict=True)
    return {"path": str(path), "sha256": digest(path)}


def checked(item):
    path = Path(item["path"])
    if ref(path) != item:
        raise ValueError(f"immutable input changed: {path}")
    return path


def matrix_path_for_arm(campaign, arm, requested=None, *, output=False):
    """Use only the campaign's ordinary, arm-appropriate frozen matrices."""
    configs = (campaign / "configs").resolve(strict=True)
    is_second_seed = arm.startswith("SecondSeed_")
    default = "run_matrix_second_seed.json" if is_second_seed else "run_matrix.json"
    path = Path(requested) if requested is not None else configs / default
    name = path.name
    valid_name = (name.startswith("run_matrix_second_seed") and path.suffix == ".json"
                  if is_second_seed else name == "run_matrix.json")
    if path.parent.resolve(strict=True) != configs or not valid_name or path.is_symlink():
        raise ValueError("matrix must be an ordinary arm-appropriate JSON file in campaign configs")
    if output:
        if path.exists():
            raise FileExistsError(path)
    elif not path.is_file():
        raise FileNotFoundError(path)
    return configs / name


def configured_arm_output(campaign, arm, config):
    """Resolve the trainer's experiment directory inside its owned arm."""
    name = config["output"]["experiment_name"]
    if not isinstance(name, str) or not name or Path(name).is_absolute() or ".." in Path(name).parts:
        raise ValueError("configured output must be a relative directory inside this arm")
    output = (ROOT / "cases/turbulent_combustion/runs" / name).resolve()
    arm_root = (campaign / "runs/formal" / arm).resolve()
    if not output.is_relative_to(arm_root):
        raise ValueError("configured output must be a relative directory inside this arm")
    return output


def reusable_historical_probe(baseline, arm, run, checkpoint):
    """Reuse only the actual matched BaseShape-100 result, by literal identity."""
    if arm != "StaticBudget_BaseShape":
        return False
    try:
        import yaml

        from phycoflow_reconstruction.training.coherence_sampling import _conditional_draw_seed
        from phycoflow_reconstruction.training.source import source_checkpoint_path

        cfg_path = run / "resolved_config.yaml"
        if (baseline.get("schema") != "car_round9_train64_field_probe_v1"
                or baseline.get("status") != "completed" or baseline.get("test_locked") is not True
                or baseline.get("members") != 2 or baseline.get("reporting_epoch") != 100
                or baseline.get("checkpoint_sha256") != digest(checkpoint)
                or baseline.get("config_sha256") != digest(cfg_path) or not baseline.get("SOURCE")
                or not baseline.get("child")):
            return False
        cfg = yaml.safe_load(cfg_path.read_text())
        reference = cfg["optimization"]["multitask"]["fidelity_budget"]["reference_artifact"]
        if digest(Path(reference["path"])) != reference["sha256"]:
            return False
        frozen = json.loads(Path(reference["path"]).read_text())
        panel = frozen["risk_reference_panel"]
        manifest = panel["draw_manifest"]
        if digest(Path(manifest["path"])) != manifest["sha256"]:
            return False
        with Path(manifest["path"]).open() as stream:
            original = json.loads(stream.readline())
        binding = baseline["binding"]
        ratios = baseline["comparison"]["child_over_source"]
        required = ("observation_sha256", "prior_state_sha256", "rff_coefficients_sha256",
                    "normalizer_sha256", "native_points")
        return (panel["sample_count"] == 800 and panel["members"] == 2
                and original["count"] == 64 and len(panel["sample_ids"][:64]) == 64
                and original["sample_ids"] == panel["sample_ids"][:64] == binding["sample_ids"]
                and all(cfg[key] == frozen["binding"][key]
                        for key in ("observations", "rollout", "observation_consistency"))
                and binding["reference_sha256"] == reference["sha256"]
                and binding["manifest_sha256"] == manifest["sha256"]
                and binding["source_checkpoint_sha256"] == digest(source_checkpoint_path(cfg))
                and binding["selected_sha256"] == original["selected_sha256"]
                and binding["first_member_generator_state_sha256"] == original["first_member_generator_state_sha256"]
                and binding["second_member_seed"] == _conditional_draw_seed(int(original["rollout_seed"]), 1)
                and binding["field_order"] == panel["field_order"]
                and isinstance(ratios, list) and len(ratios) == len(panel["field_order"])
                and all(isinstance(value, (int, float)) and math.isfinite(value) for value in ratios)
                and binding["condition_batch_size"] == 4 and all(binding.get(key) for key in required))
    except (OSError, KeyError, TypeError, ValueError, yaml.YAMLError):
        return False


def preserve_checkpoint(source, destination):
    """Atomically retain the exact rolling checkpoint without replacing history."""
    source, destination = Path(source), Path(destination)
    expected = digest(source)
    if destination.exists():
        if digest(destination) != expected:
            raise ValueError(f"retained checkpoint differs from rolling state: {destination}")
        return destination
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=destination.parent, prefix=f".{destination.name}.",
                                         suffix=".tmp", delete=False) as output:
            temporary = Path(output.name)
            with source.open("rb") as saved:
                shutil.copyfileobj(saved, output)
            output.flush()
            os.fsync(output.fileno())
        if digest(temporary) != expected:
            raise ValueError("rolling checkpoint changed during snapshot copy")
        os.link(temporary, destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return destination


def prepare(args):
    import yaml

    from phycoflow_reconstruction.config.validate import validate_config

    campaign = args.campaign.resolve(strict=True)
    previous = campaign.parent.parent / "round_8" if campaign.parent.name == "_payloads" else campaign.parent / "round_8"
    manifest_path = campaign / "configs/run_matrix.json"
    if manifest_path.exists():
        raise FileExistsError(manifest_path)
    arms = {}
    for shape in SHAPES:
        prior_name = f"MemberMSE_{shape}"
        result_path = previous / f"operations/{prior_name}_Review100_v1.json"
        result = json.loads(result_path.read_text())
        if result.get("target_epoch") != 100 or result.get("global_step") != 1200 or not result.get("test_locked"):
            raise ValueError("control parent must be the immutable completed Round 8 age-100 endpoint")
        base = yaml.safe_load(checked(result["saved_config"]).read_text())
        checked(result["checkpoint"])
        budget = base["optimization"]["multitask"]["fidelity_budget"]
        if budget["relative_increase"] != .1 or budget["metric"] != "physical_member_mse_model_units":
            raise ValueError("retain the original 10% expected member-MSE contract")
        for prefix in ("StaticBudget", "ProgressiveBudget"):
            name = f"{prefix}_{shape}"
            cfg = deepcopy(base)
            if prefix == "ProgressiveBudget":
                cfg["optimization"]["multitask"]["external_policy"]["lagrangian"]["control_schedule"] = "lr_warmup_smoothstep"
                cfg["output"]["experiment_name"] = f"coherence_adaptive_repair/round_9/runs/formal/{name}"
                cfg["checkpointing"].update(every_epochs=25, epochs=[100, 200, 300, 400, 500], panel_milestones_only=True)
            # Static files retain every scientific value, including the saved
            # output name; an explicit fork path owns all new writes.
            cfg["runtime"]["plot_every_steps"] = 10
            validate_config(cfg)
            path = campaign / f"configs/{name}.yaml"
            with path.open("x") as stream:
                yaml.safe_dump(cfg, stream, sort_keys=False)
            arms[name] = {"config": ref(path), "shape": shape,
                "control_schedule": "fixed_10_percent" if prefix == "StaticBudget" else "lr_warmup_smoothstep",
                "initial_age": 100 if prefix == "StaticBudget" else 0, "final_age": 500,
                "additional_epochs": 400 if prefix == "StaticBudget" else 500,
                "parent_result": ref(result_path) if prefix == "StaticBudget" else None,
                "historical_run": result["run_dir"] if prefix == "StaticBudget" else None,
                "source_run": base["source_run"], "source_checkpoint": base["source_checkpoint"]}
    matrix = {"schema": "car_round9_run_matrix_v1", "arms": arms, "steps_per_epoch": 12,
        "main_additional_epochs": 1800, "second_seed_additional_epochs": 600,
        "qualification_epoch_ceiling": 30, "restart_reserve_epochs": 200,
        "additional_epoch_ceiling": 2630, "gpu_ceiling_seconds": 72*3600,
        "checkpoint_ages": [100, 200, 300, 400, 500], "validation_count": 100, "validation_members": 4,
        "train_probe_count": 64, "test_locked": True, "no_5000_epoch_launch": True}
    matrix["second_seed_selection_rule"] = ("At matched age300, prefer the fixed Shape package showing the clearest "
        "reduction of early per-field integrated drift with retained useful PH/relationship benefit. "
        "Report conflicting axes. If neither package shows a useful scheduled benefit, replicate the BaseShape "
        "startup contrast to assess that negative result; do not select only a favorable scalar.")
    atomic_json(manifest_path, matrix)
    for index in (0, 1):
        atomic_json(campaign / f"operations/runtime_gpu{index}.json",
            {"schema": "car_round9_execution_runtime_v1", "cuda_visible_devices": str(index),
                 "purpose": "runtime device selection only; not a scientific restriction"})
    print(manifest_path, flush=True)


def prepare_second_seed(args):
    import yaml

    from phycoflow_reconstruction.config.validate import validate_config

    campaign = args.campaign.resolve(strict=True)
    review = json.loads(args.review.read_text())
    if (review.get("matched_age") != 300 or review.get("selected_shape") not in SHAPES
            or not review.get("reason") or review.get("test_locked") is not True):
        raise ValueError("the paired age300 evidence and Shape-package selection reason are required")
    primary_path = campaign / "configs/run_matrix.json"
    matrix_path = matrix_path_for_arm(campaign, "SecondSeed_", getattr(args, "matrix", None), output=True)
    suffix = matrix_path.stem.removeprefix("run_matrix_second_seed")
    if any(character not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for character in suffix):
        raise ValueError("second-seed matrix suffix must use letters, numbers, underscores or hyphens")
    matrix = json.loads(primary_path.read_text())
    matrix["primary_matrix"] = ref(primary_path)
    shape = review["selected_shape"]
    for budget in ("StaticBudget", "ProgressiveBudget"):
        primary = f"{budget}_{shape}"
        name = f"SecondSeed_{primary}"
        if name in matrix["arms"]:
            raise FileExistsError(f"second seed already prepared: {name}")
        cfg = yaml.safe_load(checked(matrix["arms"][primary]["config"]).read_text())
        if args.seed == cfg["runtime"]["seed"]:
            raise ValueError("second training seed must differ from the primary seed")
        settings = cfg["coherence"].setdefault("scalable_anchored_coherence", {})
        settings["reference_seed"] = settings.get("reference_seed", cfg["runtime"].get("seed", 42))
        cfg["runtime"]["seed"] = args.seed
        cfg["optimization"]["epochs"] = 300
        cfg["checkpointing"].update(every_epochs=25, epochs=[100, 200, 300], panel_milestones_only=True)
        cfg["output"]["experiment_name"] = f"coherence_adaptive_repair/round_9/runs/formal/{name}"
        validate_config(cfg)
        path = campaign / f"configs/{name}{suffix}.yaml"
        with path.open("x") as stream:
            yaml.safe_dump(cfg, stream, sort_keys=False)
        matrix["arms"][name] = dict(matrix["arms"][primary], config=ref(path), initial_age=0,
            final_age=300, additional_epochs=300, parent_result=None, historical_run=None,
            training_seed=args.seed, selected_at_age=300, selection_review=ref(args.review))
    atomic_json(matrix_path, matrix)
    print(matrix_path, flush=True)


def fork_control(args):
    """Copy a terminal parent without changing saved config, columns or PI."""
    campaign = args.campaign.resolve(strict=True)
    with arm_writer(campaign, args.arm):
        return _fork_control(args, campaign)


def _fork_control(args, campaign):
    matrix = json.loads((campaign / "configs/run_matrix.json").read_text())
    arm = matrix["arms"][args.arm]
    if arm["initial_age"] != 100:
        raise ValueError("only an unchanged static control has a historical prefix")
    original = json.loads(checked(arm["parent_result"]).read_text())
    checked(original["checkpoint"])
    checked(original["saved_config"])
    source = Path(arm["historical_run"]).resolve(strict=True)
    target = campaign / f"runs/formal/{args.arm}/Round8_Epoch100_Continuation"
    if target.exists():
        raise FileExistsError(target)
    # One-time ownership check protects the terminal source, not a progress poll.
    from phycoflow_reconstruction.evaluation.adaptive_campaign import source_ownership
    ownership = source_ownership(source)
    if ownership:
        raise ValueError(f"parent has active users: {ownership}")
    shutil.copytree(source, target, symlinks=True)
    for relative in ("resolved_config.yaml", "logs/recording_definitions.json", "logs/history.jsonl",
                     "logs/epoch_calibrated_pi_updates.jsonl", "metrics/training_coupling.jsonl", "checkpoints/last.pt"):
        if digest(source / relative) != digest(target / relative):
            raise ValueError(f"control prefix copy differs: {relative}")
    prefix_checkpoint = preserve_checkpoint(target / "checkpoints/last.pt",
                                            target / "checkpoints/round9_epoch_100_rolling.pt")
    manifest_path = target / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest.update(parent_run=str(source), round9_arm=args.arm, historical_prefix_epochs=100,
                    round9_continuation=True)
    atomic_json(manifest_path, manifest)
    atomic_json(campaign / f"sources/{args.arm}_historical_prefix.json",
        {"schema": "car_round9_control_prefix_v1", "source_run": str(source), "continuation_run": str(target),
             "parent_result": arm["parent_result"], "checkpoint": original["checkpoint"],
             "continuation_checkpoint": ref(prefix_checkpoint),
             "copied_prefix_epochs": 100, "saved_config_unchanged": True, "original_untouched": True})
    print(target, flush=True)


def train(args):
    campaign = args.campaign.resolve(strict=True)
    with arm_writer(campaign, args.arm):
        return _train(args, campaign)


def _train(args, campaign):
    import torch
    import yaml

    from phycoflow_reconstruction.training.post_training import run_post_training
    from phycoflow_reconstruction.training.run_store import load_project_checkpoint

    token = os.environ.get("CAR_ROUND9_LEASE_TOKEN")
    if not token:
        raise ValueError("training requires an enclosing Round 9 resource lease")
    matrix_path = matrix_path_for_arm(campaign, args.arm, getattr(args, "matrix", None))
    matrix = json.loads(matrix_path.read_text())
    declaration = matrix["arms"][args.arm]
    cfg = yaml.safe_load(checked(declaration["config"]).read_text())
    if not 1 <= args.stop_epoch <= min(500, declaration["final_age"]):
        raise ValueError("no individual Round 9 trajectory may exceed its declared age or 500 epochs")
    start_step = 0
    if args.resume is not None:
        resolved = args.resume.resolve(strict=True)
        if not resolved.is_relative_to(campaign / "runs/formal" / args.arm):
            raise ValueError("resume must use this arm's Round 9 run; original Round 8 is immutable")
        saved = yaml.safe_load((resolved / "resolved_config.yaml").read_text())
        left, right = deepcopy(saved), deepcopy(cfg)
        left["runtime"].pop("device", None)
        right["runtime"].pop("device", None)
        if left != right:
            raise ValueError("saved control/candidate scientific settings differ from the prepared recipe")
        cfg = saved
        start_step = int(load_project_checkpoint(resolved / "checkpoints/last.pt")["global_step"])
    elif declaration["initial_age"]:
        raise ValueError("unchanged controls must resume the copied Round 8 state")
    else:
        output = configured_arm_output(campaign, args.arm, cfg)
        if output.exists() and (not output.is_dir() or any(output.iterdir())):
            raise ValueError("this arm already owns a run in the configured output; resume its saved trajectory")
    steps = matrix["steps_per_epoch"]
    if start_step >= args.stop_epoch * steps:
        raise ValueError("requested endpoint is already complete")
    exposures = args.stop_epoch - start_step / steps
    if exposures > float(os.environ["CAR_ROUND9_EPOCH_RESERVATION"]):
        raise ValueError("requested training exceeds the enclosing exposure reservation")
    if args.result.exists():
        raise FileExistsError(args.result)
    decision_path = campaign / "operations/startup_decision.json"
    decision = json.loads(decision_path.read_text())
    if decision.get("test_locked") is not True or decision.get("schedule_admitted") is not True:
        raise ValueError("bounded pre-validation startup diagnosis/decision is required")
    cfg["runtime"]["device"] = args.device
    requested = False

    def stop_signal(_sig, _frame):
        nonlocal requested
        requested = True

    signal.signal(signal.SIGTERM, stop_signal)
    signal.signal(signal.SIGINT, stop_signal)
    def stop(step, _run):
        return requested or step >= steps * args.stop_epoch or time.time() >= lease_stop_at()

    torch.set_num_threads(4)
    started = time.time()
    run = run_post_training(cfg, case_dir=ROOT / "cases/turbulent_combustion", resume=args.resume,
        budget_stop_requested=stop, capture_score_components=True)
    rolling = run / "checkpoints/last.pt"
    final_step = int(load_project_checkpoint(rolling)["global_step"])
    reached = final_step == steps * args.stop_epoch
    if reached:
        snapshot = run / f"checkpoints/round9_epoch_{args.stop_epoch:03d}_rolling.pt"
    else:
        lease_tag = hashlib.sha256(token.encode()).hexdigest()[:16]
        snapshot = run / f"checkpoints/round9_paused_{lease_tag}_step_{final_step:08d}_rolling.pt"
    checkpoint = preserve_checkpoint(rolling, snapshot)
    atomic_json(args.result, {"schema": "car_round9_training_result_v1", "arm": args.arm,
        "run_dir": str(run), "target_epoch": args.stop_epoch, "start_step": start_step, "global_step": final_step,
        "reporting_epoch": final_step / steps, "new_epoch_exposures": (final_step-start_step)/steps,
        "target_reached": reached, "disposition": "target_reached" if reached else "budget_paused",
        "checkpoint": ref(checkpoint), "saved_config": ref(run / "resolved_config.yaml"),
        "prepared_config": declaration["config"], "matrix": ref(matrix_path), "lease_token": token,
        "start_unix": started, "end_unix": time.time(), "test_locked": True,
        "execution_environment": execution_environment(torch, args.device),
        "memory": {"peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                    "peak_reserved_bytes": torch.cuda.max_memory_reserved()} if torch.cuda.is_available() else {}})
    print(args.result, flush=True)
    if not reached:
        raise RuntimeError("trajectory paused before the requested endpoint; preserve recovery state")


def trajectory(args):
    """Execute the declared probe/checkpoint cadence with existing CLI workers.

    This bounded sequence has one writer and no progress polling or task queue.
    Every segment reloads saved training state in a fresh process; assessments
    reuse their saved banks. CPU scoring is charged inside the enclosing lease.
    """
    campaign = args.campaign.resolve(strict=True)
    with arm_writer(campaign, args.arm) as lock_fd:
        return _trajectory(args, campaign, lock_fd)


def _trajectory(args, campaign, lock_fd):
    import yaml

    from phycoflow_reconstruction.training.run_store import load_project_checkpoint

    if not os.environ.get("CAR_ROUND9_LEASE_TOKEN"):
        raise ValueError("trajectory execution requires the inclusive Round 9 lease")
    matrix_path = matrix_path_for_arm(campaign, args.arm, getattr(args, "matrix", None))
    matrix = json.loads(matrix_path.read_text())
    declaration = matrix["arms"][args.arm]
    if not 1 <= args.stop_epoch <= min(500, declaration["final_age"]):
        raise ValueError("trajectory target exceeds its declared maximum")
    steps = int(matrix["steps_per_epoch"])
    if steps < 1 or matrix.get("test_locked") is not True:
        raise ValueError("a positive reporting clock and the TEST lock are required")
    source_baseline = ref(args.source_baseline)
    baseline = json.loads(checked(source_baseline).read_text())
    if (baseline.get("status") != "completed" or baseline.get("test_locked") is not True
            or baseline.get("members") != 2 or not baseline.get("binding") or not baseline.get("SOURCE")):
        raise ValueError("a completed matched TRAIN64/J2 SOURCE baseline is required before training")
    previous = None
    if args.continue_from:
        previous_path = args.continue_from.resolve(strict=True)
        if not previous_path.is_relative_to(campaign / "operations/trajectories" / args.arm):
            raise ValueError("continuation receipt must belong to this arm")
        previous = json.loads(previous_path.read_text())
        if (previous.get("schema") != "car_round9_trajectory_v2" or previous.get("arm") != args.arm
                or previous.get("source_baseline") != source_baseline or previous.get("matrix") != ref(matrix_path)
                or previous.get("test_locked") is not True):
            raise ValueError("continuation receipt differs from the arm, matrix or matched SOURCE baseline")
    prior_run = Path(previous["run_dir"]) if previous and previous.get("run_dir") else None
    resume = args.resume.resolve(strict=True) if args.resume else (prior_run.resolve(strict=True) if prior_run else None)
    if resume and (not resume.is_relative_to(campaign / "runs/formal" / args.arm)
                   or prior_run is not None and resume != prior_run.resolve(strict=True)):
        raise ValueError("continuation must use this arm's recorded Round 9 run")
    if declaration["initial_age"] and resume is None:
        raise ValueError("unchanged control requires its copied Round 8 state")
    if resume is None:
        config = yaml.safe_load(checked(declaration["config"]).read_text())
        output = configured_arm_output(campaign, args.arm, config)
        if output.exists() and (not output.is_dir() or any(output.iterdir())):
            raise ValueError("this arm already owns a run in the configured output; resume its saved trajectory")
    start_step = int(load_project_checkpoint(resume / "checkpoints/last.pt")["global_step"]) if resume else 0
    start_age = start_step / steps
    if (start_age < declaration["initial_age"] or start_age > args.stop_epoch
            or start_age > declaration["initial_age"] and previous is None):
        raise ValueError("resume requires an arm-bound previous trajectory receipt and a valid saved age")
    if previous and previous.get("latest_checkpoint"):
        latest = checked(previous["latest_checkpoint"])
        if resume is None or latest != (resume / "checkpoints/last.pt").resolve(strict=True):
            raise ValueError("saved checkpoint differs from the recorded continuation state")
    reserved = float(os.environ["CAR_ROUND9_EPOCH_RESERVATION"])
    if not math.isfinite(reserved) or reserved < 0 or args.stop_epoch - start_age > reserved:
        raise ValueError("entire trajectory exceeds the reserved additional exposures")
    if not args.name or any(character not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for character in args.name):
        raise ValueError("use a descriptive immutable execution name")
    if args.stop_epoch not in PROBE_AGES:
        raise ValueError("trajectory endpoint must use the declared observation cadence")
    output = campaign / f"operations/trajectories/{args.arm}/{args.name}"
    output.mkdir(parents=True, exist_ok=False)
    started = time.time()
    receipt = {"schema": "car_round9_trajectory_v2", "arm": args.arm, "start_age": start_age,
        "target_age": args.stop_epoch, "status": "running", "start_unix": started,
        "lease_token": os.environ["CAR_ROUND9_LEASE_TOKEN"], "stages": [], "test_locked": True,
        "start_step": start_step, "steps_per_epoch": steps,
        "matrix": ref(matrix_path),
        "training_in_flight": False, "training_segments": [],
        "source_baseline": source_baseline, "previous_trajectory": ref(args.continue_from) if previous else None,
        "milestones": deepcopy(previous.get("milestones", {})) if previous else {},
        "run_dir": str(resume) if resume else None,
        "latest_checkpoint": ref(resume / "checkpoints/last.pt") if resume else None}
    requested = False
    child = None
    def stop_signal(_signal, _frame):
        nonlocal requested
        requested = True
        if child is not None and child.poll() is None:
            try:
                child.send_signal(signal.SIGTERM)
            except ProcessLookupError:
                pass
    old_handlers = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)}

    def invoke(command, log, *, cpu=False):
        nonlocal child
        if requested or time.time() >= lease_stop_at():
            raise RuntimeError("trajectory stopped at a durable stage boundary")
        env = dict(os.environ, CAR_ROUND9_ARM_LOCK_FD=str(lock_fd))
        if cpu:
            env.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
        before = time.time()
        try:
            with log.open("x") as stream:
                child = subprocess.Popen([sys.executable, *map(str, command)], stdout=stream,
                    stderr=subprocess.STDOUT, env=env, pass_fds=(lock_fd,))
                code = child.wait()
        finally:
            if child is not None and child.poll() is None:
                child.send_signal(signal.SIGTERM)
                child.wait()
        receipt["stages"].append({"command": list(map(str, command)), "log": str(log),
            "seconds": time.time()-before, "cpu_inside_gpu_lease": cpu, "exit_code": code})
        child = None
        atomic_json(output / "receipt.json", receipt)
        if code:
            raise subprocess.CalledProcessError(code, command)

    def save():
        atomic_json(output / "receipt.json", receipt)

    def complete(record, age):
        if not record.get("probe"):
            return False
        if age in matrix["checkpoint_ages"] and not record.get("assessment"):
            return False
        return age != declaration["final_age"] or bool(record.get("tasks"))

    if previous:
        for age in PROBE_AGES:
            if age < declaration["initial_age"] or age >= start_age:
                continue
            record = receipt["milestones"].get(str(age))
            if not record or not complete(record, age):
                raise ValueError(f"earlier age {age} has unfinished stages; recover those before training")
        triggered = next((record for record in receipt["milestones"].values()
                          if record.get("emergency_review_required")), None)
        if triggered:
            if not args.review_decision:
                raise ValueError("a recorded field-deterioration review is required before continuing")
            decision = json.loads(args.review_decision.read_text())
            if decision.get("continue") is not True or not decision.get("reason") or decision.get("test_locked") is not True:
                raise ValueError("field review must record continuation, reason and TEST lock")
            triggered["emergency_review_required"] = False
            triggered["field_review"] = ref(args.review_decision)
    milestones = [age for age in PROBE_AGES if start_age < age <= args.stop_epoch]
    if start_age in PROBE_AGES:
        entry = receipt["milestones"].get(str(int(start_age)))
        if entry is not None and not complete(entry, int(start_age)):
            milestones.insert(0, int(start_age))
        elif entry is None and start_age == declaration["initial_age"] == 100:
            milestones.insert(0, 100)
        elif entry is None and previous:
            raise ValueError("saved milestone has no matching completed training receipt")
    signal.signal(signal.SIGTERM, stop_signal)
    signal.signal(signal.SIGINT, stop_signal)
    try:
        save()
        for age in milestones:
            record = receipt["milestones"].setdefault(str(age), {})
            historical = age == 100 and declaration["initial_age"] == 100
            if age > start_age and not record.get("training_result"):
                result = output / f"training_epoch_{age:03d}.json"
                segment_start = (int(load_project_checkpoint(resume / "checkpoints/last.pt")["global_step"])
                                 if resume else 0)
                command = [CODE / "scripts/posttraining/run_car_round9.py", "train", "--campaign", campaign,
                    "--arm", args.arm, "--stop-epoch", age, "--device", args.device, "--result", result]
                if getattr(args, "matrix", None) is not None:
                    command += ["--matrix", matrix_path]
                if resume:
                    command += ["--resume", resume]
                receipt.update(training_in_flight=True, pending_training_result=str(result))
                save()
                try:
                    invoke(command, output/f"training_epoch_{age:03d}.log")
                finally:
                    if result.is_file():
                        trained = json.loads(result.read_text())
                        if (trained.get("schema") != "car_round9_training_result_v1"
                                or trained.get("lease_token") != receipt["lease_token"]
                                or trained.get("arm") != args.arm or trained.get("test_locked") is not True
                                or trained.get("start_step") != segment_start
                                or type(trained.get("global_step")) is not int
                                or not segment_start <= trained["global_step"] <= age * steps
                                or not trained.get("run_dir")):
                            raise ValueError("training result cannot establish the executed segment")
                        resume = Path(trained["run_dir"]).resolve(strict=True)
                        if not resume.is_relative_to(campaign / "runs/formal" / args.arm):
                            raise ValueError("training result belongs to another arm")
                        saved = checked(trained["checkpoint"])
                        latest = ref(resume/"checkpoints/last.pt")
                        if digest(saved) != latest["sha256"]:
                            raise ValueError("training result differs from the latest checkpoint")
                        receipt.update(run_dir=str(resume), latest_checkpoint=latest,
                                       last_training_result=ref(result), training_in_flight=False,
                                       pending_training_result=None)
                        receipt["training_segments"].append(ref(result))
                        if trained.get("target_reached") is True and trained.get("global_step") == age * steps:
                            record.update(training_result=ref(result), checkpoint=trained["checkpoint"])
                        save()
                if not record.get("training_result"):
                    raise ValueError("training stopped before this milestone; resume from the saved checkpoint")
            elif historical and not record.get("checkpoint"):
                prefix = resume / "checkpoints/round9_epoch_100_rolling.pt"
                if digest(prefix) != digest(resume / "checkpoints/last.pt"):
                    raise ValueError("copied historical checkpoint differs from the continuation state")
                record["checkpoint"] = ref(prefix)
                record["historical_prefix"] = True
                save()
            checkpoint = checked(record["checkpoint"])
            if not record.get("probe"):
                if historical and reusable_historical_probe(baseline, args.arm, resume, checkpoint):
                    probe_path, probe_result = checked(source_baseline), baseline
                else:
                    probe = campaign / f"assessment/{args.arm}_TRAIN64_Epoch{age:03d}_{args.name}"
                    invoke([CODE / "scripts/posttraining/car_round9_train64_fields.py", "--run", resume,
                        "--checkpoint", checkpoint, "--source-baseline", args.source_baseline,
                        "--device", args.device, "--output", probe], output/f"train64_epoch_{age:03d}.log")
                    probe_path = probe / "result.json"
                    probe_result = json.loads(probe_path.read_text())
                if probe_result.get("status") != "completed" or probe_result.get("test_locked") is not True:
                    raise ValueError("fixed TRAIN64 field probe did not complete")
                ratios = probe_result["comparison"]["child_over_source"]
                if not ratios or not all(isinstance(value, (int, float)) and math.isfinite(value) for value in ratios):
                    raise ValueError("fixed TRAIN64 field ratios are invalid")
                record["probe"] = ref(probe_path)
                earlier = [(int(key), item) for key, item in receipt["milestones"].items()
                           if int(key) < age and item.get("probe")]
                if earlier:
                    previous_probe = json.loads(checked(max(earlier, key=lambda item: item[0])[1]["probe"]).read_text())
                    previous_ratios = previous_probe["comparison"]["child_over_source"]
                    if any(current > 1.25 and before > 1.25 and current > before
                           for current, before in zip(ratios, previous_ratios, strict=True)):
                        record["emergency_review_required"] = True
                        save()
                        raise RuntimeError("two scheduled fixed-panel field checks exceed 1.25 and worsen; review saved evidence before resuming")
                save()
            if age in matrix["checkpoint_ages"] and not record.get("assessment"):
                driver = CODE / "scripts/posttraining/assess_car_round9.py"
                attempt = (Path(record["assessment_attempt"]) if record.get("assessment_attempt") else
                           campaign / f"assessment/{args.arm}_Epoch{age:03d}_{args.name}")
                if historical:
                    invoke([driver, "reuse-control", "--campaign", campaign, "--arm", args.arm,
                            "--attempt", attempt], output/f"assessment_reuse_epoch_{age:03d}.log", cpu=True)
                    record.update(assessment_attempt=str(attempt), assessment=ref(attempt/"reused_control.json"))
                    save()
                else:
                    if not record.get("assessment_attempt"):
                        result = checked(record["training_result"])
                        invoke([driver, "prepare", "--campaign", campaign, "--training-result", result,
                                "--attempt", attempt], output/f"assessment_prepare_epoch_{age:03d}.log", cpu=True)
                        record["assessment_attempt"] = str(attempt)
                        save()
                    if not record.get("generation"):
                        generation_path = attempt / "generation_result.json"
                        existing = json.loads(generation_path.read_text()) if generation_path.is_file() else None
                        if not existing or existing.get("status") != "completed":
                            interrupted = existing is not None or any(
                                (attempt / f"{support}_bank").exists() for support in ("native", "selected")
                            )
                            if interrupted:
                                recovery = campaign / f"assessment/{args.arm}_Epoch{age:03d}_Recovery_{args.name}"
                                try:
                                    invoke([driver, "recover-generation", "--attempt", attempt,
                                            "--recovery-attempt", recovery, "--device", args.device],
                                           output/f"assessment_recover_epoch_{age:03d}.log")
                                finally:
                                    if (recovery / "plan.json").is_file():
                                        record["assessment_attempt"] = str(recovery)
                                        save()
                                attempt = recovery
                            else:
                                invoke([driver, "generate", "--attempt", attempt, "--device", args.device],
                                       output/f"assessment_generate_epoch_{age:03d}.log")
                        record["generation"] = ref(attempt/"generation_result.json")
                        save()
                    else:
                        checked(record["generation"])
                    invoke([driver, "score", "--attempt", attempt, "--threads", 2, "--allow-enclosed-cpu"],
                            output/f"assessment_score_epoch_{age:03d}.log", cpu=True)
                    record["assessment"] = ref(attempt/"round9_assessment.json")
                    save()
            if age == declaration["final_age"] and not record.get("tasks"):
                attempt = Path(record["assessment_attempt"])
                role = "seed_300" if args.arm.startswith("SecondSeed_") else "terminal"
                invoke([CODE / "scripts/posttraining/assess_car_round9.py", "tasks", "--attempt", attempt,
                        "--threads", 2, "--role", role, "--allow-enclosed-cpu"],
                       output/f"tasks_epoch_{age:03d}.log", cpu=True)
                record["tasks"] = ref(attempt/"round9_tasks.json")
                save()
            receipt.update(completed_age=age, run_dir=str(resume))
            save()
        finished = [int(key) for key, record in receipt["milestones"].items()
                    if complete(record, int(key))]
        if finished:
            receipt["completed_age"] = max(finished)
        receipt["status"] = "completed"
    except BaseException as exc:
        receipt.update(status="failed_or_paused", error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        receipt.update(end_unix=time.time(), seconds=time.time()-started)
        atomic_json(output / "receipt.json", receipt)
        for sig, handler in old_handlers.items():
            signal.signal(sig, handler)
    print(output / "receipt.json", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--campaign", type=Path, required=True)
    seed = commands.add_parser("prepare-second-seed")
    seed.add_argument("--campaign", type=Path, required=True)
    seed.add_argument("--review", type=Path, required=True)
    seed.add_argument("--seed", type=int, default=1729)
    seed.add_argument("--matrix", type=Path, help="new second-seed matrix in campaign configs")
    fork = commands.add_parser("fork-control")
    fork.add_argument("--campaign", type=Path, required=True)
    fork.add_argument("--arm", choices=ARMS, required=True)
    fit = commands.add_parser("train")
    fit.add_argument("--campaign", type=Path, required=True)
    fit.add_argument("--arm", choices=ARMS, required=True)
    fit.add_argument("--matrix", type=Path, help="frozen arm matrix in campaign configs")
    fit.add_argument("--stop-epoch", type=int, required=True)
    fit.add_argument("--resume", type=Path)
    fit.add_argument("--result", type=Path, required=True)
    fit.add_argument("--device", default="cuda:0")
    execute = commands.add_parser("trajectory")
    execute.add_argument("--campaign", type=Path, required=True)
    execute.add_argument("--arm", choices=ARMS, required=True)
    execute.add_argument("--matrix", type=Path, help="frozen arm matrix in campaign configs")
    execute.add_argument("--stop-epoch", type=int, required=True)
    execute.add_argument("--resume", type=Path)
    execute.add_argument("--source-baseline", type=Path, required=True)
    execute.add_argument("--name", required=True)
    execute.add_argument("--continue-from", type=Path,
                         help="previous trajectory receipt, including any unfinished stage")
    execute.add_argument("--review-decision", type=Path,
                         help="recorded decision after an emergency field-deterioration pause")
    execute.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    {"prepare": prepare, "prepare-second-seed": prepare_second_seed,
     "fork-control": fork_control, "train": train, "trajectory": trajectory}[args.command](args)


if __name__ == "__main__":
    main()
