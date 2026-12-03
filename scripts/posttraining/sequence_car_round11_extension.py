#!/usr/bin/env python3
"""Execute only the authorized selected03 1000→1250→1500 R11 extension.

Each GPU action has its own existing guarded lease. One two-thread CPU scorer
uses each saved bank once. Epoch 1250 is a review, never a metric gate; epoch
1500 is a hard learning stop. No learning command exists after that boundary.
"""
from __future__ import annotations

import argparse
import fcntl
import importlib.util
import os
import resource
import signal
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from car_round11_extension import (
    AGES,
    ARM,
    RESERVATIONS,
    bootstrap,
    budget_seconds,
    checked,
    load,
    reference,
    validate_endpoint,
    validate_extension,
    validate_recovery,
    validate_segment,
    write_new,
)


def runtime_admission(campaign, runtime):
    active = load(campaign / "operations/runtime_policy_active.json")
    item = active["guard"]
    guard = (campaign / item["path"]).resolve(strict=True)
    if not guard.is_relative_to(campaign / "operations") or reference(guard)["sha256"] != item["sha256"]:
        raise ValueError("current runtime guard identity differs")
    spec = importlib.util.spec_from_file_location("round11_extension_runtime_guard", guard)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.authorize_runtime(campaign, runtime)


def completed_training(output, prefix, epoch):
    marker_path = output / f"epoch_{epoch}_validation_completed.json"
    if marker_path.is_file():
        marker = load(marker_path)
        path = checked(marker["training_result"])
        value = load(path)
        if (marker.get("status") != "completed" or marker.get("epoch") != epoch
                or not path.is_relative_to(output) or not path.name.startswith(prefix)
                or value.get("target_reached") is not True or value.get("target_epoch") != epoch
                or value.get("global_step") != epoch * 12):
            raise ValueError("completed validation marker differs from its retained milestone")
        return path
    candidates = []
    for path in output.glob(prefix + "*_training.json"):
        value = load(path)
        if (value.get("target_reached") is True and value.get("target_epoch") == epoch
                and value.get("global_step") == epoch * 12):
            candidates.append(path)
    if len(candidates) > 1:
        raise ValueError("multiple completed milestone results require bounded diagnosis")
    return candidates[0] if candidates else None


def completed_generation(path):
    return path.is_file() and load(path).get("status") == "completed"


def remaining_reservation(output, campaign, name):
    """Existing completed GPU outputs consume no second reservation on recovery."""
    seconds = 0
    for epoch in AGES:
        prefix = f"{ARM}_Epoch{epoch}_{name}"
        if completed_training(output, prefix, epoch) is None:
            seconds += RESERVATIONS["learning_each"]
        if not completed_generation(campaign / "assessment" / f"{prefix}_VALIDATION100/generation_result.json"):
            seconds += RESERVATIONS["validation_each"]
    if not completed_generation(campaign / "assessment" / f"{ARM}_Epoch1500_{name}_TRAIN800/generation_result.json"):
        seconds += RESERVATIONS["terminal_train"]
    return seconds


def run(args):
    if os.environ.get("CAR_ROUND11_LEASE_TOKEN"):
        raise ValueError("extension coordinates separate stage leases; no outer GPU lease")
    # The CPU coordinator must not initialize CUDA/KeOps before the qualified
    # lease prepares its device-specific cache and runtime environment.
    os.environ.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
    campaign = args.campaign.resolve(strict=True)
    contract = validate_extension(campaign, args.authorization)
    if reference(__file__) != contract["operational_code"][Path(__file__).name]:
        raise ValueError("use the exact authorized bounded coordinator")
    admission = runtime_admission(campaign, args.runtime)
    guard = checked(admission["guard"])
    code = bootstrap(contract)
    from phycoflow_reconstruction.evaluation.adaptive_campaign import atomic_json
    from scripts.posttraining.prepare_car_round11 import campaign_path
    from scripts.posttraining.sequence_car_round11 import retain_failed_worker
    if campaign != campaign_path(campaign):
        raise ValueError("extension campaign must use its verified DATA2 case alias")
    if not args.name or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in args.name):
        raise ValueError("use a descriptive bounded attempt name")
    output = args.attempt.resolve()
    if not output.is_relative_to(campaign / "operations/Extension1500_v1"):
        raise ValueError("extension orchestration evidence must remain in its new operation group")
    identity = {"authorization": contract["authorization"], "runtime": reference(args.runtime),
        "policy": admission["policy"], "guard": admission["guard"], "name": args.name,
        "orchestration": reference(__file__), "device": args.device}
    if args.recover:
        launch = load(output / "launch.json")
        if launch.get("contract") != identity:
            raise ValueError("explicit recovery must retain the original bounded extension contract")
    elif args.recovery_decision:
        raise ValueError("an explicit partial-state recovery uses --recover on its retained pipeline")
    else:
        validate_segment(contract, load(checked(contract["training_result"])), 1250,
            checkpoint_ref=reference(Path(contract["run_dir"]) / "checkpoints/last.pt"))
        if output.exists():
            raise ValueError("use a fresh named extension attempt")
    ledger_path = campaign / "operations/gpu_ledger.json"
    ledger = load(ledger_path)
    reservation = remaining_reservation(output, campaign, args.name)
    if ledger.get("active") or budget_seconds(ledger) + reservation > 48 * 3600:
        raise ValueError("extension reservations do not fit the closed inclusive 48-GPU-hour ledger")
    if args.validate_only:
        print({"status": "qualified_for_main_review", "reservation_seconds": reservation,
            "occupied_gpu_seconds": budget_seconds(ledger), "hard_stop_epoch": 1500,
            "runtime_policy": admission["policy"], "device_probe": False, "gpu_work": False}, flush=True)
        return
    lock_path = campaign / "operations/locks" / f"{ARM}_orchestration.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock = lock_path.open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    started, child, requested = time.time(), None, False
    if args.recover:
        previous = load(output / "receipt.json")
        index = len(list(output.glob("receipt_before_recovery_*.json"))) + 1
        write_new(output / f"receipt_before_recovery_{index:03d}.json", previous)
        stages = previous["stages"]
    else:
        output.mkdir(parents=True, exist_ok=False)
        write_new(output / "gpu_ledger_prelaunch.json", ledger)
        write_new(output / "launch.json", {"schema": "car_round11_extension1500_launch_v1", "status": "launched",
            "contract": identity, "start_unix": started, "ledger": reference(output / "gpu_ledger_prelaunch.json"),
            "reservations_seconds": RESERVATIONS, "total_reservation_seconds": reservation,
            "outer_gpu_lease": False, "cpu_scoring_workers": 1, "test_locked": True})
        stages = []
    receipt_path = output / "receipt.json"
    receipt = {"schema": "car_round11_extension1500_pipeline_v1", "status": "running", "launch": reference(output / "launch.json"),
        "authorization": contract["authorization"], "arm": ARM, "run_dir": contract["run_dir"],
        "start_epoch": 1000, "review_epoch": 1250, "target_epoch": 1500, "hard_learning_stop_epoch": 1500,
        "automatic_continuation_beyond_1500": False, "cpu_scoring_workers": 1, "cpu_threads": 2,
        "stages": stages, "start_unix": started, "test_locked": True}
    def stop(sig, _frame):
        nonlocal requested
        requested = True
        if child is not None and child.poll() is None:
            child.send_signal(sig)
    old = {sig: signal.signal(sig, stop) for sig in (signal.SIGTERM, signal.SIGINT)}
    def stage(label, command, *, gpu=False):
        nonlocal child
        if requested:
            raise RuntimeError("stop requested; retain state and closed cost, with no fallback")
        stem = label
        counter = 0
        while (output / f"{stem}.json").exists() or (output / f"{stem}.log").exists():
            counter += 1
            stem = f"{label}_Recovery{counter:02d}"
        start, before = time.time(), resource.getrusage(resource.RUSAGE_CHILDREN)
        exit_code = None
        try:
            with (output / f"{stem}.log").open("x") as stream:
                child = subprocess.Popen(list(map(str, command)), env=dict(os.environ),
                    stdout=stream, stderr=subprocess.STDOUT)
                exit_code = child.wait()
        finally:
            child = None
            after = resource.getrusage(resource.RUSAGE_CHILDREN)
            value = {"label": label, "command": list(map(str, command)), "log": str(output / f"{stem}.log"),
                "start_unix": start, "end_unix": time.time(), "wall_seconds": time.time() - start,
                "cpu_seconds": after.ru_utime + after.ru_stime - before.ru_utime - before.ru_stime,
                "cpu_inside_gpu_lease": None if gpu else False, "exit_code": exit_code,
                "status": "completed" if exit_code == 0 else "failed_or_paused"}
            write_new(output / f"{stem}.json", value)
            receipt["stages"].append(reference(output / f"{stem}.json"))
            atomic_json(receipt_path, receipt)
        if exit_code:
            raise subprocess.CalledProcessError(exit_code, command)
    def leased(label, duration, phase, command):
        current = load(ledger_path)
        remaining = remaining_reservation(output, campaign, args.name)
        if current.get("active") or budget_seconds(current) + remaining > 48 * 3600:
            raise ValueError("whole remaining extension path exceeds the inclusive 48-GPU-hour ledger")
        # The existing guard revalidates the active device policy/runtime here,
        # before any device probe or reservation. There is no retry or fallback.
        stage(label, [sys.executable, guard, "--campaign", campaign, "--runtime", args.runtime,
            "--code-receipt", checked(contract["code_receipt"]), "--phase", phase,
            "--label", label + "_" + args.name, "--max-seconds", str(duration), "--", *command], gpu=True)
    own = Path(contract["operational_root"])
    worker = own / "run_car_round11_extension.py"
    adapter = own / "assess_car_round11_extension.py"
    frozen_assess = code / "scripts/posttraining/assess_car_round11.py"
    frozen_transfer = code / "scripts/posttraining/car_round11_transfer.py"
    previous_result = checked(contract["training_result"])
    try:
        atomic_json(receipt_path, receipt)
        for epoch in AGES:
            prefix = f"{ARM}_Epoch{epoch}_{args.name}"
            training = completed_training(output, prefix, epoch) or output / f"{prefix}_training.json"
            if training.exists() and load(training).get("target_reached") is not True:
                if not args.recovery_decision:
                    raise ValueError("partial learning requires diagnosis and --recover --recovery-decision")
                suffix = reference(args.recovery_decision)["sha256"][:12]
                training = output / f"{prefix}_Recovery_{suffix}_training.json"
            if not training.exists():
                recovery_flags = []
                if args.recovery_decision and load(args.recovery_decision).get("target_epoch") == epoch:
                    validate_recovery(contract, args.recovery_decision, reference(previous_result), epoch)
                    recovery_flags = ["--recovery-decision", args.recovery_decision]
                try:
                    leased(f"Epoch{epoch}_Learning", RESERVATIONS["learning_each"], "learning",
                        [sys.executable, worker, "--campaign", campaign, "--authorization", args.authorization,
                         "--training-result", previous_result, "--stop-epoch", str(epoch),
                         "--result", training, "--device", args.device, *recovery_flags])
                except BaseException:
                    if not training.exists():
                        partial = output / f"Epoch{epoch}_retained_state.json"
                        if not partial.exists():
                            retain_failed_worker(campaign, ARM, checked(contract["extension_matrix"]),
                                epoch, Path(contract["run_dir"]), partial)
                        if partial.exists():
                            receipt["retained_state"] = reference(partial)
                    else:
                        receipt["retained_state"] = reference(training)
                    receipt["recovery_diagnosis_required"] = True
                    raise
            validate_endpoint(contract, load(training), epoch)
            assessment = campaign / "assessment" / f"{prefix}_VALIDATION100"
            if not (assessment / "plan.json").is_file():
                stage(f"Epoch{epoch}_Prepare", [sys.executable, adapter, "prepare", "--campaign", campaign,
                    "--authorization", args.authorization, "--training-result", training, "--attempt", assessment])
            plan = load(assessment / "plan.json")
            if plan.get("round11_training_result") != reference(training):
                raise ValueError("prepared VALIDATION bank differs from the exact milestone result")
            generation_path = assessment / "generation_result.json"
            if not generation_path.exists():
                leased(f"Epoch{epoch}_VALIDATION100", RESERVATIONS["validation_each"], "assessment",
                    [sys.executable, frozen_assess, "generate", "--attempt", assessment, "--device", args.device])
            generation = load(generation_path)
            if generation.get("status") != "completed" or generation.get("plan") != reference(assessment / "plan.json"):
                raise ValueError("extension generation is incomplete; preserve saved outputs for diagnosis")
            if not (assessment / "round11_assessment.json").exists():
                stage(f"Epoch{epoch}_Score", [sys.executable, frozen_assess, "score", "--attempt", assessment, "--threads", "2"])
            if not (assessment / "round11_tasks.json").exists():
                stage(f"Epoch{epoch}_Tasks", [sys.executable, adapter, "tasks", "--campaign", campaign,
                    "--authorization", args.authorization, "--attempt", assessment, "--threads", "2"])
            for filename in ("round11_assessment.json", "round11_tasks.json"):
                scored = load(assessment / filename)
                if (scored.get("status") != "completed" or scored.get("epoch") != epoch
                        or scored.get("arm") != ARM or scored.get("test_locked") is not True):
                    raise ValueError("completed matching extension scores/tasks are required")
            marker = output / f"epoch_{epoch}_validation_completed.json"
            if not marker.exists():
                atomic_json(marker, {"schema": "car_round11_extension_validation_event_v1", "status": "completed",
                    "epoch": epoch, "training_result": reference(training), "assessment": reference(assessment / "round11_assessment.json"),
                    "tasks": reference(assessment / "round11_tasks.json"), "time_unix": time.time(),
                    "metric_gate": False, "next_learning_epoch": 1500 if epoch == 1250 else None, "test_locked": True})
            previous_result = training
        terminal = campaign / "assessment" / f"{ARM}_Epoch1500_{args.name}_TRAIN800"
        if not (terminal / "plan.json").exists():
            stage("Terminal1500_Prepare", [sys.executable, adapter, "prepare-transfer", "--campaign", campaign,
                "--authorization", args.authorization, "--training-result", previous_result, "--attempt", terminal])
        terminal_plan = load(terminal / "plan.json")
        if terminal_plan.get("training_result") != reference(previous_result):
            raise ValueError("terminal TRAIN bank differs from the exact epoch-1500 result")
        if not (terminal / "generation_result.json").exists():
            leased("Terminal1500_TRAIN800", RESERVATIONS["terminal_train"], "assessment",
                [sys.executable, frozen_transfer, "generate", "--attempt", terminal, "--device", args.device])
        terminal_generation = load(terminal / "generation_result.json")
        if (terminal_generation.get("status") != "completed"
                or terminal_generation.get("plan") != reference(terminal / "plan.json")):
            raise ValueError("terminal TRAIN generation is incomplete; retain it without a retry or fallback")
        if not (terminal / "round11_transfer.json").exists():
            stage("Terminal1500_Score", [sys.executable, frozen_transfer, "score", "--attempt", terminal, "--threads", "2"])
        terminal_score = load(terminal / "round11_transfer.json")
        if terminal_score.get("status") != "completed" or terminal_score.get("epoch") != 1500:
            raise ValueError("terminal TRAIN score is incomplete")
        checked(contract["saved_config"])
        checked(contract["start_checkpoint"])
        completion = campaign / "operations/completions" / f"{terminal_generation['lease_token']}.json"
        report_refs = {"schema": "car_round11_extension1500_result_refs_v1", "status": "completed",
            "authorization": contract["authorization"], "training_result": reference(previous_result),
            "last_checkpoint": load(previous_result)["checkpoint"], "terminal_transfer": reference(terminal / "round11_transfer.json"),
            "terminal_generation_completion": reference(completion),
            "validations": [reference(output / f"epoch_{epoch}_validation_completed.json") for epoch in AGES],
            "last_preferred_assessed_ages": [300, 500, 1000, 1250, 1500], "nomination": None,
            "pending": "Cached terminal State/position companions, matched readout, final closed cost and report; no further model inference or learning.",
            "hard_learning_stop_epoch": 1500, "learning_queued": False, "test_locked": True}
        atomic_json(output / "report_refs.json", report_refs)
        receipt.update(status="completed", training_result=reference(previous_result),
            report_refs=reference(output / "report_refs.json"), learning_queued=False,
            disposition="Learning stopped at 1500; terminal TRAIN bank scored. Activate bounded CPU closeout/report action.")
    except BaseException as exc:
        receipt.update(status="failed_or_paused", error_type=type(exc).__name__, error=str(exc),
            learning_queued=False, disposition="Preserve all exact state and outputs; report for bounded diagnosis. No automatic retry or other device.")
        raise
    finally:
        receipt.update(end_unix=time.time(), wall_seconds=time.time() - started)
        atomic_json(receipt_path, receipt)
        for sig, previous in old.items():
            signal.signal(sig, previous)
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("campaign", "authorization", "runtime", "attempt"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--name", default="Selected03_Last1000_Through1500_v1")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--recover", action="store_true")
    parser.add_argument("--recovery-decision", type=Path)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
