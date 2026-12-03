#!/usr/bin/env python3
"""Run the two serial R11 starts to age 300 with two cached CPU scorers.

Each GPU stage takes its own shared-budget lease. CPU scores release the GPU
and overlap later learning. There is no field-based early gate or automatic
continuation beyond 300. Execute from a frozen source capsule.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path

CODE = Path(__file__).resolve().parents[2]
ROOT = Path(os.environ.get("CAR_REPO_ROOT", CODE)).resolve()
sys.path[:0] = [str(CODE / "src"), str(CODE)]
from phycoflow_reconstruction.evaluation.adaptive_campaign import atomic_json, digest
from scripts.posttraining.prepare_car_round10 import check, ref
from scripts.posttraining.prepare_car_round11 import RECIPES, campaign_path
from scripts.posttraining.run_car_round9 import preserve_checkpoint


def milestones():
    return ((50, True, False), (100, True, True), (300, False, True))


def validate_capsule(path):
    path = path.resolve(strict=True)
    receipt = json.loads(path.read_text())
    if (path != CODE / "execution_receipt.json" or receipt.get("schema") != "car_round11_code_capsule_v1"
            or receipt.get("status") != "frozen" or receipt.get("code_root") != str(CODE)
            or receipt.get("execution_checkout") != str(ROOT)):
        raise ValueError("execute from the declared code capsule with CAR_REPO_ROOT set to its case checkout")
    for item in receipt["files"]:
        if digest(CODE / item["path"]) != item["sha256"]:
            raise ValueError("frozen execution file changed: " + item["path"])
    return ref(path)


def retain_failed_worker(campaign, arm, matrix_path, target, resume, output):
    """One bounded post-failure check preserves state if the worker missed its receipt."""
    from phycoflow_reconstruction.training.run_store import load_project_checkpoint
    arm_root = campaign / "runs/formal" / arm
    candidates = ([resume] if resume else [path for path in arm_root.iterdir() if path.is_dir()]
                  if arm_root.is_dir() else [])
    candidates = [path for path in candidates if (path / "checkpoints/last.pt").is_file()]
    if len(candidates) != 1:
        return None
    run = candidates[0].resolve(strict=True)
    rolling = run / "checkpoints/last.pt"
    checkpoint = load_project_checkpoint(rolling)
    manifest = json.loads((run / "run_manifest.json").read_text())
    step = checkpoint["global_step"]
    if (not run.is_relative_to(arm_root) or type(step) is not int or not 0 <= step <= target*12
            or checkpoint.get("config_sha256") != manifest["config_sha256"]):
        raise ValueError("failed worker checkpoint does not bind this arm's saved state")
    matrix = json.loads(matrix_path.read_text())
    preserved = preserve_checkpoint(rolling, run / f"checkpoints/round11_failed_worker_{output.parent.name}_step_{step:08d}.pt")
    value = {"schema": "car_round11_training_result_v1", "arm": arm, "run_dir": str(run),
        "target_epoch": target, "global_step": step, "reporting_epoch": step/12,
        "target_reached": step == target*12, "disposition": "target_reached" if step == target*12 else "budget_paused",
        "checkpoint": ref(preserved), "saved_config": ref(run / "resolved_config.yaml"),
        "prepared_config": matrix["arms"][arm]["config"], "matrix": ref(matrix_path),
        "lease_token": None, "receipt_origin": "coordinator post-failure retained checkpoint; original lease retains failed cost",
        "recovery_diagnosis_required": True, "test_locked": True}
    atomic_json(output, value)
    return value


def run(args):
    campaign = campaign_path(args.campaign)
    capsule = validate_capsule(args.code_receipt)
    matrix_path = args.matrix.resolve(strict=True)
    matrix = json.loads(matrix_path.read_text())
    matrix_ref = ref(matrix_path)
    if (matrix.get("schema") != "car_round11_run_matrix_v1" or matrix.get("test_locked") is not True
            or set(matrix["arms"]) != set(RECIPES) or matrix_path.parent != campaign / "configs"):
        raise ValueError("the two initial declared Round 11 recipes are required")
    if os.environ.get("CAR_ROUND11_LEASE_TOKEN"):
        raise ValueError("sequence coordinates separate leases; do not enclose CPU queue time in a GPU lease")
    if not args.name or any(character not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for character in args.name):
        raise ValueError("use a descriptive immutable sequence attempt name")
    previous = json.loads(args.resume_from.read_text()) if args.resume_from else None
    if previous and (previous.get("schema") != "car_round11_initial_sequence_v1"
            or previous.get("matrix") != matrix_ref or previous.get("code_receipt") != capsule):
        raise ValueError("sequence recovery must preserve matrix and literal code capsule")
    output = campaign / "operations/sequences" / args.name
    output.mkdir(parents=True, exist_ok=False)
    started = time.time()
    receipt = {"schema": "car_round11_initial_sequence_v1", "status": "running", "name": args.name,
        "matrix": matrix_ref, "code_receipt": capsule, "runtime": ref(args.runtime), "test_locked": True,
        "start_unix": started, "maximum_epoch_each": 300, "automatic_continuation": False,
        "previous_sequence": ref(args.resume_from) if previous else None,
        "arms": deepcopy(previous["arms"]) if previous else {}, "stages": [], "cpu_jobs": []}
    active, mutex = {}, threading.Lock()
    requested = threading.Event()
    def save():
        atomic_json(output / "receipt.json", receipt)
    def stop(_sig, _frame):
        requested.set()
        with mutex:
            for child in active.values():
                if child.poll() is None:
                    child.send_signal(signal.SIGTERM)
    old = {sig: signal.signal(sig, stop) for sig in (signal.SIGTERM, signal.SIGINT)}
    def invoke(command, label, *, cpu=False):
        if requested.is_set():
            raise RuntimeError("sequence stopped at a retained stage boundary")
        env = dict(os.environ, CAR_REPO_ROOT=str(ROOT))
        if cpu:
            env.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
        path = output / f"{label}.log"
        began, code = time.time(), None
        try:
            with path.open("x") as stream:
                child = subprocess.Popen(list(map(str, command)), stdout=stream, stderr=subprocess.STDOUT, env=env)
                with mutex:
                    active[label] = child
                code = child.wait()
        finally:
            with mutex:
                child = active.pop(label, None)
            if child is not None and child.poll() is None:
                child.send_signal(signal.SIGTERM)
                child.wait()
            stage = {"label": label, "command": list(map(str, command)), "log": str(path),
                "start_unix": began, "end_unix": time.time(), "seconds": time.time()-began,
                "cpu_only": cpu, "cpu_inside_gpu_lease": False if cpu else None, "exit_code": code}
            atomic_json(output / f"{label}_stage.json", stage)
            if threading.current_thread() is threading.main_thread():
                receipt["stages"].append(stage)
                save()
        if code:
            raise subprocess.CalledProcessError(code, command)
    def lease(command, label, phase, seconds):
        invoke([sys.executable, CODE / "scripts/posttraining/lease_car_round11.py",
            "--campaign", campaign, "--runtime", args.runtime, "--phase", phase,
            "--label", label, "--max-seconds", seconds, "--", sys.executable, *command], label)
    def cpu_score(attempt, label):
        began = time.time()
        driver = CODE / "scripts/posttraining/assess_car_round11.py"
        job = {"label": label, "attempt": str(attempt), "start_unix": began, "cpu_inside_gpu_lease": False}
        try:
            if not (attempt / "round11_assessment.json").is_file():
                invoke([sys.executable, driver, "score", "--attempt", attempt, "--threads", "2"], label+"_score", cpu=True)
            if not (attempt / "round11_tasks.json").is_file():
                invoke([sys.executable, driver, "tasks", "--attempt", attempt, "--threads", "2"], label+"_tasks", cpu=True)
            job.update(status="completed", assessment=ref(attempt / "round11_assessment.json"), tasks=ref(attempt / "round11_tasks.json"))
        except BaseException as exc:
            job.update(status="failed", error_type=type(exc).__name__, error=str(exc))
            raise
        finally:
            job.update(end_unix=time.time(), wall_seconds=time.time()-began)
            atomic_json(output / f"{label}_cpu.json", job)
        return job
    pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="Round11_Cached_CPU")
    futures = []
    try:
        save()
        for arm in RECIPES:
            state = receipt["arms"].setdefault(arm, {"milestones": {}, "run_dir": None})
            resume = Path(state["run_dir"]) if state.get("run_dir") else None
            if resume and state.get("latest_checkpoint") != ref(resume / "checkpoints/last.pt"):
                raise ValueError("saved rolling state differs from prior sequence receipt")
            prior_age = 0
            for age, startup, validation in milestones():
                record = state["milestones"].setdefault(str(age), {})
                prefix = f"{arm}_Epoch{age:03d}_{args.name}"
                if not record.get("training_result"):
                    result_path = output / f"{prefix}_training.json"
                    command = [CODE / "scripts/posttraining/run_car_round11.py", "--campaign", campaign,
                        "--matrix", matrix_path, "--arm", arm, "--stop-epoch", age,
                        "--result", result_path, "--device", args.device]
                    if resume:
                        command += ["--resume", resume]
                    try:
                        lease(command, prefix+"_learning", "learning", (age-prior_age)*args.lease_epoch_seconds+600)
                    finally:
                        if not result_path.exists():
                            retain_failed_worker(campaign, arm, matrix_path, age, resume, result_path)
                        if result_path.exists():
                            result = json.loads(result_path.read_text())
                            resume = Path(result["run_dir"])
                            state.update(run_dir=str(resume), latest_checkpoint=ref(resume / "checkpoints/last.pt"),
                                last_training_result=ref(result_path))
                            if result.get("target_reached"):
                                record.update(training_result=ref(result_path), checkpoint=result["checkpoint"])
                            save()
                    if not record.get("training_result"):
                        raise RuntimeError("milestone interrupted; recovery state retained")
                checkpoint = check(record["checkpoint"])
                resume = Path(json.loads(check(record["training_result"]).read_text())["run_dir"])
                if startup and not record.get("startup"):
                    attempt = campaign / "assessment" / f"{prefix}_TRAIN800_Fields"
                    lease([CODE / "scripts/posttraining/car_round11_train800_fields.py", "--campaign", campaign,
                        "--run", resume, "--checkpoint", checkpoint, "--output", attempt, "--device", args.device],
                        prefix+"_startup", "assessment", 1200)
                    record["startup"] = ref(attempt / "round11_startup.json")
                    save()
                if validation:
                    driver = CODE / "scripts/posttraining/assess_car_round11.py"
                    attempt = Path(record["assessment_attempt"]) if record.get("assessment_attempt") else campaign / "assessment" / f"{prefix}_VALIDATION100"
                    if not (attempt / "plan.json").is_file():
                        invoke([sys.executable, driver, "prepare", "--campaign", campaign,
                            "--training-result", check(record["training_result"]), "--attempt", attempt], prefix+"_prepare", cpu=True)
                    record["assessment_attempt"] = str(attempt)
                    save()
                    generation_path = attempt / "generation_result.json"
                    interrupted = (generation_path.is_file() and json.loads(generation_path.read_text()).get("status") != "completed") or (
                        not generation_path.is_file() and any((attempt / f"{support}_bank").exists() for support in ("native", "selected")))
                    if interrupted:
                        recovery = campaign / "assessment" / f"{prefix}_VALIDATION100_Recovery"
                        lease([driver, "recover-generation", "--attempt", attempt, "--recovery-attempt", recovery,
                            "--device", args.device], prefix+"_generation_recovery", "assessment", 1200)
                        attempt = recovery
                        record["assessment_attempt"] = str(attempt)
                        save()
                    elif not generation_path.is_file():
                        lease([driver, "generate", "--attempt", attempt, "--device", args.device],
                            prefix+"_generation", "assessment", 1200)
                    record["generation"] = ref(attempt / "generation_result.json")
                    save()
                    if not (attempt / "round11_assessment.json").is_file() or not (attempt / "round11_tasks.json").is_file():
                        futures.append(pool.submit(cpu_score, attempt, prefix))
                state["completed_age"] = age
                prior_age = age
                save()
        tail = time.time()
        receipt["gpu_sequence_terminal_unix"] = tail
        for future in futures:
            receipt["cpu_jobs"].append(future.result())
        receipt.update(status="completed", cpu_queue_tail_seconds=time.time()-tail,
            disposition="Both initial recipes300 completed. Stop for coordinator selection; no beyond300 job queued.")
    except BaseException as exc:
        receipt.update(status="failed_or_paused", error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        pool.shutdown(wait=True)
        receipt["stages"] = [json.loads(path.read_text()) for path in sorted(output.glob("*_stage.json"))]
        receipt["cpu_jobs"] = [json.loads(path.read_text()) for path in sorted(output.glob("*_cpu.json"))]
        for sig, previous_handler in old.items():
            signal.signal(sig, previous_handler)
        receipt.update(end_unix=time.time(), wall_seconds=time.time()-started)
        save()
    print(output / "receipt.json", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--code-receipt", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--lease-epoch-seconds", type=float, default=110)
    parser.add_argument("--resume-from", type=Path)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
