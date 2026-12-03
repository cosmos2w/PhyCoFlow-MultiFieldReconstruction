#!/usr/bin/env python3
"""One R11 arm through300 using frozen workers and the shared lease ledger.

The existing serial coordinator must have a verified process-launch fence.
Its active lease is untouched; the matching arm waits for the old coordinator
to exit after its next fork fails, then adopts its completed active result.
No continuation beyond300 is provided. Each arm owns one cached CPU scorer.
"""
from __future__ import annotations

import argparse
import ctypes
import errno
import fcntl
import hashlib
import json
import os
import platform
import resource
import select
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path

ARMS = ("Progressive100_MemberMSE05_BaseShape", "Progressive100_MemberMSE03_BaseShape")


def reference(path):
    path = Path(path).resolve(strict=True)
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def checked(value):
    path = Path(value["path"]).resolve(strict=True)
    if reference(path)["sha256"] != value["sha256"]:
        raise ValueError("immutable input changed: " + str(path))
    return path


@contextmanager
def coordinator_lock(campaign, arm):
    """Exclude duplicate orchestrators without taking the training writer lock."""
    folder = campaign / "operations/locks"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / f"{arm}_orchestration.lock").open("a+") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("this arm already has a lifetime orchestration owner") from exc
        try:
            stream.seek(0); stream.truncate(); stream.write(str(os.getpid())+"\n"); stream.flush()
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def process_identity(pid, *, proc=Path("/proc")):
    """Identify a process without relying on its reusable numeric PID alone."""
    try:
        tail = (proc / str(pid) / "stat").read_text().rsplit(")", 1)[1].split()
    except FileNotFoundError:
        return None
    return {"pid": int(pid), "state": tail[0], "start_time_ticks": tail[19]}


def same_process(expected):
    actual = process_identity(expected["pid"])
    if actual is None:
        return None
    if str(actual["start_time_ticks"]) != str(expected["start_time_ticks"]):
        raise ValueError("process PID was reused; refusing handoff")
    return actual


def _syscall(number, *values):
    if platform.machine() != "x86_64":
        raise RuntimeError("pidfd syscall fallback is restricted to this Linux x86_64 host")
    libc = ctypes.CDLL(None, use_errno=True)
    result = libc.syscall(ctypes.c_long(number), *values)
    if result < 0:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code))
    return result


def open_pidfd(pid):
    if hasattr(os, "pidfd_open"):
        return os.pidfd_open(pid, 0)
    return _syscall(434, ctypes.c_int(pid), ctypes.c_uint(0))


def wait_for_exit(expected, *, deadline_unix):
    """One kernel process-exit event wait; no run/status-file polling."""
    actual = same_process(expected)
    if actual is None or actual["state"] == "Z":
        return {"wait": "already_terminal", "pid": expected["pid"]}
    try:
        fd = open_pidfd(expected["pid"])
    except OSError as exc:
        if exc.errno == errno.ESRCH:
            return {"wait": "exited_before_pidfd_open", "pid": expected["pid"]}
        raise
    try:
        same_process(expected)
        event = select.poll()
        event.register(fd, select.POLLIN)
        timeout = max(0, int((deadline_unix-time.time())*1000))
        if not event.poll(timeout):
            raise TimeoutError("active lease did not exit by its retained deadline; diagnose without interruption")
        return {"wait": "pidfd_exit_event", "pid": expected["pid"]}
    finally:
        os.close(fd)


def require_launch_fence(value):
    actual = same_process(value["old_coordinator"])
    if actual is None or actual["state"] == "Z":
        return {"status": "old_coordinator_terminal"}
    limits = resource.prlimit(actual["pid"], resource.RLIMIT_NPROC)
    if limits != (0, value["launch_fence"]["hard"]):
        raise ValueError("old serial coordinator must retain its verified soft-zero process-launch fence")
    return {"status": "old_coordinator_launch_fenced", "resource": "RLIMIT_NPROC", "soft": 0, "hard": limits[1]}


def handoff_state(value, campaign, arm, matrix, code_receipt):
    if (value.get("schema") != "car_round11_serial_coordinator_launch_fence_v1"
            or value.get("status") != "launch_fenced" or value.get("test_locked") is not True
            or value.get("launch_fence", {}).get("resource") != "RLIMIT_NPROC"
            or value.get("launch_fence", {}).get("soft") != 0
            or value.get("matrix") != reference(matrix) or value.get("code_receipt") != reference(code_receipt)):
        raise ValueError("explicit launch-fenced serial handoff must preserve matrix and frozen code")
    previous_path = checked(value["previous_sequence"])
    if not previous_path.is_relative_to(campaign / "operations"):
        raise ValueError("launch-fenced sequence snapshot must remain campaign-owned")
    previous = json.loads(previous_path.read_text())
    if (previous.get("schema") != "car_round11_initial_sequence_v1"
            or previous.get("matrix") != reference(matrix) or previous.get("code_receipt") != reference(code_receipt)):
        raise ValueError("launch-fenced sequence snapshot differs from the qualified initial sequence")
    return deepcopy(previous.get("arms", {}).get(arm, {"milestones": {}, "run_dir": None}))


def adopt_completed_stage(value, campaign, arm, matrix, code_root):
    """Verify the original active worker's immutable result after its lease exits."""
    stage = value["active_stage"]
    if stage["arm"] != arm or stage["epoch"] != 100:
        raise ValueError("only the declared active epoch100 worker may be adopted")
    token = stage["lease_token"]
    completion_path = campaign / "operations/completions" / f"{token}.json"
    completion = json.loads(completion_path.read_text())
    ledger = json.loads((campaign / "operations/gpu_ledger.json").read_text())
    closed = [row for row in ledger["closed"] if row["token"] == token]
    if (completion.get("token") != token or completion.get("status") != "completed"
            or completion.get("exit_code") != 0 or token in ledger["active"]
            or len(closed) != 1 or closed[0].get("status") != "completed"):
        raise ValueError("adopted worker requires successful lease completion and a closed shared-ledger row")
    command = completion["command"]
    result_path = Path(stage["training_result"]).resolve(strict=True)
    if (Path(command[1]).resolve() != code_root / "scripts/posttraining/run_car_round11.py"
            or command[command.index("--arm")+1] != arm
            or int(command[command.index("--stop-epoch")+1]) != 100
            or Path(command[command.index("--result")+1]).resolve() != result_path
            or not result_path.is_relative_to(campaign / "operations")):
        raise ValueError("closed lease does not bind the original active worker command")
    result = json.loads(result_path.read_text())
    run = Path(result["run_dir"]).resolve(strict=True)
    prepared = json.loads(matrix.read_text())["arms"][arm]["config"]
    if (result.get("schema") != "car_round11_training_result_v1" or result.get("arm") != arm
            or result.get("target_epoch") != 100 or result.get("reporting_epoch") != 100
            or result.get("global_step") != 1200 or result.get("target_reached") is not True
            or result.get("test_locked") is not True or result.get("lease_token") != token
            or result.get("matrix") != reference(matrix)
            or result.get("prepared_config") != prepared
            or Path(command[command.index("--resume")+1]).resolve() != run
            or checked(result["saved_config"]) != run / "resolved_config.yaml"
            or not run.is_relative_to(campaign / "runs/formal" / arm)):
        raise ValueError("original active result does not bind a completed same-arm epoch100 state")
    preserved = checked(result["checkpoint"])
    if (not preserved.is_relative_to(run / "checkpoints")
            or reference(run / "checkpoints/last.pt")["sha256"] != result["checkpoint"]["sha256"]):
        raise ValueError("adopted preserved and rolling checkpoint content differs")
    checked(result["saved_config"])
    return result, {"training_result": reference(result_path), "completion": reference(completion_path),
        "checkpoint": result["checkpoint"], "closed_lease_seconds": closed[0]["seconds"], "cost_charge": "existing closed lease only"}


def _run(args):
    if os.environ.get("CAR_ROUND11_LEASE_TOKEN"):
        raise ValueError("per-arm coordinator owns separate stage leases; no outer lease")
    campaign = args.campaign.resolve(strict=True)
    handoff = json.loads(args.handoff.read_text())
    code_receipt = args.code_receipt.resolve(strict=True)
    capsule = json.loads(code_receipt.read_text())
    code_root = Path(capsule["code_root"]).resolve(strict=True)
    checkout = Path(os.environ.get("CAR_REPO_ROOT", capsule["execution_checkout"])).resolve(strict=True)
    if (code_receipt != code_root / "execution_receipt.json" or capsule["status"] != "frozen"
            or capsule["execution_checkout"] != str(checkout)):
        raise ValueError("qualified frozen worker capsule and original checkout required")
    for item in capsule["files"]:
        if reference(code_root / item["path"])["sha256"] != item["sha256"]:
            raise ValueError("frozen worker file changed: " + item["path"])
    sys.path[:0] = [str(code_root / "src"), str(code_root)]
    from phycoflow_reconstruction.evaluation.adaptive_campaign import atomic_json
    from scripts.posttraining.prepare_car_round11 import campaign_path
    from scripts.posttraining.sequence_car_round11 import milestones, retain_failed_worker
    if campaign != campaign_path(campaign):
        raise ValueError("canonical DATA2 campaign required")
    matrix = args.matrix.resolve(strict=True)
    state = handoff_state(handoff, campaign, args.arm, matrix, code_receipt)
    fence = require_launch_fence(handoff)
    previous = json.loads(args.resume_from.read_text()) if args.resume_from else None
    if previous:
        if (previous.get("schema") != "car_round11_initial_arm_sequence_v1" or previous.get("arm") != args.arm
                or previous.get("matrix") != reference(matrix) or previous.get("code_receipt") != reference(code_receipt)
                or previous.get("handoff") != reference(args.handoff)):
            raise ValueError("per-arm recovery must retain arm, matrix, code capsule and handoff")
        state = deepcopy(previous["arms"][args.arm])
        if state.get("run_dir") and state.get("latest_checkpoint") != reference(Path(state["run_dir"]) / "checkpoints/last.pt"):
            raise ValueError("recovery rolling state differs from its prior per-arm receipt")
    if not args.name or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in args.name):
        raise ValueError("descriptive immutable per-arm sequence name required")
    output = campaign / "operations/sequences" / args.name
    output.mkdir(parents=True, exist_ok=False)
    started = time.time()
    receipt = {"schema": "car_round11_initial_arm_sequence_v1", "status": "running", "name": args.name,
        "arm": args.arm, "matrix": reference(matrix), "code_receipt": reference(code_receipt), "runtime": reference(args.runtime),
        "orchestration": reference(Path(__file__)), "handoff": reference(args.handoff), "launch_fence_verified": fence,
        "start_unix": started, "maximum_epoch": 300, "automatic_continuation": False, "cpu_workers": 1,
        "previous_sequence": reference(args.resume_from) if previous else None,
        "inherited_milestones": deepcopy(state["milestones"]), "arms": {args.arm: state}, "stages": [], "cpu_jobs": [], "test_locked": True}
    if previous and previous.get("adopted_active_stage"):
        receipt["adopted_active_stage"] = previous["adopted_active_stage"]
    children, mutex, requested = {}, threading.Lock(), threading.Event()
    def save(): atomic_json(output / "receipt.json", receipt)
    def stop(_sig, _frame):
        requested.set()
        with mutex:
            for child in children.values():
                if child.poll() is None: child.send_signal(signal.SIGTERM)
    old_signals = {sig: signal.signal(sig, stop) for sig in (signal.SIGTERM, signal.SIGINT)}
    def invoke(command, label, *, cpu=False):
        if requested.is_set(): raise RuntimeError("per-arm coordinator stopped at retained boundary")
        env = dict(os.environ, CAR_REPO_ROOT=str(checkout))
        if cpu: env.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
        began, code, child = time.time(), None, None
        path = output / f"{label}.log"
        try:
            with path.open("x") as stream:
                child = subprocess.Popen(list(map(str, command)), stdout=stream, stderr=subprocess.STDOUT, env=env)
                with mutex: children[label] = child
                code = child.wait()
        finally:
            with mutex: children.pop(label, None)
            if child is not None and child.poll() is None:
                child.send_signal(signal.SIGTERM); child.wait()
            atomic_json(output / f"{label}_stage.json", {"label": label, "command": list(map(str, command)), "log": str(path),
                "start_unix": began, "end_unix": time.time(), "seconds": time.time()-began, "cpu_only": cpu,
                "cpu_inside_gpu_lease": False if cpu else None, "exit_code": code})
        if code: raise subprocess.CalledProcessError(code, command)
    def lease(command, label, phase, seconds):
        invoke([sys.executable, code_root / "scripts/posttraining/lease_car_round11.py", "--campaign", campaign,
            "--runtime", args.runtime, "--phase", phase, "--label", label, "--max-seconds", seconds,
            "--", sys.executable, *command], label)
    driver = code_root / "scripts/posttraining/assess_car_round11.py"
    def cpu_score(attempt, label):
        began = time.time(); job = {"label": label, "attempt": str(attempt), "start_unix": began, "cpu_inside_gpu_lease": False}
        try:
            for filename, command in (("round11_assessment.json", "score"), ("round11_tasks.json", "tasks")):
                if not (attempt / filename).is_file():
                    invoke([sys.executable, driver, command, "--attempt", attempt, "--threads", "2"], label+"_"+command, cpu=True)
            job.update(status="completed", assessment=reference(attempt / "round11_assessment.json"), tasks=reference(attempt / "round11_tasks.json"))
        except BaseException as exc:
            job.update(status="failed", error_type=type(exc).__name__, error=str(exc)); raise
        finally:
            job.update(end_unix=time.time(), wall_seconds=time.time()-began)
            atomic_json(output / f"{label}_cpu.json", job)
        return job
    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="Round11_Arm_Cached_CPU")
    futures = []
    try:
        save()
        active_stage = handoff["active_stage"]
        if active_stage["arm"] == args.arm and not receipt.get("adopted_active_stage"):
            launch = json.loads((campaign / "operations/launches" / f"{active_stage['lease_token']}.json").read_text())
            receipt["inherited_active_wait"] = {
                "lease": wait_for_exit({"pid": active_stage["lease_pid"], "start_time_ticks": active_stage["start_time_ticks"]},
                    deadline_unix=launch["deadline_unix"]+30),
                "coordinator": wait_for_exit(handoff["old_coordinator"], deadline_unix=launch["deadline_unix"]+30)}
            result, adoption = adopt_completed_stage(handoff, campaign, args.arm, matrix, code_root)
            if state.get("run_dir") != result["run_dir"]:
                raise ValueError("adopted active run differs from retained epoch50 evidence")
            receipt["adopted_active_stage"] = adoption
            receipt["serial_coordinator_terminal"] = same_process(handoff["old_coordinator"])
            if receipt["serial_coordinator_terminal"] not in (None,) and receipt["serial_coordinator_terminal"]["state"] != "Z":
                raise ValueError("old coordinator remains executable after process-exit event")
            original_path = Path(handoff["original_sequence_path"]).resolve(strict=True)
            original = json.loads(original_path.read_text())
            if original.get("status") != "failed_or_paused":
                raise ValueError("launch-fenced original sequence must retain its natural terminal failure")
            receipt["original_serial_terminal"] = reference(original_path)
            state["milestones"].setdefault("100", {}).update(training_result=adoption["training_result"], checkpoint=result["checkpoint"])
            state.update(run_dir=result["run_dir"], latest_checkpoint=reference(Path(result["run_dir"]) / "checkpoints/last.pt"),
                last_training_result=adoption["training_result"])
            save()
        resume = Path(state["run_dir"]) if state.get("run_dir") else None
        prior_age = 0
        for age, startup, validation in milestones():
            record = state["milestones"].setdefault(str(age), {})
            prefix = f"{args.arm}_Epoch{age:03d}_{args.name}"
            if not record.get("training_result"):
                result_path = output / f"{prefix}_training.json"
                command = [code_root / "scripts/posttraining/run_car_round11.py", "--campaign", campaign,
                    "--matrix", matrix, "--arm", args.arm, "--stop-epoch", age, "--result", result_path, "--device", args.device]
                if resume: command += ["--resume", resume]
                try:
                    lease(command, prefix+"_learning", "learning", (age-prior_age)*args.lease_epoch_seconds+600)
                finally:
                    if not result_path.exists(): retain_failed_worker(campaign, args.arm, matrix, age, resume, result_path)
                    if result_path.exists():
                        result = json.loads(result_path.read_text()); resume = Path(result["run_dir"])
                        state.update(run_dir=str(resume), latest_checkpoint=reference(resume / "checkpoints/last.pt"), last_training_result=reference(result_path))
                        if result.get("target_reached"):
                            record.update(training_result=reference(result_path), checkpoint=result["checkpoint"])
                        save()
                if not record.get("training_result"): raise RuntimeError("milestone interrupted; recovery state retained")
            checkpoint = checked(record["checkpoint"])
            resume = Path(json.loads(checked(record["training_result"]).read_text())["run_dir"])
            if startup and not record.get("startup"):
                attempt = campaign / "assessment" / f"{prefix}_TRAIN800_Fields"
                lease([code_root / "scripts/posttraining/car_round11_train800_fields.py", "--campaign", campaign,
                    "--run", resume, "--checkpoint", checkpoint, "--output", attempt, "--device", args.device], prefix+"_startup", "assessment", 1200)
                record["startup"] = reference(attempt / "round11_startup.json"); save()
            elif record.get("startup"):
                checked(record["startup"])
            if validation:
                attempt = Path(record["assessment_attempt"]) if record.get("assessment_attempt") else campaign / "assessment" / f"{prefix}_VALIDATION100"
                if not (attempt / "plan.json").is_file():
                    invoke([sys.executable, driver, "prepare", "--campaign", campaign, "--training-result", checked(record["training_result"]),
                        "--attempt", attempt], prefix+"_prepare", cpu=True)
                record["assessment_attempt"] = str(attempt); save()
                generation = attempt / "generation_result.json"
                interrupted = (generation.is_file() and json.loads(generation.read_text()).get("status") != "completed") or (
                    not generation.is_file() and any((attempt / f"{support}_bank").exists() for support in ("native", "selected")))
                if interrupted:
                    recovered = campaign / "assessment" / f"{prefix}_VALIDATION100_Recovery"
                    lease([driver, "recover-generation", "--attempt", attempt, "--recovery-attempt", recovered, "--device", args.device],
                        prefix+"_generation_recovery", "assessment", 1200)
                    attempt = recovered; record["assessment_attempt"] = str(attempt); save()
                elif not generation.is_file():
                    lease([driver, "generate", "--attempt", attempt, "--device", args.device], prefix+"_generation", "assessment", 1200)
                record["generation"] = reference(attempt / "generation_result.json"); save()
                if not (attempt / "round11_assessment.json").is_file() or not (attempt / "round11_tasks.json").is_file():
                    futures.append(pool.submit(cpu_score, attempt, prefix))
            state["completed_age"] = age; prior_age = age; save()
        tail = time.time(); receipt["gpu_sequence_terminal_unix"] = tail
        for future in futures: receipt["cpu_jobs"].append(future.result())
        receipt.update(status="completed", cpu_queue_tail_seconds=time.time()-tail,
            disposition="This arm300 completed. Stop for coordinator review after both arms300; no continuation queued.")
    except BaseException as exc:
        receipt.update(status="failed_or_paused", error_type=type(exc).__name__, error=str(exc)); raise
    finally:
        pool.shutdown(wait=True)
        receipt["stages"] = [json.loads(path.read_text()) for path in sorted(output.glob("*_stage.json"))]
        receipt["cpu_jobs"] = [json.loads(path.read_text()) for path in sorted(output.glob("*_cpu.json"))]
        for sig, previous in old_signals.items(): signal.signal(sig, previous)
        receipt.update(end_unix=time.time(), wall_seconds=time.time()-started); save()
    print(output / "receipt.json", flush=True)


def run(args):
    with coordinator_lock(args.campaign.resolve(strict=True), args.arm):
        _run(args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("campaign", "matrix", "runtime", "code-receipt", "handoff"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--lease-epoch-seconds", type=float, default=110)
    parser.add_argument("--resume-from", type=Path)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
