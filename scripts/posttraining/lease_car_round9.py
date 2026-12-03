#!/usr/bin/env python3
"""Run an owned Round 9 job within the inclusive GPU and exposure ceilings.

This is the existing campaign lease pattern with Round 9's explicit limits.
Device selection is runtime-only. A trajectory may close against verified saved
progress; unknown progress retains the full reservation, including on failure.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import resource
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path

CODE = Path(__file__).resolve().parents[2]
ROOT = Path(os.environ.get("CAR_REPO_ROOT", CODE)).resolve()
sys.path[:0] = [str(CODE / "src"), str(CODE)]
from phycoflow_reconstruction.evaluation.adaptive_campaign import atomic_json, digest, locked_ledger

GPU_SECONDS = 72 * 3600
PREPARATION_SECONDS = 6 * 3600
EPOCH_EXPOSURES = 2630


def _live_group(group_id):
    """Check only the owned session for live processes; zombies cannot write."""
    for entry in os.scandir("/proc"):
        if not entry.name.isdigit():
            continue
        try:
            with open(f"/proc/{entry.name}/stat", encoding="utf-8") as stream:
                tail = stream.read().rsplit(")", 1)[1].split()
            if int(tail[2]) == group_id and tail[0] not in {"Z", "X"}:
                return True
        except (FileNotFoundError, ProcessLookupError, PermissionError, IndexError, ValueError):
            continue
    return False


def _signal_group(group_id, number):
    try:
        os.killpg(group_id, number)
    except ProcessLookupError:
        pass


def _checked_ref(item):
    if not isinstance(item, dict) or set(item) != {"path", "sha256"}:
        raise ValueError("invalid bound artifact reference")
    path = Path(item["path"]).resolve(strict=True)
    if digest(path) != item["sha256"]:
        raise ValueError("bound artifact bytes changed")
    return path


def actual_exposure(campaign, receipt_path, *, token, reservation):
    """Verify the current lease's complete saved-step chain before charging it."""
    from phycoflow_reconstruction.training.run_store import load_project_checkpoint

    campaign, receipt_path = Path(campaign).resolve(strict=True), Path(receipt_path).resolve(strict=True)
    relative = receipt_path.relative_to(campaign / "operations/trajectories")
    if len(relative.parts) != 3 or relative.name != "receipt.json":
        raise ValueError("trajectory receipt must use its arm and attempt directory")
    arm = relative.parts[0]
    receipt = json.loads(receipt_path.read_text())
    if (receipt.get("schema") != "car_round9_trajectory_v2" or receipt.get("arm") != arm
            or receipt.get("lease_token") != token or receipt.get("test_locked") is not True
            or receipt.get("status") not in {"completed", "failed_or_paused"}
            or receipt.get("training_in_flight") is not False):
        raise ValueError("trajectory identity or completed segment status is not established")
    matrix_path = _checked_ref(receipt.get("matrix"))
    config_directory = (campaign / "configs").resolve(strict=True)
    is_seed_matrix = (matrix_path.parent == config_directory
                      and matrix_path.name.startswith("run_matrix_second_seed")
                      and matrix_path.suffix == ".json")
    if (arm.startswith("SecondSeed_") and not is_seed_matrix
            or not arm.startswith("SecondSeed_")
            and matrix_path != (config_directory / "run_matrix.json").resolve(strict=True)):
        raise ValueError("trajectory matrix differs from the arm's frozen matrix")
    matrix = json.loads(matrix_path.read_text())
    declaration = matrix["arms"][arm]
    steps, start, target = receipt.get("steps_per_epoch"), receipt.get("start_step"), receipt.get("target_age")
    if (matrix.get("schema") != "car_round9_run_matrix_v1" or matrix.get("test_locked") is not True
            or type(steps) is not int or steps < 1
            or matrix.get("steps_per_epoch") != steps or type(start) is not int or start < 0
            or type(target) is not int or not 1 <= target <= min(500, declaration["final_age"])
            or start < declaration["initial_age"] * steps or start > target * steps
            or not isinstance(receipt.get("start_age"), (int, float))
            or not math.isclose(receipt["start_age"], start / steps, rel_tol=0, abs_tol=1e-9)):
        raise ValueError("trajectory start, reporting clock or target is invalid")
    run = Path(receipt["run_dir"]).resolve(strict=True)
    if not run.is_relative_to(campaign / "runs/formal" / arm):
        raise ValueError("checkpoint run is outside the declared arm")
    latest = _checked_ref(receipt.get("latest_checkpoint"))
    if latest != (run / "checkpoints/last.pt").resolve(strict=True):
        raise ValueError("latest checkpoint does not belong to the trajectory run")
    checkpoint = load_project_checkpoint(latest)
    end = checkpoint.get("global_step")
    if type(end) is not int or not start <= end <= target * steps:
        raise ValueError("saved checkpoint step is outside the leased trajectory")
    del checkpoint
    segments = receipt.get("training_segments")
    if not isinstance(segments, list):
        raise ValueError("ordered training segment records are missing")  # noqa: TRY004  # Invalid protocol/schema types retain the public ValueError contract.
    cursor, last_checkpoint = start, None
    for item in segments:
        path = _checked_ref(item)
        if path.parent != receipt_path.parent:
            raise ValueError("training segment belongs to another trajectory attempt")
        segment = json.loads(path.read_text())
        segment_end = segment.get("global_step")
        if (segment.get("schema") != "car_round9_training_result_v1"
                or segment.get("lease_token") != token or segment.get("arm") != arm
                or segment.get("test_locked") is not True or segment.get("start_step") != cursor
                or type(segment_end) is not int or not cursor <= segment_end <= target * steps
                or Path(segment.get("run_dir", "")).resolve() != run):
            raise ValueError("training segment chain is incomplete or belongs to another lease")
        saved = _checked_ref(segment.get("checkpoint"))
        if not saved.is_relative_to(run / "checkpoints") or saved == latest:
            raise ValueError("training segment must retain an immutable checkpoint in this run")
        cursor, last_checkpoint = segment_end, segment["checkpoint"]
    if cursor != end or (segments and last_checkpoint["sha256"] != receipt["latest_checkpoint"]["sha256"]):
        raise ValueError("segment chain and exact latest checkpoint disagree")
    actual = (end - start) / steps
    if not math.isfinite(actual) or actual > reservation + 1e-10:
        raise ValueError("saved progress exceeds the reserved exposure")
    return {"charged_epoch_exposures": actual, "start_step": start, "end_step": end,
            "steps_per_epoch": steps, "trajectory_receipt": {"path": str(receipt_path),
            "sha256": digest(receipt_path)}, "checkpoint": last_checkpoint or receipt["latest_checkpoint"],
            "latest_checkpoint_at_closeout": receipt["latest_checkpoint"]}


def exposure_closeout(campaign, receipt_path, *, token, reservation):
    """Fall back to the full reservation whenever any accounting proof is absent."""
    result = {"charged_epoch_exposures": reservation,
              "exposure_accounting": "conservative full reservation"}
    if receipt_path is not None:
        try:
            result.update(actual_exposure(campaign, receipt_path, token=token, reservation=reservation))
            result["exposure_accounting"] = "validated saved-step actual"
        except Exception as exc:  # noqa: BLE001  # Record exposure-accounting failure without losing enclosing lease evidence.
            result["exposure_validation_error"] = f"{type(exc).__name__}: {exc}"
    return result


def acquire(state, *, token, device, phase, duration, epochs, now):
    """Reserve both resources under the same existing interprocess ledger lock."""
    if not math.isfinite(duration) or not 60 <= duration <= GPU_SECONDS:
        raise ValueError("finite lease duration must fit the 72 GPU-hour ceiling")
    if not math.isfinite(epochs) or not 0 <= epochs <= EPOCH_EXPOSURES:
        raise ValueError("invalid additional reporting-epoch exposure reservation")
    rows = list(state["closed"]) + list(state["active"].values())
    if token in state["active"] or any(row.get("token") == token for row in state["closed"]):
        raise ValueError("lease identity already used")
    committed = lambda row: float(row.get("seconds", row.get("max_seconds", 0)))
    if sum(map(committed, rows)) + duration > GPU_SECONDS:
        raise ValueError("lease exceeds the inclusive 72 GPU-hour ceiling")
    if sum(float(row.get("epoch_exposures", 0)) for row in rows) + epochs > EPOCH_EXPOSURES:
        raise ValueError("lease exceeds the 2,630 additional epoch-exposure ceiling")
    if phase == "preparation":
        prep = [row for row in rows if row["phase"] == "preparation"]
        if sum(map(committed, prep)) + duration > PREPARATION_SECONDS:
            raise ValueError("lease exceeds the six GPU-hour preparation ceiling")
        if sum(float(row.get("epoch_exposures", 0)) for row in prep) + epochs > 30:
            raise ValueError("preparation exceeds the 30-epoch qualification allowance")
    if any(row["gpu_uuid"] == device["uuid"] for row in state["active"].values()):
        raise ValueError("selected runtime device already has an owned lease")
    state["active"][token] = {"token": token, "gpu_uuid": device["uuid"], "phase": phase,
        "start_unix": now, "max_seconds": duration, "epoch_exposures": epochs, "pid": os.getpid()}


def run(args):
    from scripts.posttraining.prepare_car_round4 import device_identity

    campaign = args.campaign.resolve(strict=True)
    storage = Path("/data2/wanglz/PhyCoFlow-MultiFieldReconstruction").resolve(strict=True)
    if not campaign.is_relative_to(storage):
        raise ValueError("Round 9 payloads must reside on verified DATA2 storage")
    runtime = json.loads(args.runtime.read_text())
    selected = str(runtime["cuda_visible_devices"])
    if not selected or "," in selected:
        raise ValueError("one runtime-selected physical GPU is required")
    command = args.child_command[1:] if args.child_command[:1] == ["--"] else args.child_command
    if not command:
        raise ValueError("child command required")
    exposure_receipt = getattr(args, "exposure_receipt", None)
    if exposure_receipt is not None:
        exposure_receipt = exposure_receipt.resolve()
        try:
            relative = exposure_receipt.relative_to(campaign / "operations/trajectories")
        except ValueError as exc:
            raise ValueError("exposure receipt must be inside this campaign's trajectory tree") from exc
        if (args.phase != "learning" or len(relative.parts) != 3 or relative.name != "receipt.json"
                or exposure_receipt.exists()):
            raise ValueError("a new trajectory receipt path is required for learning exposure closeout")
    os.environ["CUDA_VISIBLE_DEVICES"] = selected
    device = device_identity()
    cache = campaign / "cache/keops"
    os.environ["KEOPS_CACHE_FOLDER"] = str(cache)
    # KeOps's CUDA discovery uses this path before its normal directory setup.
    # Preserve the established R8 launcher preparation for parallel devices.
    build = "_".join(platform.uname()[:3]) + "_p" + sys.version.split(" ")[0]
    (cache / (build + "_CUDA_VISIBLE_DEVICES_" + selected)).mkdir(parents=True, exist_ok=True)
    started, token = time.time(), uuid.uuid4().hex
    deadline = started + args.max_seconds
    # Reserve checkpoint and child cleanup inside, not after, the grant.
    cleanup_grace = min(180.0, max(5.0, args.max_seconds * 0.2))
    stop_at = deadline - cleanup_grace
    ledger = campaign / "operations/gpu_ledger.json"
    with locked_ledger(ledger) as state:
        acquire(state, token=token, device=device, phase=args.phase, duration=args.max_seconds,
                epochs=args.epoch_exposures, now=started)
    receipt = {"schema": "car_round9_gpu_lease_v1", "token": token, "label": args.label, "pid": os.getpid(),
        "phase": args.phase, "status": "running", "start_unix": started, "max_seconds": args.max_seconds,
        "epoch_exposures": args.epoch_exposures, "exposure_accounting": "conservative full reservation",
        "device": device, "runtime": {"path": str(args.runtime.resolve()), "sha256": digest(args.runtime)},
        "command": command, "python": sys.executable, "script_sha256": digest(Path(__file__)),
        "gpu_ceiling_seconds": GPU_SECONDS, "additional_epoch_ceiling": EPOCH_EXPOSURES,
        "deadline_unix": deadline, "checkpoint_grace_seconds": cleanup_grace,
        "requested_exposure_receipt": str(exposure_receipt) if exposure_receipt else None}
    atomic_json(campaign / "operations/launches" / f"{token}.json", receipt)
    print(json.dumps({"token": token, "label": args.label, "device": device}), flush=True)
    child, requested, orphaned = None, False, False

    class LeaseStopRequested(RuntimeError):
        pass

    def stop(_signal, _frame):
        nonlocal requested
        requested = True
        if child is not None and child.poll() is None:
            _signal_group(child.pid, signal.SIGTERM)
        raise LeaseStopRequested("lease received a stop signal")

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    try:
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=selected, KEOPS_CACHE_FOLDER=str(cache),
            CAR_ROUND9_LEASE_TOKEN=token, CAR_ROUND9_CAMPAIGN=str(campaign),
            CAR_ROUND9_LEASE_DEADLINE=str(deadline), CAR_ROUND9_LEASE_STOP_AT=str(stop_at),
            CAR_ROUND9_EPOCH_RESERVATION=str(args.epoch_exposures), CAR_REPO_ROOT=str(ROOT))
        child = subprocess.Popen(command, env=env, start_new_session=True)
        code = child.wait(timeout=max(0.01, stop_at - time.time()))
        receipt.update(status="completed" if code == 0 and not requested else "failed", exit_code=code)
        if code or requested:
            raise subprocess.CalledProcessError(code or -signal.SIGTERM, command)
    except BaseException as exc:
        receipt.update(status="failed", error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        cleanup_until = min(deadline - 1.0, time.time() + cleanup_grace)
        if child is not None and child.poll() is None:
            _signal_group(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=max(0.01, cleanup_until - time.time()))
            except subprocess.TimeoutExpired:
                _signal_group(child.pid, signal.SIGKILL)
                try:
                    child.wait(timeout=max(0.0, deadline - time.time()))
                except subprocess.TimeoutExpired as exc:
                    receipt.update(status="failed", cleanup_unresolved=True, end_unix=time.time(),
                                   error="child did not exit before the lease deadline; reservation remains active")
                    atomic_json(campaign / "operations/completions" / f"{token}.json", receipt)
                    raise RuntimeError(receipt["error"]) from exc
        if child is not None and _live_group(child.pid):
            # A direct child may have exited while a descendant still owns the
            # GPU. End only this lease's session before closing its ledger.
            orphaned = True
            _signal_group(child.pid, signal.SIGTERM)
            while time.time() < cleanup_until and _live_group(child.pid):
                time.sleep(min(0.1, max(0.0, cleanup_until - time.time())))
            if _live_group(child.pid):
                _signal_group(child.pid, signal.SIGKILL)
                while time.time() < deadline and _live_group(child.pid):
                    time.sleep(min(0.05, max(0.0, deadline - time.time())))
            receipt.update(status="failed", orphaned_descendant=True,
                           live_group_after_cleanup=_live_group(child.pid))
            if receipt["live_group_after_cleanup"]:
                receipt.update(cleanup_unresolved=True, end_unix=time.time(),
                               error="owned process group remained live at the lease deadline; reservation remains active")
                atomic_json(campaign / "operations/completions" / f"{token}.json", receipt)
                raise RuntimeError(receipt["error"])
        ended = time.time()
        after = resource.getrusage(resource.RUSAGE_CHILDREN)
        receipt.update(end_unix=ended, seconds=ended-started,
            child_user_cpu_seconds=after.ru_utime-usage.ru_utime,
            child_system_cpu_seconds=after.ru_stime-usage.ru_stime,
            cpu_accounting="inside enclosing GPU lease; not charged again")
        closeout = exposure_closeout(campaign, exposure_receipt, token=token,
                                     reservation=args.epoch_exposures)
        receipt.update(closeout)
        with locked_ledger(ledger) as state:
            row = state["active"].pop(token)
            state["closed"].append({**row, "label": args.label, "end_unix": ended,
                                  "seconds": ended-started, "status": receipt["status"],
                                  "reserved_epoch_exposures": args.epoch_exposures,
                                  "epoch_exposures": closeout["charged_epoch_exposures"],
                                  "exposure_accounting": closeout["exposure_accounting"],
                                  **({"exposure_validation_error": closeout["exposure_validation_error"]}
                                     if "exposure_validation_error" in closeout else {})})
        atomic_json(campaign / "operations/completions" / f"{token}.json", receipt)
    if orphaned:
        raise RuntimeError("owned lease child exited before its descendant; the process group was stopped")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--phase", choices=("preparation", "learning", "assessment"), required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--max-seconds", type=float, required=True)
    parser.add_argument("--epoch-exposures", type=float, required=True)
    parser.add_argument("--exposure-receipt", type=Path,
                        help="new trajectory receipt path for validated actual-exposure closeout")
    parser.add_argument("child_command", nargs=argparse.REMAINDER)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
