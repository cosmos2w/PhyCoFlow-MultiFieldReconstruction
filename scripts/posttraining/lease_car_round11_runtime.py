#!/usr/bin/env python3
"""Apply the current runtime device policy before invoking a frozen R11 lease.

Policy and device selection remain campaign runtime data. This module imports
no GPU or scientific code, probes no device and touches no ledger. The frozen
lease remains responsible for ownership, accounting and safe-save deadlines.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path


def reference(path):
    path = Path(path).resolve(strict=True)
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def runtime_reference(campaign, item):
    relative = Path(item["path"])
    if relative.is_absolute():
        raise ValueError("runtime policy references must be campaign-relative")
    path = (campaign / relative).resolve(strict=True)
    if not path.is_relative_to(campaign / "operations") or reference(path)["sha256"] != item["sha256"]:
        raise ValueError("runtime policy reference changed or escaped campaign operations")
    return path


def authorize_runtime(campaign, runtime):
    """Pure file validation, deliberately before lease loading or device probes."""
    campaign, runtime = Path(campaign).resolve(strict=True), Path(runtime).resolve(strict=True)
    active_path = campaign / "operations/runtime_policy_active.json"
    active = json.loads(active_path.read_text())
    if active.get("schema") != "car_round11_active_runtime_policy_v1" or active.get("status") != "active":
        raise ValueError("an active campaign runtime policy is required")
    policy_path = runtime_reference(campaign, active["policy"])
    policy = json.loads(policy_path.read_text())
    if policy.get("schema") != "car_round11_runtime_device_policy_v1" or policy.get("status") != "enforced":
        raise ValueError("an enforced runtime device policy is required")
    declaration = json.loads(runtime.read_text())
    selector = str(declaration.get("cuda_visible_devices", ""))
    if (not runtime.is_relative_to(campaign / "operations") or not selector
            or selector not in policy.get("allowed_cuda_visible_devices", [])
            or (policy.get("identifier_kind") == "physical_index" and not selector.isdecimal())):
        raise ValueError("runtime device policy denies selector " + repr(selector) + "; no probe or lease attempted")
    # Preserve the hash-bound manifest used by the active job; never rewrite it.
    runtime_reference(campaign, policy["protected_runtime"])
    guard = runtime_reference(campaign, active["guard"])
    return {"selector": selector, "runtime": declaration, "runtime_ref": reference(runtime),
        "active_policy": reference(active_path), "policy": reference(policy_path), "guard": reference(guard)}


def frozen_lease(receipt_path):
    receipt_path = Path(receipt_path).resolve(strict=True)
    receipt = json.loads(receipt_path.read_text())
    root = Path(receipt["code_root"]).resolve(strict=True)
    relative = "scripts/posttraining/lease_car_round11.py"
    records = {row["path"]: row["sha256"] for row in receipt["files"]}
    lease = root / relative
    if (receipt.get("status") != "frozen" or receipt_path != root / "execution_receipt.json"
            or reference(lease)["sha256"] != records.get(relative)):
        raise ValueError("the qualified frozen R11 lease is required")
    return lease


def invoke_lease(command, env):
    """Keep the qualified lease's existing safe-save signal handling reachable."""
    child = subprocess.Popen(command, env=env)
    def forward(sig, _frame):
        if child.poll() is None:
            child.send_signal(sig)
    old = {sig: signal.signal(sig, forward) for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        return child.wait()
    finally:
        for sig, previous in old.items():
            signal.signal(sig, previous)


def run(args):
    campaign = args.campaign.resolve(strict=True)
    admission = authorize_runtime(campaign, args.runtime)
    if reference(Path(__file__))["sha256"] != admission["guard"]["sha256"]:
        raise ValueError("invoke the current snapshotted runtime guard")
    lease = frozen_lease(args.code_receipt)
    if args.validate_only:
        print(json.dumps({"status": "allowed", "selector": admission["selector"], "policy": admission["policy"],
            "code_receipt": reference(args.code_receipt), "device_probe": False, "lease_attempted": False}, sort_keys=True))
        return
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        raise ValueError("a qualified worker command is required")
    # Pass an immutable copy of the admitted selection, closing the interval
    # between policy validation and the frozen lease reading its runtime file.
    folder = Path(admission["guard"]["path"]).parent / "runtime_admissions"
    folder.mkdir(parents=True, exist_ok=True)
    token = uuid.uuid4().hex
    snapshot = folder / f"{token}_runtime.json"
    with snapshot.open("x") as handle:
        json.dump(admission["runtime"], handle, sort_keys=True, indent=2); handle.write("\n")
    snapshot.chmod(0o444)
    record = {"schema": "car_round11_runtime_admission_v1", "status": "admitted", "start_unix": time.time(),
        "selector": admission["selector"], "original_runtime": admission["runtime_ref"], "runtime_snapshot": reference(snapshot),
        "policy": admission["policy"], "active_policy": admission["active_policy"], "guard": admission["guard"],
        "code_receipt": reference(args.code_receipt), "no_fallback": True, "no_reservation_retry": True, "test_locked": True}
    record_path = folder / f"{token}_admission.json"
    with record_path.open("x") as handle:
        json.dump(record, handle, sort_keys=True, indent=2); handle.write("\n")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=admission["selector"])
    exit_code = invoke_lease([sys.executable, str(lease), "--campaign", str(campaign), "--runtime", str(snapshot),
        "--phase", args.phase, "--label", args.label, "--max-seconds", str(args.max_seconds), "--", *command], env=env)
    record.update(status="completed" if exit_code == 0 else "failed_or_paused", end_unix=time.time(), exit_code=exit_code)
    record_path.write_text(json.dumps(record, sort_keys=True, indent=2)+"\n")
    if exit_code:
        raise RuntimeError("guarded lease failed; preserve its state and report. No fallback or reservation retry was attempted")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("campaign", "runtime", "code-receipt"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--phase", choices=("preparation", "learning", "assessment"), required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--max-seconds", type=float, required=True)
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
