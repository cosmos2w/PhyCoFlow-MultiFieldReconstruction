#!/usr/bin/env python3
"""Freeze the selected current source/scripts into an R11-owned code capsule."""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

CODE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(CODE / "src"), str(CODE)]
from phycoflow_reconstruction.evaluation.adaptive_campaign import atomic_json, digest
from scripts.posttraining.prepare_car_round11 import campaign_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--name", required=True)
    args = parser.parse_args()
    if not args.name or any(character not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for character in args.name):
        raise ValueError("descriptive immutable capsule name required")
    campaign = campaign_path(args.campaign)
    target = campaign / "sources/code" / args.name
    target.mkdir(parents=True, exist_ok=False)
    commands = (["git", "ls-files", "-z", "--", "src", "scripts", "pyproject.toml"],
                ["git", "ls-files", "-z", "--others", "--exclude-standard", "--", "src", "scripts"])
    paths = sorted({path for command in commands for path in subprocess.check_output(command, cwd=CODE).decode().split("\0") if path})
    bindings = []
    started = time.time()
    for relative in paths:
        source, destination = CODE / relative, target / relative
        if source.is_symlink() or not source.is_file():
            raise ValueError("code capsule requires ordinary files: " + relative)
        before = digest(source)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        if digest(source) != before or digest(destination) != before:
            raise ValueError("source changed during snapshot: " + relative)
        bindings.append({"path": relative, "sha256": before})
    patch = target / "working_source_changes.patch"
    patch.write_bytes(subprocess.check_output(["git", "diff", "--binary", "HEAD", "--", "src", "scripts", "pyproject.toml"], cwd=CODE))
    receipt = {"schema": "car_round11_code_capsule_v1", "status": "frozen", "code_root": str(target),
        "execution_checkout": str(CODE), "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=CODE, text=True).strip(),
        "working_status": subprocess.check_output(["git", "status", "--short"], cwd=CODE, text=True),
        "files": bindings, "created_unix": time.time(), "wall_seconds": time.time()-started,
        "working_source_patch": {"path": str(patch), "sha256": digest(patch)},
        "python": sys.executable, "test_locked": True,
        "policy": "Frozen source import tree; CAR_REPO_ROOT selects the original dataset/case ownership. No scientific artifact is copied or rewritten."}
    atomic_json(target / "execution_receipt.json", receipt)
    # Preserve the capsule itself; cache, dataset and run identities stay with
    # their current owners rather than being duplicated into a code snapshot.
    os.chmod(target / "execution_receipt.json", 0o444)
    print(target / "execution_receipt.json")


if __name__ == "__main__":
    main()
