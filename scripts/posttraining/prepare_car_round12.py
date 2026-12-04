#!/usr/bin/env python3
"""Copy the closed R11 accepted state into a distinct R12 continuation child."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path

ARM = "FFM_Progressive100_MemberMSE03_BaseShape_Continue1500to2000_R12"
ACCEPTED_SHA256 = "f62502d67ab28c2c8ffea12cf8530956dbe82dcff26bec2e59c82e4d5dc125f8"


def reference(path):
    path = Path(path).resolve(strict=True)
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return {"path": str(path), "sha256": h.hexdigest()}


def inventory(root):
    result = {}
    for path in sorted(root.rglob("*")):
        relative = str(path.relative_to(root))
        if path.is_symlink():
            result[relative] = {"symlink": str(path.readlink())}
        elif path.is_file():
            result[relative] = {"sha256": reference(path)["sha256"], "bytes": path.stat().st_size}
    return result


def prepare(campaign, parent, checkpoint, attempt):
    campaign, parent, checkpoint = (p.resolve(strict=True) for p in (campaign, parent, checkpoint))
    if not campaign.is_relative_to(Path("/data2/wanglz/PhyCoFlow-MultiFieldReconstruction")):
        raise ValueError("R12 generated state belongs to DATA2")
    if reference(checkpoint)["sha256"] != ACCEPTED_SHA256:
        raise ValueError("the protected accepted epoch-1500 checkpoint is required")
    if reference(parent / "checkpoints/last.pt")["sha256"] != ACCEPTED_SHA256:
        raise ValueError("closed parent rolling state differs from the accepted checkpoint")
    if not checkpoint.is_relative_to(parent / "checkpoints"):
        raise ValueError("accepted checkpoint must belong to the closed parent")
    history = [json.loads(row) for row in (parent / "logs/history.jsonl").read_text().splitlines()]
    if len(history) != 1500 or history[-1]["step"] != 18000:
        raise ValueError("complete cumulative 1500-epoch history is required")
    destination = campaign / "runs/formal" / ARM / attempt
    if destination.exists():
        raise FileExistsError(destination)
    started = time.time()
    before = inventory(parent)
    shutil.copytree(parent, destination, symlinks=True, copy_function=shutil.copy2)
    if inventory(destination) != before or inventory(parent) != before:
        raise ValueError("closed-parent copy differs or parent changed during capture; retain both for diagnosis")
    # Saved scientific config, checkpoint tensors, definitions, and journals
    # remain byte-identical. The new manifest names this distinct execution.
    path = destination / "run_manifest.json"
    manifest = json.loads(path.read_text())
    manifest.update(experiment_name=f"coherence_adaptive_repair/round_12/runs/formal/{ARM}",
        run_id=attempt, continuation_parent={"run": str(parent), "checkpoint": reference(checkpoint),
            "manifest": reference(parent / "run_manifest.json"), "start_epoch": 1500,
            "history_prefix": "verified full byte-for-byte copy through cumulative epoch 1500"})
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    receipt = {"schema": "car_round12_ffm_child_preparation_v1", "status": "completed",
        "parent": str(parent), "run_dir": str(destination), "arm": ARM,
        "checkpoint": reference(destination / "checkpoints/last.pt"),
        "protected_checkpoint": reference(checkpoint),
        "saved_config": reference(destination / "resolved_config.yaml"),
        "original_manifest": reference(parent / "run_manifest.json"),
        "copied_inventory": before, "start_epoch": 1500, "endpoint_epoch": 2000,
        "full_training_state_preserved": True, "history_prefix_copied": True,
        "test_locked": True, "start_unix": started, "end_unix": time.time()}
    output = campaign / "operations" / f"{attempt}_FFM_Child_Preparation.json"
    with output.open("x") as stream:
        json.dump(receipt, stream, indent=2)
        stream.write("\n")
    return output, destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("campaign", "parent", "checkpoint"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--attempt", required=True)
    args = parser.parse_args()
    print(json.dumps(dict(zip(("receipt", "run"), map(str, prepare(args.campaign, args.parent, args.checkpoint, args.attempt))))))


if __name__ == "__main__":
    main()
