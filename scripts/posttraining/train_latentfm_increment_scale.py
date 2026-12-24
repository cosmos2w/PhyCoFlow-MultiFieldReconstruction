"""Train continuously and dispatch CPU scoring after each immutable checkpoint."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch

from phycoflow_reconstruction.config import load_config, validate_config
from phycoflow_reconstruction.training.post_training import run_post_training
from phycoflow_reconstruction.training.update_budget import random_epoch_batch_sizes


def dispatch(run, epoch, assessment):
    """Score a durable snapshot in an independent CPU process."""
    destination = assessment / run.name / f"epoch_{epoch:03d}"
    destination.mkdir(parents=True, exist_ok=True)
    if (destination / "assessment.json").is_file():
        return
    checkpoint = run / "checkpoints" / f"epoch_{epoch:03d}.pt"
    evaluator = Path(__file__).with_name("assess_latentfm_increment_scale.py")
    command = [
        sys.executable,
        "-u",
        str(evaluator),
        "--checkpoint",
        str(checkpoint),
        "--epoch",
        str(epoch),
        "--output-dir",
        str(destination),
        "--threads",
        "4",
    ]
    with (destination / "assessment.log").open("a") as log:
        process = subprocess.Popen(
            command,
            env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
            start_new_session=True,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    (destination / "dispatch.json").write_text(
        json.dumps(
            {
                "command": command,
                "pid": process.pid,
                "started": datetime.now(timezone.utc).isoformat(),
            },
            indent=2,
        )
        + "\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    root = args.campaign.resolve(strict=True)
    config = load_config(
        args.resume / "resolved_config.yaml"
        if args.resume
        else root / "configs/increment_scale.yaml"
    )
    validate_config(config)
    if config["coherence"]["scalable_anchored_coherence"]["scale_objective"] != "increment":
        raise ValueError("expected native increment Scale")
    sizes = random_epoch_batch_sizes(config, 8000)
    if (
        sum(sizes) != 800
        or max(sizes) != config["coherence"]["compute_budget"]["batch_size"]
        or max(sizes) != config["optimization"]["batch_size"]
    ):
        raise ValueError("mismatched TRAIN exposure or batch caps")
    horizon = config["optimization"]["epochs"]
    milestones = config["checkpointing"]["epochs"]
    if milestones != [100, 500, 1000, 2000] or horizon != milestones[-1]:
        raise ValueError("expected all four requested milestones")
    # The trainer invokes the budget hook before writing a due checkpoint. At
    # the next accepted action that snapshot and its manifest are both durable.
    due = {epoch * len(sizes) + 1: epoch for epoch in milestones[:-1]}

    def enqueue(run, epoch):
        try:
            dispatch(run, epoch, root / "assessment")
        except OSError as exc:
            print(f"CPU assessment dispatch failed for epoch {epoch}: {exc}", flush=True)

    def record_action(step, run):
        if step == 1 or step == len(sizes):
            label = "first_update" if step == 1 else "first_epoch"
            (args.receipt / f"{label}.json").write_text(
                json.dumps(
                    {
                        "run": str(run),
                        "accepted_updates": step,
                        "utc": datetime.now(timezone.utc).isoformat(),
                        "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(),
                        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
                    },
                    indent=2,
                )
                + "\n"
            )
        if step in due:
            enqueue(run, due[step])
        return False

    run = run_post_training(
        config,
        case_dir=root,
        resume=args.resume,
        budget_stop_requested=record_action,
    )
    enqueue(run, horizon)
    print(run, flush=True)


if __name__ == "__main__":
    main()
