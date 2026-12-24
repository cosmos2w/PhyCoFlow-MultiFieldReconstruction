"""Pinned sampler-alignment trial; no allocation submission or automatic worker launch."""

import argparse
import fcntl
import json
import os
import socket
import subprocess
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import torch

from cases.canonical_extension.data import file_sha256
from cases.canonical_extension.post import CanonicalPost
from cases.canonical_extension.supplement_evaluation import evaluate_supplement
from cases.canonical_extension.training import CanonicalExperiment, write_json
from cases.canonical_extension.training_data import CanonicalData
from cases.canonical_sampler.experiment import import_base


def record_status(path, value):
    """Keep pilot memory/failure evidence when the latest status is replaced on resume."""
    write_json(path.parent / "trial_events" / f"{uuid4().hex}.json", value)
    write_json(path, value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--release-sha256", required=True)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--allocation")
    parser.add_argument("--arm")
    parser.add_argument("--max-updates", type=int)
    args = parser.parse_args()
    if file_sha256(args.release) != args.release_sha256:
        raise ValueError("release identity changed")
    release = json.loads(args.release.read_text())
    for path, digest in release["files"].items():
        if file_sha256(Path(path)) != digest:
            raise ValueError("pinned input changed: " + path)
    settings = json.loads(Path(release["settings"]).read_text())
    if args.arm and args.arm not in settings["arms"]:
        raise ValueError("unknown frozen arm")
    if args.max_updates is not None and (args.max_updates < 1 or not args.arm):
        raise ValueError("a positive partial budget requires one explicit arm")
    if not args.prepare_only:
        job = os.environ.get("SLURM_JOB_ID", "")
        if (
            not args.allocation
            or job != args.allocation
            or job in settings["excluded_allocations"]
        ):
            raise ValueError("a separately recorded project allocation is required")
        job_info = subprocess.check_output(
            ["scontrol", "show", "job", job, "-o"], text=True
        )
        if (
            "JobName=phycoflow-sampler-v1 " not in job_info
            or "JobState=RUNNING " not in job_info
        ):
            raise ValueError("this job is not the separately allocated sampler trial")
        if "Account=cnteef " not in job_info or not torch.cuda.is_available():
            raise ValueError("expected project account and CUDA allocation required")
    output = Path(settings["output"])
    output.mkdir(parents=True, exist_ok=True)
    lock = (output / "execution.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    write_json(output / "release.json", release)
    cfg = json.loads(Path(settings["source_config"]).read_text())
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    data = CanonicalData(
        **{**cfg["data"], "device": "cpu" if args.prepare_only else "cuda"}
    )
    status = None
    try:
        source = CanonicalExperiment(cfg["training"], data, settings["source_output"])
        if file_sha256(source.output / "Base/best.pt") != settings["source_sha256"]:
            raise ValueError("source checkpoint changed")
        records = {}
        for name, arm in settings["arms"].items():
            if args.arm and name != args.arm:
                continue
            exp = import_base(
                source, output / name, sampling_steps=arm["sampling_steps"]
            )
            if args.prepare_only:
                records[name] = {
                    "config_hash": exp.config_hash,
                    "origin_kind": "authenticated_weight_import",
                }
                continue
            status = exp.output / "trial_status.json"
            record_status(
                status,
                {
                    "state": "running",
                    "complete": False,
                    "allocation": args.allocation,
                    "host": socket.gethostname(),
                    "release_sha256": args.release_sha256,
                },
            )
            torch.cuda.reset_peak_memory_stats()
            start = perf_counter()
            post = CanonicalPost(exp, arm["post"], profile="alignment_v1")
            result = post.train_child("Data", 0, max_updates=args.max_updates)
            peak = torch.cuda.max_memory_allocated()
            if not result["complete"]:
                record_status(
                    status,
                    {
                        "state": "paused_at_requested_update",
                        "complete": False,
                        "training": result,
                        "peak_allocated_bytes": peak,
                        "invocation_seconds": perf_counter() - start,
                        "allocation": args.allocation,
                        "release_sha256": args.release_sha256,
                    },
                )
                return
            evaluations = {}
            for label, checkpoint, mode, grid in [
                ("Frozen", "Base/best.pt", "raw", None),
                ("Aligned", "alignment_v1/Data/best.pt", "raw", None),
                ("Aligned+Smoothing32", "alignment_v1/Data/best.pt", "smooth", 32),
            ]:
                path = exp.output / "validation" / f"{label}.json"
                evaluate_supplement(
                    exp,
                    checkpoint,
                    path,
                    split="validation",
                    mode=mode,
                    grid=grid,
                    common_grids=[64, 128],
                    draws=2,
                    batch_size=4,
                    frames=[1, 120, 239],
                )
                evaluations[label] = {"path": str(path), "sha256": file_sha256(path)}
            record = {
                "state": "complete",
                "complete": True,
                "training": result,
                "evaluations": evaluations,
                "peak_allocated_bytes": max(peak, torch.cuda.max_memory_allocated()),
                "invocation_seconds": perf_counter() - start,
                "allocation": args.allocation,
                "release_sha256": args.release_sha256,
                "confirmation_claim": False,
            }
            record_status(status, record)
            records[name] = record
        write_json(
            output / ("prepared.json" if args.prepare_only else "invocation.json"),
            {
                "prepared_only": args.prepare_only,
                "release_sha256": args.release_sha256,
                "arms": records,
                "confirmation_claim": False,
                "goal_complete": False,
            },
        )
    except BaseException as error:
        if status is not None:
            record_status(
                status,
                {
                    "state": "failed",
                    "complete": False,
                    "error": repr(error),
                    "allocation": args.allocation,
                    "release_sha256": args.release_sha256,
                },
            )
        raise
    finally:
        data.close()


if __name__ == "__main__":
    main()
