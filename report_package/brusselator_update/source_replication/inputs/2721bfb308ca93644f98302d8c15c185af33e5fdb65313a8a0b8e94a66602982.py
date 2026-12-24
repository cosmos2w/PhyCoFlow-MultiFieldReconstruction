"""Run the declared four-source replication in one separately authorized allocation."""

import argparse
import fcntl
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CODE = ROOT / "code/PhyCoFlow-MultiFieldReconstruction-main"


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024**2), b""):
            h.update(block)
    return h.hexdigest()


def check_allocation(text, job):
    fields = dict(part.split("=", 1) for part in text.split() if "=" in part)
    expected = {
        "JobId": job,
        "JobName": "phycoflow-br-filtered-v1",
        "Account": "cnteef",
        "JobState": "RUNNING",
        "Partition": "gpu-h100",
        "NumNodes": "1",
        "NumCPUs": "12",
        "NumTasks": "1",
        "TimeLimit": "04:00:00",
        "Requeue": "0",
        "Restarts": "0",
    }
    if not job.isdecimal() or any(fields.get(k) != v for k, v in expected.items()):
        raise ValueError("owned named four-hour allocation required")
    tres = dict(
        part.split("=", 1)
        for part in fields.get("AllocTRES", "").split(",")
        if "=" in part
    )
    if any(
        tres.get(k) != v
        for k, v in {
            "cpu": "12",
            "mem": "125G",
            "node": "1",
            "gres/gpu": "1",
            "gres/gpu:h100": "1",
        }.items()
    ):
        raise ValueError("one H100 and the declared host resources required")
    return fields


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--release-sha256", required=True)
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--source-seed", type=int)
    args = parser.parse_args()
    if sha(args.release) != args.release_sha256:
        raise ValueError("execution release changed")
    release = json.loads(args.release.read_text())
    for path, expected in release["files"].items():
        if sha(path) != expected:
            raise ValueError("released input changed: " + path)
    plan_path, imports_path = Path(release["plan"]), Path(release["imports"])
    plan = json.loads(plan_path.read_text())
    imports = json.loads(imports_path.read_text())
    if [s["seed"] for s in plan["sources"]] != [143, 144, 145, 146] or plan[
        "training_updates"
    ] != 22000:
        raise ValueError("declared replication cohort or budget changed")
    for record in imports:
        raw = Path(plan["output"]) / f"seed{record['seed']}/raw"
        if (
            sha(raw / "Base/best.pt") != record["imported_checkpoint_sha256"]
            or sha(raw / "Base/complete.json") != record["imported_completion_sha256"]
        ):
            raise ValueError("prepared source import changed")
    if args.validate_only:
        print(
            json.dumps(
                {
                    "verified_inputs": len(release["files"]),
                    "prepared_sources": len(imports),
                    "workers_launched": 0,
                }
            )
        )
        return
    job = os.environ.get("SLURM_JOB_ID", "")
    if not job.isdecimal():
        raise ValueError("explicit scheduler allocation required")
    info = subprocess.check_output(["scontrol", "show", "job", job, "-o"], text=True)
    check_allocation(info, job)
    sys.path.insert(0, str(CODE))
    import torch
    from cases.canonical_extension.training import CanonicalExperiment, write_json
    from cases.canonical_extension.training_data import CanonicalData
    from cases.canonical_filtered.replication import run_source

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise ValueError("one allocated CUDA device required")
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    if args.source_seed is not None:
        item = next((v for v in plan["sources"] if v["seed"] == args.source_seed), None)
        if item is None:
            raise ValueError("source seed outside the frozen cohort")
        source_lock = (
            Path(plan["output"]) / f"seed{args.source_seed}/worker.lock"
        ).open("a")
        fcntl.flock(source_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cfg = json.loads(Path(item["config"]).read_text())
        data = CanonicalData(**{**cfg["data"], "device": "cuda"})
        try:
            source = CanonicalExperiment(cfg["training"], data, item["source"])
            run_source(
                source,
                Path(plan["output"]) / f"seed{args.source_seed}",
                post_settings=plan["post"],
                grid=plan["grid"],
                common_grids=plan["common_grids"],
                frames=plan["frames"],
                sampling_steps=plan["sampling_steps"],
                archived_checkpoint="post_v1/Data/best.pt",
            )
            folder = Path(plan["output"]) / f"seed{args.source_seed}"
            write_json(
                folder / "execution.json",
                {
                    "source_seed": args.source_seed,
                    "release_sha256": args.release_sha256,
                    "source_status_sha256": sha(folder / "source_status.json"),
                    "job": job,
                },
            )
        finally:
            data.close()
        return
    output = Path(plan["output"])
    lock = (output / "allocation.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if any(
        (output / f"seed{s}/raw/alignment_v1").exists()
        or (output / f"seed{s}/source_status.json").exists()
        for s in (143, 144, 145, 146)
    ):
        raise ValueError("existing optimization needs a separate resume review")
    allocation = output / "allocation-v1" / job
    allocation.mkdir(parents=True, exist_ok=False)
    (output / "execution-release.json").write_bytes(args.release.read_bytes())
    (allocation / "scontrol.txt").write_text(info)
    base = {
        "job": job,
        "release_sha256": args.release_sha256,
        "confirmation_claim": False,
    }
    write_json(
        allocation / "status.json", {**base, "state": "running", "complete": False}
    )
    try:
        for seed in (143, 144, 145, 146):
            subprocess.run(
                [
                    sys.executable,
                    "-u",
                    str(Path(__file__)),
                    "--release",
                    str(args.release),
                    "--release-sha256",
                    args.release_sha256,
                    "--source-seed",
                    str(seed),
                ],
                cwd=CODE,
                check=True,
            )
            status = json.loads((output / f"seed{seed}/source_status.json").read_text())
            if status["complete"] is not True or status["training"]["steps"] != 5500:
                raise ValueError("source worker did not finish the full budget")
            write_json(
                allocation / "status.json",
                {**base, "state": f"completed_source_{seed}", "complete": False},
            )
        report = output / "report-v1"
        subprocess.run(
            [
                sys.executable,
                str(HERE / "collect_replication.py"),
                "--plan",
                str(plan_path),
                "--imports",
                str(imports_path),
                "--plan-sha256",
                release["files"][str(plan_path)],
                "--imports-sha256",
                release["files"][str(imports_path)],
                "--output",
                str(report),
            ],
            check=True,
        )
        subprocess.run(
            [
                sys.executable,
                str(HERE / "verify_replication.py"),
                "--report",
                str(report),
                "--analysis-sha256",
                sha(report / "analysis.json"),
            ],
            check=True,
        )
        write_json(
            allocation / "status.json",
            {
                **base,
                "state": "complete",
                "complete": True,
                "analysis_sha256": sha(report / "analysis.json"),
                "verification_sha256": sha(report / "independent-verification.json"),
                "goal_complete": False,
            },
        )
    except BaseException as error:
        write_json(
            allocation / "status.json",
            {**base, "state": "failed", "complete": False, "error": repr(error)},
        )
        raise


if __name__ == "__main__":
    main()
