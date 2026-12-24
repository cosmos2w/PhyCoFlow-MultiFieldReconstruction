"""Execute one bounded, separately authorized sampler allocation; never submit jobs."""

import argparse
import fcntl
import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path

RELEASE = Path(
    "/home/zituoc/PhyCoFlow/docs/brusselator-sampler-alignment-v1/release.json"
)
RELEASE_SHA = "53d2357be594740e86a89419a8607922d60905cd48172aa935dce3eed61e6245"
ROOT = Path("/scratch/zituoc/phycoflow-scaleup.lG3n7e")
CODE = Path("/home/zituoc/PhyCoFlow/code/PhyCoFlow-MultiFieldReconstruction-main")


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def check_pilot(status, checkpoint, *, job, release, post_hash, total_bytes):
    if (
        status.get("state") != "paused_at_requested_update"
        or status.get("complete") is not False
        or status["allocation"] != job
        or status["release_sha256"] != release
        or status["training"] != {"complete": False, "step": 1}
        or checkpoint["step"] != 1
        or checkpoint["arm"] != "Data"
        or checkpoint["weight"] != 0
        or checkpoint["post_hash"] != post_hash
        or not checkpoint["optimizer_state"]["state"]
    ):
        raise ValueError("pilot must preserve the owned first optimizer update")
    peak = status["peak_allocated_bytes"]
    reserve = 14 * 1024**3
    if not math.isfinite(peak) or not 0 < peak <= total_bytes - reserve:
        raise ValueError("pilot lacks 14 GiB of allocated-memory headroom")
    return {
        "passed": True,
        "peak_allocated_bytes": peak,
        "total_device_bytes": total_bytes,
        "minimum_unallocated_headroom_bytes": reserve,
        "optimizer_step": 1,
        "scope": "resource engineering gate; allocated-memory peak is not total CUDA usage",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    if sha(RELEASE) != RELEASE_SHA:
        raise ValueError("sampler release changed")
    release = json.loads(RELEASE.read_text())
    for path, value in release["files"].items():
        if sha(path) != value:
            raise ValueError("sampler input changed: " + path)
    settings = json.loads(Path(release["settings"]).read_text())
    command = [
        sys.executable,
        "-u",
        "-m",
        "cases.canonical_sampler.run",
        "--release",
        str(RELEASE),
        "--release-sha256",
        RELEASE_SHA,
    ]
    if args.validate_only:
        print(
            json.dumps(
                {
                    "verified_inputs": len(release["files"]),
                    "workers_launched": 0,
                    "command": command,
                    "predecessor": "18104837",
                }
            )
        )
        return
    job = os.environ.get("SLURM_JOB_ID", "")
    if not job.isdecimal() or job in settings["excluded_allocations"]:
        raise ValueError("separately authorized sampler allocation required")
    info = subprocess.check_output(["scontrol", "show", "job", job, "-o"], text=True)
    if any(
        token not in info
        for token in (
            "JobName=phycoflow-sampler-v1 ",
            "Account=cnteef ",
            "JobState=RUNNING ",
        )
    ):
        raise ValueError("allocation identity mismatch")
    accounting = subprocess.check_output(
        [
            "sacct",
            "-n",
            "-X",
            "-j",
            "18104837",
            "--format=JobIDRaw,State",
            "--parsable2",
        ],
        text=True,
    )
    states = [
        line.split("|")[1].strip()
        for line in accounting.splitlines()
        if line.split("|")[0] == "18104837"
    ]
    prior = json.loads(
        (ROOT / "canonical_continuation_v1/18104837/status.json").read_text()
    )
    if (
        states != ["COMPLETED"]
        or prior.get("complete") is not True
        or prior["state"] != "complete"
    ):
        raise ValueError(
            "archived cohorts and KS residual completion required before sampler trial"
        )
    import torch

    if not torch.cuda.is_available():
        raise ValueError("owned CUDA device required")
    total = torch.cuda.get_device_properties(0).total_memory
    base = Path(settings["output"])
    wrapper_lock = (base / "allocation_wrapper.lock").open("a")
    fcntl.flock(wrapper_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    # This submission is a fresh pilot only; stopped future work needs a separate resume decision.
    if any(
        (base / arm / "alignment_v1/Data/resume.pt").exists()
        for arm in settings["arms"]
    ):
        raise ValueError(
            "existing sampler optimization requires explicit resume review"
        )
    out = base / "allocation_v1" / job
    out.mkdir(parents=True)

    def receipt(value):
        target = out / "status.json"
        tmp = target.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(
                {
                    "allocation": job,
                    "release_sha256": RELEASE_SHA,
                    "confirmation_claim": False,
                    **value,
                },
                indent=2,
            )
            + "\n"
        )
        tmp.replace(target)

    receipt({"state": "pilot", "complete": False})
    command += ["--allocation", job]
    try:
        subprocess.run(
            command + ["--arm", "Align32", "--max-updates", "1"], cwd=CODE, check=True
        )
        run = base / "Align32"
        status = json.loads((run / "trial_status.json").read_text())
        checkpoint_path = run / "alignment_v1/Data/resume.pt"
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        post = json.loads((run / "alignment_v1/protocol.json").read_text())
        gate = check_pilot(
            status,
            checkpoint,
            job=job,
            release=RELEASE_SHA,
            post_hash=digest(post),
            total_bytes=total,
        )
        del checkpoint
        gate["optimizer_checkpoint_sha256"] = sha(checkpoint_path)
        (out / "pilot-gate.json").write_text(json.dumps(gate, indent=2) + "\n")
        receipt({"state": "pilot_passed", "complete": False, "gate": gate})
        completed = {}
        for arm in ("Align32", "Align8_updates", "Align8_calls"):
            subprocess.run(command + ["--arm", arm], cwd=CODE, check=True)
            status_path = base / arm / "trial_status.json"
            value = json.loads(status_path.read_text())
            if (
                value.get("complete") is not True
                or value["training"]["steps"] != settings["arms"][arm]["post"]["steps"]
            ):
                raise ValueError(
                    "alignment arm did not complete its declared budget: " + arm
                )
            completed[arm] = {"status": str(status_path), "sha256": sha(status_path)}
            receipt({"state": arm, "complete": False, "completed": completed})
        receipt(
            {
                "state": "complete",
                "complete": True,
                "completed": completed,
                "goal_complete": False,
            }
        )
    except BaseException as error:
        receipt({"state": "failed", "complete": False, "error": repr(error)})
        raise


if __name__ == "__main__":
    main()
