"""Execute a separately authorized bounded KS search; never submit or resubmit jobs."""

import argparse
import fcntl
import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from time import perf_counter

EXCLUDED_JOBS = {"18037781", "18104837", "18109192", "18037809"}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def check_allocation(text, *, job, uid):
    fields = dict(token.split("=", 1) for token in text.split() if "=" in token)
    expected = {
        "JobId": job,
        "JobName": "phycoflow-ks-post-v1",
        "Account": "cnteef",
        "JobState": "RUNNING",
        "Partition": "gpu-h100",
        "NumNodes": "1",
        "NumCPUs": "12",
        "Requeue": "0",
        "TimeLimit": "08:00:00",
    }
    if (
        not job.isdecimal()
        or job in EXCLUDED_JOBS
        or any(fields.get(k) != v for k, v in expected.items())
        or not fields.get("UserId", "").endswith(f"({uid})")
    ):
        raise ValueError(
            "Require the owned, separately authorized bounded KS allocation"
        )
    tres = dict(
        item.split("=", 1)
        for item in fields.get("AllocTRES", "").split(",")
        if "=" in item
    )
    if any(
        tres.get(k) != v
        for k, v in {"cpu": "12", "mem": "125G", "node": "1", "gres/gpu": "1"}.items()
    ):
        raise ValueError("Allocated resources differ from the bounded request")
    return fields


def check_first_update(state, *, post_hash, arm, weight, peak, total):
    optimizer = state.get("optimizer_state", {}).get("state", {})
    if (
        state.get("step") != 1
        or state.get("post_hash") != post_hash
        or state.get("arm") != arm
        or state.get("weight") != weight
        or not optimizer
        or any(float(v["step"]) != 1 for v in optimizer.values())
    ):
        raise ValueError(
            "First update must preserve the expected optimizer and candidate identity"
        )
    reserve = 14 * 1024**3
    if not math.isfinite(peak) or not 0 < peak <= total - reserve:
        raise ValueError("First update lacks the 14 GiB allocated-memory reserve")
    return {
        "passed": True,
        "optimizer_step": 1,
        "peak_allocated_bytes": peak,
        "total_device_bytes": total,
        "minimum_unallocated_bytes": reserve,
        "scope": "Allocated-memory peak; not total CUDA usage or a guarantee for every batch",
    }


def next_chunk(step):
    if not isinstance(step, int) or not 0 <= step <= 300:
        raise ValueError("Optimizer step must lie within the fixed 300-update budget")
    return min(300 - step, 50 - step % 50)


def validate_release(path, digest):
    if sha(path) != digest:
        raise ValueError("Execution release checksum changed")
    release = json.loads(Path(path).read_text())
    if not release["files"]:
        raise ValueError("Execution release has no authenticated inputs")
    for name, expected in release["files"].items():
        if sha(name) != expected:
            raise ValueError("Execution input changed: " + name)
    return release


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--release-sha256", required=True)
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    release = validate_release(args.release, args.release_sha256)
    if release["type"] != "ks_residual_matched_post_execution_v1":
        raise ValueError("Wrong execution release type")
    for key in ("source_config", "collection_lock", "cpu_review"):
        if release[key] not in release["files"]:
            raise ValueError("Required release input is not authenticated: " + key)
    cfg = json.loads(Path(release["source_config"]).read_text())
    lock = json.loads(Path(release["collection_lock"]).read_text())
    review = json.loads(Path(release["cpu_review"]).read_text())
    if (
        review["batches"] != 8
        or review["cpu_supported_variant"] != release["variant"]
        or review["source_sha256"] != lock["source_sha256"]
        or cfg["output"] != lock["source_root"]
        or cfg["training"]["sampling_steps"] != 8
        or cfg["training"]["seed"] != 142
        or sum(c["steps"] for c in lock["plan"]["candidates"])
        != release["maximum_updates"]
        or not 0 < release["maximum_updates"] <= 14700
    ):
        raise ValueError("Source, activity review or fixed search budget mismatch")
    if args.validate_only:
        print(
            json.dumps(
                {
                    "verified_inputs": len(release["files"]),
                    "variant": release["variant"],
                    "candidates": len(lock["plan"]["candidates"]),
                    "maximum_updates": release["maximum_updates"],
                    "workers_launched": 0,
                }
            )
        )
        return
    job = os.environ.get("SLURM_JOB_ID", "")
    if not job.isdecimal() or job in EXCLUDED_JOBS:
        raise ValueError("A separately authorized KS allocation is required")
    scheduler = subprocess.check_output(
        ["scontrol", "show", "job", job, "-o"], text=True
    )
    allocation = check_allocation(scheduler, job=job, uid=os.getuid())
    root = Path(__file__).resolve().parents[2]
    prior_path = Path(
        "/scratch/zituoc/phycoflow-scaleup.lG3n7e/canonical_continuation_v1/18104837/status.json"
    )
    prior = json.loads(prior_path.read_text())
    state = subprocess.check_output(
        [
            "sacct",
            "-n",
            "-X",
            "-j",
            "18104837",
            "--format=JobIDRaw,State,ExitCode",
            "--parsable2",
        ],
        text=True,
    )
    if (
        "18104837|COMPLETED|0:0" not in state
        or prior.get("complete") is not True
        or any(code != 0 for code in prior["finished"].values())
    ):
        raise ValueError(
            "Successful completion of the authorized predecessor is required"
        )
    project = root / "code/PhyCoFlow-MultiFieldReconstruction-main"
    sys.path.insert(0, str(project))
    sys.path.insert(0, str(project / "src"))
    import torch
    from cases.canonical_extension.training import write_json
    from cases.canonical_extension.training_data import CanonicalData
    from cases.canonical_matched.collection import collect_validation
    from cases.canonical_matched.execution import MatchedSearch
    from cases.canonical_matched.plan import select_search_means
    from cases.canonical_residual.training import ResidualExperiment

    if (
        not torch.cuda.is_available()
        or torch.cuda.device_count() != 1
        or "H100" not in torch.cuda.get_device_name(0)
    ):
        raise ValueError("Exactly one owned H100 must be visible")
    free, total = torch.cuda.mem_get_info()
    if free < 14 * 1024**3:
        raise ValueError("Insufficient free device memory before calibration")
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    source = Path(lock["source_root"])
    wrapper_lock = (source / ".matched_post_v1.driver.lock").open("a")
    fcntl.flock(wrapper_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    output = source / lock["profile"]
    identity = {
        "release_sha256": args.release_sha256,
        "source_sha256": lock["source_sha256"],
        "maximum_updates": release["maximum_updates"],
    }
    owner = output / "driver_identity.json"
    if output.exists():
        if (
            not args.resume
            or not owner.exists()
            or json.loads(owner.read_text()) != identity
        ):
            raise ValueError(
                "Preserve existing search; explicit matching-release resume is required"
            )
    else:
        if args.resume:
            raise ValueError("No existing search to resume")
        output.mkdir()
        write_json(owner, identity)
    run = output / "allocations" / job
    run.mkdir(parents=True)
    write_json(run / "allocation.json", allocation)
    write_json(
        run / "runtime.json",
        {
            "python": sys.version,
            "torch": torch.__version__,
            "cuda_runtime": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
            "device": torch.cuda.get_device_name(0),
            "total_device_bytes": total,
            "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "cpu_threads": torch.get_num_threads(),
            "cudnn_benchmark": False,
            "matmul_tf32": False,
        },
    )
    completed = {}

    def status(phase, **extra):
        write_json(
            run / "status.json",
            {
                **identity,
                "allocation": job,
                "phase": phase,
                "complete": phase == "complete",
                "completed_candidates": completed,
                "confirmation_claim": False,
                "goal_complete": False,
                **extra,
            },
        )

    data = None
    try:
        status("calibration")
        data = CanonicalData(**{**cfg["data"], "device": "cuda"})
        experiment = ResidualExperiment(cfg["training"], data, cfg["output"])
        settings = lock["post_settings"]["2e-05"]
        search = MatchedSearch(
            experiment, settings, lock["plan"], profile=lock["profile"]
        )
        search.prepare()
        for candidate in lock["plan"]["candidates"]:
            candidate_id = candidate["id"]
            post = search.posts[candidate["lr"]]
            label = (
                "Data"
                if candidate["arm"] == "Data"
                else f"{candidate['arm']}_w{candidate['weight']:g}"
            )
            child = post.output / label
            resume = child / "resume.pt"
            gate_path = output / "memory_gates" / (candidate_id + ".json")
            if not resume.exists():
                status("first_update", candidate=candidate_id)
                torch.cuda.reset_peak_memory_stats()
                result = search.train_candidate(candidate_id, max_updates=1)
                if result != {"complete": False, "step": 1}:
                    raise ValueError(
                        "First-update trial did not stop at one preserved update"
                    )
                checkpoint = torch.load(resume, map_location="cpu", weights_only=False)
                gate = check_first_update(
                    checkpoint,
                    post_hash=post.post_hash,
                    arm=candidate["arm"],
                    weight=candidate["weight"],
                    peak=torch.cuda.max_memory_allocated(),
                    total=total,
                )
                del checkpoint
                gate.update(
                    candidate=candidate_id,
                    post_hash=post.post_hash,
                    source_sha256=search.source_hash,
                    allocation=job,
                    first_optimizer_checkpoint_sha256=sha(resume),
                )
                write_json(gate_path, gate)
                write_json(
                    gate_path.with_suffix(".sha256.json"), {"sha256": sha(gate_path)}
                )
                step = 1
            else:
                checksum = gate_path.with_suffix(".sha256.json")
                if (
                    not gate_path.exists()
                    or not checksum.exists()
                    or json.loads(checksum.read_text())["sha256"] != sha(gate_path)
                ):
                    raise ValueError(
                        "Existing optimizer requires its authenticated first-update memory gate"
                    )
                gate = json.loads(gate_path.read_text())
                if (
                    not gate["passed"]
                    or gate["post_hash"] != post.post_hash
                    or gate["candidate"] != candidate_id
                    or gate["source_sha256"] != search.source_hash
                ):
                    raise ValueError("Existing memory gate identity changed")
                checkpoint = torch.load(resume, map_location="cpu", weights_only=False)
                step = checkpoint["step"]
                del checkpoint
                next_chunk(step)
            while not (child / "complete.json").exists():
                status("training", candidate=candidate_id, preserved_step=step)
                result = search.train_candidate(
                    candidate_id, max_updates=next_chunk(step) or 1
                )
                step = result["steps"] if result["complete"] else result["step"]
            status("validation", candidate=candidate_id)
            evaluation_path = output / "validation" / (candidate_id + ".json")
            cached = evaluation_path.exists()
            started = perf_counter()
            search.evaluate_candidate(candidate_id)
            torch.cuda.synchronize()
            write_json(
                run / "evaluation_times" / (candidate_id + ".json"),
                {
                    "seconds": perf_counter() - started,
                    "cache_present_before": cached,
                    "scope": "This validation or authenticated cache-read invocation",
                },
            )
            completed[candidate_id] = {
                "completion_sha256": sha(child / "complete.json"),
                "evaluation_sha256": sha(evaluation_path),
            }
        status("collection")
        collected = collect_validation(lock)
        selection = select_search_means(lock["plan"], collected["means"])
        validate_release(args.release, args.release_sha256)
        write_json(output / "collection.json", collected)
        write_json(output / "selection.json", selection)
        write_json(
            output / "result.sha256.json",
            {
                "collection": sha(output / "collection.json"),
                "selection": sha(output / "selection.json"),
            },
        )
        status("complete")
    except BaseException as error:
        status("failed", error=repr(error))
        raise
    finally:
        if data is not None:
            data.close()


if __name__ == "__main__":
    main()
