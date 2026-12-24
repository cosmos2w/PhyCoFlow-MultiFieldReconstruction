"""Execute a separately authorized bounded filtered Brusselator search; never submit or resubmit jobs."""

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
        "JobName": "phycoflow-br-post-v1",
        "Account": "cnteef",
        "JobState": "RUNNING",
        "Partition": "gpu-h100",
        "NumNodes": "1",
        "NumCPUs": "12",
        "Requeue": "0",
        "TimeLimit": "04:00:00",
    }
    if (
        not job.isdecimal()
        or job in EXCLUDED_JOBS
        or any(fields.get(k) != v for k, v in expected.items())
        or not fields.get("UserId", "").endswith(f"({uid})")
    ):
        raise ValueError("Require the owned, separately authorized bounded Brusselator allocation")
    tres = dict(
        item.split("=", 1) for item in fields.get("AllocTRES", "").split(",") if "=" in item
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
        raise ValueError("First update must preserve the expected optimizer and candidate identity")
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
    args = parser.parse_args()
    release = validate_release(args.release, args.release_sha256)
    if release["type"] != "brusselator_filtered_matched_v1":
        raise ValueError("Incorrect experiment release")
    from cases.filtered_matched.plan import build_search

    plan = build_search(inactive_families=[])
    cfg = release["source_config"]
    if (
        release["plan"] != plan
        or release["maximum_updates"] != 14700
        or cfg["training"]["seed"] != 142
        or cfg["training"]["sampling_steps"] != 8
        or cfg["training"]["batch_size"] != 4
        or cfg["training"]["filtered_source"]["endpoint"]["grid"] != 32
    ):
        raise ValueError("Fixed source or matched-search contract changed")
    if args.validate_only:
        print(
            json.dumps(
                {
                    "verified_inputs": len(release["files"]),
                    "candidates": 49,
                    "maximum_updates": 14700,
                    "workers_launched": 0,
                }
            )
        )
        return
    job = os.environ.get("SLURM_JOB_ID", "")
    if not job.isdecimal():
        raise ValueError("The bounded allocated GPU job is required")
    allocation = check_allocation(
        subprocess.check_output(["scontrol", "show", "job", job, "-o"], text=True),
        job=job,
        uid=os.getuid(),
    )
    import torch

    from cases.canonical_extension.evaluation import evaluate_checkpoint
    from cases.canonical_extension.training import write_json
    from cases.canonical_extension.training_data import CanonicalData
    from cases.canonical_filtered.experiment import FilteredExperiment
    from cases.filtered_matched.execution import MatchedSearch
    from cases.filtered_matched.report import finish_report

    if (
        not torch.cuda.is_available()
        or torch.cuda.device_count() != 1
        or "H100" not in torch.cuda.get_device_name(0)
    ):
        raise ValueError("Exactly one H100 required")
    free, total = torch.cuda.mem_get_info()
    if free < 14 * 1024**3:
        raise ValueError("Insufficient free memory before calibration")
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    source = Path(cfg["output"])
    owner = (source / ".filtered_matched_v1.lock").open("a")
    fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
    output = source / "filtered_matched_v1"
    if output.exists():
        raise FileExistsError("Preserve the existing study; no automatic restart")
    output.mkdir()
    write_json(output / "execution-release.json", release)
    write_json(output / "allocation.json", allocation)
    write_json(
        output / "runtime.json",
        {
            "job": job,
            "python": sys.version,
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "device": torch.cuda.get_device_name(0),
            "total_device_bytes": total,
            "threads": 2,
            "matmul_tf32": False,
            "cudnn_benchmark": False,
        },
    )
    completed, timings = {}, {}
    started = perf_counter()
    data = None

    def status(phase, **more):
        write_json(
            output / "status.json",
            {
                "phase": phase,
                "complete": phase == "complete",
                "job": job,
                "release_sha256": args.release_sha256,
                "completed_candidates": completed,
                "seconds": perf_counter() - started,
                "confirmation_claim": False,
                **more,
            },
        )

    try:
        status("calibration")
        data = CanonicalData(**{**cfg["data"], "device": "cuda"})
        experiment = FilteredExperiment(cfg["training"], data, source)
        search = MatchedSearch(experiment, release["post_settings"], plan)
        search.prepare()
        # Authenticate the exact training sampler schedule, not only split membership.
        for post in search.posts.values():
            for i, row in enumerate(post.calibration()["records"]):
                expected_ids = list(data.training_batch(4, seed=700000 + i).sample_ids)
                if row["sample_ids"] != expected_ids:
                    raise ValueError("Calibration training batch schedule changed")
        status("frozen_base_evaluation")
        base = evaluate_checkpoint(
            experiment,
            "Base/best.pt",
            output / "validation/Base.json",
            split="validation",
            draws=2,
            batch_size=4,
        )
        expected = {
            k: v
            for k, v in base["identity"].items()
            if k not in {"checkpoint", "checkpoint_sha256", "selected_step"}
        }
        if expected["trajectory_ids"] != [str(i) for i in range(70192, 70224)] or expected[
            "frames"
        ] != [1, 120, 239]:
            raise ValueError("Production validation cohort changed")
        lock = {
            "source_root": str(source),
            "profile": "filtered_matched_v1",
            "source_sha256": search.source_hash,
            "plan": plan,
            "expected_evaluation": expected,
            "post_source_code_hash": next(iter(search.posts.values())).source_code_hash,
            "post_settings": {str(lr): p.settings for lr, p in search.posts.items()},
        }
        write_json(output / "collection-lock.json", lock)
        for candidate in plan["candidates"]:
            name = candidate["id"]
            post = search.posts[candidate["lr"]]
            label = (
                "Data"
                if candidate["arm"] == "Data"
                else f"{candidate['arm']}_w{candidate['weight']:g}"
            )
            child = post.output / label
            status("first_update", candidate=name)
            torch.cuda.reset_peak_memory_stats()
            t = perf_counter()
            result = search.train_candidate(name, max_updates=1)
            if result != {"complete": False, "step": 1}:
                raise ValueError("First update was not preserved")
            resume = child / "resume.pt"
            state = torch.load(resume, map_location="cpu", weights_only=False)
            gate = check_first_update(
                state,
                post_hash=post.post_hash,
                arm=candidate["arm"],
                weight=candidate["weight"],
                peak=torch.cuda.max_memory_allocated(),
                total=total,
            )
            del state
            gate.update(
                candidate=name,
                source_sha256=search.source_hash,
                post_hash=post.post_hash,
                first_optimizer_checkpoint_sha256=sha(resume),
                job=job,
            )
            write_json(child / "memory_gate.json", gate)
            step = 1
            while not (child / "complete.json").exists():
                status("training", candidate=name, preserved_step=step)
                result = search.train_candidate(name, max_updates=next_chunk(step))
                step = result["steps"] if result["complete"] else result["step"]
            torch.cuda.synchronize()
            train_seconds = perf_counter() - t
            status("evaluation", candidate=name)
            t = perf_counter()
            search.evaluate_candidate(name)
            torch.cuda.synchronize()
            timings[name] = {
                "training_invocation_seconds": train_seconds,
                "evaluation_invocation_seconds": perf_counter() - t,
            }
            completed[name] = {
                "complete_sha256": sha(child / "complete.json"),
                "evaluation_sha256": sha(output / "validation" / f"{name}.json"),
                "memory_gate_sha256": sha(child / "memory_gate.json"),
            }
            write_json(output / "candidate_timings.json", timings)
        search.verify_ready()
        validate_release(args.release, args.release_sha256)
        status("all_candidates_complete")
        write_json(
            output / "execution-completion.json", json.loads((output / "status.json").read_text())
        )
        result = finish_report(output, lock)
        status(
            "complete",
            analysis_sha256=result["analysis_sha256"],
            verification_sha256=result["verification_sha256"],
        )
        print(json.dumps(result), flush=True)
    except BaseException as error:
        status("failed", error=repr(error))
        raise
    finally:
        if data is not None:
            data.close()


if __name__ == "__main__":
    main()
