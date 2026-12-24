"""Synthetic artifact tree for collector checks; never production model evidence."""

import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import torch
from frozen_analysis import ARMS, METRICS


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")
    return sha(path)


def fixture(root, trajectories=2):
    root = Path(root)
    dataset = root / "data.h5"
    with h5py.File(dataset, "w") as stream:
        stream["trajectory_id"] = list(range(70192, 70192 + trajectories))
        stream["splits/validation"] = list(range(trajectories))
    files = {}
    for relative in (
        "cases/canonical_filtered/experiment.py",
        "cases/canonical_filtered/endpoint.py",
        "cases/kolmogorov/scale_metrics.py",
    ):
        path = root / "code" / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# engineering-only implementation placeholder\n")
        files[str(path)] = sha(path)
    endpoint = {
        "name": "periodic_grid_filter_then_exact_sensors",
        "grid": 32,
        "files": files.copy(),
    }
    plan = {
        "output": str(root / "outputs"),
        "sources": [],
        "files": files,
        "post": {
            "steps": 5500,
            "lr": 2e-5,
            "validate_every": 250,
            "checkpoint_every": 250,
        },
        "grid": 32,
        "sampling_steps": 8,
        "frames": [1, 120, 239],
        "draws": 2,
        "split": "validation",
        "common_grids": [64, 128],
        "validation_trajectory_ids": [
            str(i) for i in range(70192, 70192 + trajectories)
        ],
    }
    imports = []
    for seed in (143, 144, 145, 146):
        original = root / f"sources/seed{seed}"
        folder = Path(plan["output"]) / f"seed{seed}"
        raw, filtered = folder / "raw", folder / "filtered"
        model = {"weight": torch.tensor([float(seed)])}
        identity = {
            "config": {"seed": seed, "sampling_steps": 8},
            "case": "brusselator",
            "dataset_sha256": sha(dataset),
            "normalizer": "fixed-normalizer",
            "normalization_source_sha256": sha(dataset),
            "splits": {"validation": list(range(trajectories))},
            "sensor_protocol": {"sensors": 128},
            "source_code_hash": "engineering-source",
        }
        cfgpath = root / f"seed{seed}.json"
        write(cfgpath, {"data": {"path": str(dataset)}, "training": identity["config"]})
        write(original / "resolved_config.json", identity)
        for target, cfg in (
            (original, identity),
            (
                raw,
                {**identity, "config": {**identity["config"], "sampler_import": True}},
            ),
        ):
            write(target / "resolved_config.json", cfg)
            checkpoint = target / "Base/best.pt"
            checkpoint.parent.mkdir(exist_ok=True)
            torch.save(
                {"model_state": model, "config_hash": digest(cfg), "step": 0},
                checkpoint,
            )
            write(
                checkpoint.with_name("complete.json"),
                {
                    "complete": True,
                    "config_hash": digest(cfg),
                    "steps": 0,
                    "selected_step": 0,
                    "best_sha256": sha(checkpoint),
                    "origin_kind": "authenticated_weight_import",
                },
            )
        raw_id = json.loads((raw / "resolved_config.json").read_text())
        raw_hash = digest(raw_id)
        imports.append(
            {
                "seed": seed,
                "config_hash": raw_hash,
                "source_checkpoint_sha256": sha(original / "Base/best.pt"),
                "imported_checkpoint_sha256": sha(raw / "Base/best.pt"),
                "imported_completion_sha256": sha(raw / "Base/complete.json"),
                "dataset_sha256": sha(dataset),
                "normalizer_sha256": "fixed-normalizer",
                "validation_trajectory_ids": plan["validation_trajectory_ids"],
            }
        )
        for target, cfg, profile, steps, interval in (
            (original, identity, "post_v1", 300, 50),
            (raw, raw_id, "alignment_v1", 5500, 250),
        ):
            protocol = {
                "config_hash": digest(cfg),
                "source_sha256": sha(target / "Base/best.pt"),
                "settings": plan["post"]
                if steps == 5500
                else {"steps": 300, "validate_every": 50},
                "source_code_hash": "engineering-post",
            }
            write(target / profile / "protocol.json", protocol)
            best_step = 3250 if steps == 5500 else 150
            checkpoint = target / profile / "Data/best.pt"
            checkpoint.parent.mkdir(exist_ok=True)
            torch.save(
                {
                    "model_state": model,
                    "config_hash": digest(cfg),
                    "post_hash": digest(protocol),
                    "source_sha256": protocol["source_sha256"],
                    "step": best_step,
                },
                checkpoint,
            )
            completion = {
                "complete": True,
                "post_hash": digest(protocol),
                "source_sha256": protocol["source_sha256"],
                "arm": "Data",
                "terms": [],
                "weight": 0,
                "steps": steps,
                "selected_step": best_step,
                "noop": False,
                "best_validation_mse": 1.0,
                "best_sha256": sha(checkpoint),
                "seconds": 100.0,
            }
            write(checkpoint.with_name("complete.json"), completion)
            write(
                checkpoint.with_name("history.json"),
                [
                    {"step": s, "validation_mse": 1.0 if s == best_step else 2.0}
                    for s in range(0, steps + 1, interval)
                ],
            )
        aligned = raw / "alignment_v1/Data/best.pt"
        origin = {
            "source_checkpoint": str(aligned.resolve()),
            "source_sha256": sha(aligned),
            "source_config_hash": raw_hash,
            "completion_sha256": sha(aligned.with_name("complete.json")),
            "protocol_sha256": sha(raw / "alignment_v1/protocol.json"),
            "spent_alignment_updates": 5500,
            "selected_alignment_step": 3250,
            "sampling_steps": 8,
            "endpoint": endpoint,
        }
        filter_id = {
            **raw_id,
            "config": {**raw_id["config"], "filtered_source": origin},
        }
        write(filtered / "resolved_config.json", filter_id)
        checkpoint = filtered / "Base/best.pt"
        checkpoint.parent.mkdir(exist_ok=True)
        torch.save(
            {
                "model_state": model,
                "config_hash": digest(filter_id),
                "step": 0,
                "parent_sha256": sha(aligned),
                "origin": origin,
            },
            checkpoint,
        )
        write(
            checkpoint.with_name("complete.json"),
            {
                "complete": True,
                "origin_kind": "authenticated_filtered_alignment_import",
                "config_hash": digest(filter_id),
                "origin": origin,
                "steps": 0,
                "selected_step": 0,
                "noop": True,
                "seconds": 0.0,
                "best_sha256": sha(checkpoint),
            },
        )
        status = {
            "complete": True,
            "source_seed": seed,
            "confirmation_claim": False,
            "training": json.loads(aligned.with_name("complete.json").read_text()),
            "evaluations": {},
            "filtered_config_hash": digest(filter_id),
            "filtered_import_sha256": sha(checkpoint.with_name("complete.json")),
            "peak_allocated_bytes": 1000,
            "total_invocation_seconds": 200.0,
            "training_invocation_seconds_after_pilot": 100.0,
        }
        for arm in ARMS:
            parent = (
                filtered
                if arm == "Filtered8"
                else original
                if arm.startswith("Archived")
                else raw
            )
            relative = (
                "post_v1/Data/best.pt"
                if arm.startswith("Archived")
                else "alignment_v1/Data/best.pt"
                if arm == "Aligned8"
                else "Base/best.pt"
            )
            checkpoint = parent / relative
            complete = json.loads(checkpoint.with_name("complete.json").read_text())
            config = json.loads((parent / "resolved_config.json").read_text())
            ident = {
                "case": "brusselator",
                "source_seed": seed,
                "config_hash": digest(config),
                "checkpoint": relative,
                "checkpoint_sha256": sha(checkpoint),
                "selected_step": complete["selected_step"],
                "dataset_sha256": sha(dataset),
                "normalization_sha256": "fixed-normalizer",
                "normalization_source_sha256": sha(dataset),
                "split": "validation",
                "trajectory_ids": plan["validation_trajectory_ids"],
                "frames": plan["frames"],
                "draws": 2,
                "batch_size": 4,
                "sensor_protocol": identity["sensor_protocol"],
                "sampling_steps": 8,
                "mode": "smooth" if arm.endswith("+Filter") else "raw",
                "smoothing_grid": 32 if arm.endswith("+Filter") else None,
                "common_spatial_grids": [64, 128],
                "device": "cuda",
                "confirmation_claim": False,
            }
            path = folder / f"validation/{arm}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            example = path.with_suffix(".examples.npz")
            np.savez(example, engineering=np.array([seed]))
            factor = 0.5 if arm == "Filtered8" else 1.0
            evaluation = {
                "complete": True,
                "identity": ident,
                "examples_sha256": sha(example),
                "rows": [
                    {
                        "source_seed": seed,
                        "trajectory_id": ic,
                        "frame": f,
                        "draw": d,
                        "metrics": {m: factor * (seed - 142) for m in METRICS},
                    }
                    for ic in plan["validation_trajectory_ids"]
                    for f in plan["frames"]
                    for d in range(2)
                ],
            }
            value = write(path, evaluation)
            write(path.with_suffix(".sha256.json"), {"sha256": value})
            status["evaluations"][arm] = {
                "path": str(path),
                "sha256": value,
                "evaluation_invocation_seconds": 1.0,
            }
        write(folder / "source_status.json", status)
        plan["sources"].append(
            {"seed": seed, "source": str(original), "config": str(cfgpath)}
        )
    release_sha = write(
        Path(plan["output"]) / "execution-release.json",
        {
            "plan_digest": digest(plan),
            "imports_digest": digest(imports),
            "files": plan["files"],
        },
    )
    for seed in (143, 144, 145, 146):
        folder = Path(plan["output"]) / f"seed{seed}"
        write(
            folder / "execution.json",
            {
                "source_seed": seed,
                "release_sha256": release_sha,
                "source_status_sha256": sha(folder / "source_status.json"),
                "job": "123",
            },
        )
    return plan, imports
