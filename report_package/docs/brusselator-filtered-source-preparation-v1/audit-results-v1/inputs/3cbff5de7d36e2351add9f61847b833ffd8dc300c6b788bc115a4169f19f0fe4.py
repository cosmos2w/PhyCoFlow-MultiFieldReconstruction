"""Locked held-out reconstruction evaluation; never chooses methods or relaxes a DNS gate."""

import argparse
import json
import math
import platform
from importlib import import_module
from itertools import product
from pathlib import Path

import h5py
import numpy as np
import torch
from canonical_benchmark import PROJECT, file_sha256, load_checkpoint, model_inputs, write_json
from confirmation_reader import ConfirmationData
from physics import KolmogorovPhysics
from regime_data import RegimeData
from regime_metrics import regime_measures
from scale_evaluate import physical
from scale_metrics import periodic_resample
from scale_model import PeriodicContextDiffusion
from stress_data import observation_discrepancies
from structure_controls import structure_measures


def evaluation_sources():
    sources = {
        name: file_sha256(Path(__file__).with_name(name))
        for name in (
            "heldout_evaluate.py",
            "confirmation_reader.py",
            "regime_data.py",
            "regime_metrics.py",
            "stress_data.py",
            "scale_evaluate.py",
            "scale_metrics.py",
            "physical_metrics.py",
            "structure_controls.py",
            "physics.py",
            "canonical_benchmark.py",
            "scale_data.py",
            "scale_streaming.py",
            "scale_model.py",
        )
    }
    for name in (
        "contracts.py",
        "data/normalization.py",
        "data/observations.py",
        "models/generative/diffusion_pde.py",
        "physics/operators.py",
    ):
        module = import_module("phycoflow_reconstruction." + name[:-3].replace("/", "."))
        sources[f"package/{name}"] = file_sha256(module.__file__)
    return sources


def _verified_path(record):
    path = Path(record["path"]).resolve()
    if file_sha256(path) != record["sha256"]:
        raise ValueError(f"held-out artifact checksum mismatch: {path}")
    return path


def _verified_json(record):
    return json.loads(_verified_path(record).read_text())


def validate_lock(path, run, *, dataset_key, condition_key):
    """Read and verify the lock without loading a model or writing evaluation output."""
    path, run = Path(path).resolve(), Path(run).resolve()
    lock = json.loads(path.read_text())
    if lock.get("schema_version") != 1 or lock.get("status") != "frozen_before_confirmation":
        raise ValueError("held-out evaluation requires an explicitly frozen confirmation lock")
    analysis = _verified_json(lock["analysis"])
    required = (
        "primary_contrasts",
        "margins",
        "uncertainty",
        "secondary_policy",
        "no_op_policy",
        "scope",
    )
    if (
        analysis.get("status") != "frozen"
        or analysis.get("unresolved") != []
        or any(not analysis.get(key) for key in required)
    ):
        raise ValueError("confirmation analysis must be frozen with no unresolved decisions")
    selection = _verified_json(lock["selection"])
    if selection["selection"].get("status") != "selected_on_validation_only":
        raise ValueError("completed validation-only method selection required")
    if lock["source_files"] != evaluation_sources():
        raise ValueError("held-out evaluator source changed after the lock")
    runs = lock["runs"]
    seeds = [r["seed"] for r in runs]
    paths = [Path(r["path"]).resolve() for r in runs]
    if (
        not runs
        or len(set(seeds)) != len(seeds)
        or len(set(paths)) != len(paths)
        or sorted(seeds) != sorted(analysis["source_seeds"])
        or run not in paths
    ):
        raise ValueError("held-out source cohort differs from the analysis lock")
    configs, arm_sets, candidate_paths = [], [], []
    chosen = None
    for record, source_run in zip(runs, paths):
        if Path(record["resolved_config"]["path"]).resolve() != source_run / "resolved_config.json":
            raise ValueError("locked source configuration is not its run configuration")
        resolved = _verified_json(record["resolved_config"])
        cfg = resolved["config"]
        if cfg["seed"] != record["seed"]:
            raise ValueError("locked source seed/configuration mismatch")
        configs.append({k: v for k, v in cfg.items() if k not in ("seed", "cpu_storage")})
        arm_sets.append(set(record["checkpoints"]))
        if not record["checkpoints"]:
            raise ValueError("locked nonempty matched checkpoints required")
        audit = _verified_json(record["source_audit"])
        if not math.isfinite(audit["vorticity_train_rms"]) or audit["vorticity_train_rms"] <= 0:
            raise ValueError("positive finite source-training structure threshold required")
        relative_paths = {}
        for label, checkpoint in record["checkpoints"].items():
            checkpoint_path = _verified_path(checkpoint)
            complete = _verified_path(checkpoint["complete"])
            if not checkpoint_path.is_relative_to(
                source_run
            ) or complete != checkpoint_path.with_name("complete.json"):
                raise ValueError("checkpoint/completion must belong to its declared source run")
            relative_paths[label] = str(checkpoint_path.relative_to(source_run))
        candidate_paths.append(relative_paths)
        if source_run == run:
            chosen = {
                "resolved": resolved,
                "checkpoints": record["checkpoints"],
                "source_audit": audit,
            }
    if any(c != configs[0] for c in configs) or any(a != arm_sets[0] for a in arm_sets):
        raise ValueError("held-out evaluation requires matched scientific configurations and arms")
    if any(p != candidate_paths[0] for p in candidate_paths):
        raise ValueError("held-out source arms must use the same relative candidate paths")
    if dataset_key not in lock["datasets"] or condition_key not in lock["conditions"]:
        raise ValueError("only declared held-out datasets and observation conditions are allowed")
    dataset, condition = lock["datasets"][dataset_key], lock["conditions"][condition_key]
    dataset_path = _verified_path(dataset)
    manifest = _verified_json(dataset["manifest"])
    if manifest["sha256"] != dataset["sha256"]:
        raise ValueError("locked DNS manifest and dataset checksum differ")
    reynolds = dataset["reynolds"]
    if not math.isfinite(reynolds) or reynolds <= 0:
        raise ValueError("positive finite held-out Reynolds number required")
    if reynolds == 40:
        checks = (
            "all_stored_arrays_finite",
            "seeds_disjoint",
            "normalization_exactly_copied",
            "coordinates_exactly_copied",
            "confirmation_only_splits",
            "source_snapshot_verified",
        )
        if dataset["role"] != "confirmation_only" or any(
            manifest.get("checks", {}).get(key) is not True for key in checks
        ):
            raise ValueError("fresh Re=40 data require completed confirmation audit checks")
    else:
        numerical = _verified_json(dataset["numerical_audit"])
        if (
            dataset["role"] != "regime_confirmation_only"
            or not manifest.get("generation_complete")
            or numerical.get("passed_numerical_screen") is not True
            or numerical.get("stored_arrays_finite") is not True
            or numerical["files"][0]["sha256"] != dataset["sha256"]
        ):
            raise ValueError("shifted reconstruction requires a passed, matching numerical screen")
    cfg = chosen["resolved"]["config"]
    source = PROJECT / cfg["dataset"]
    with h5py.File(dataset_path, "r") as h, h5py.File(source, "r") as donor:
        metadata = json.loads(h["metadata/json"][()])
        if (
            manifest["metadata"] != metadata
            or metadata.get("role") != dataset["role"]
            or metadata.get("Re") != reynolds
        ):
            raise ValueError("held-out DNS metadata do not match the locked regime/role")
        if not h.attrs.get("complete", False) or h.attrs["grid_shape"] != donor.attrs["grid_shape"]:
            raise ValueError("completed held-out DNS at the source model grid required")
        ids = list(map(int, h["splits/test"][:]))
        if (
            h["splits/train"].size
            or h["splits/validation"].size
            or ids != list(range(dataset["expected_trajectories"]))
        ):
            raise ValueError("held-out split must match the exhaustive locked trajectory cohort")
        frames = list(
            map(
                int,
                np.linspace(1, h["fields"].shape[1] - 2, cfg["evaluation_snapshots"]).astype(int),
            )
        )
        if len(set(frames)) != len(frames):
            raise ValueError("distinct declared interior evaluation frames required")
        cells = set(product(ids, frames, range(cfg["evaluation_draws"])))
        initial_seeds = list(map(int, h["seed"][:]))
    if (
        set(condition) != {"sensors", "layout", "noise_std", "layout_seed"}
        or not isinstance(condition["sensors"], int)
        or isinstance(condition["sensors"], bool)
        or not 0 < condition["sensors"] <= cfg["sensor_lattice"] ** 2
        or condition["layout"] not in {"on_reference", "off_reference"}
        or not math.isfinite(condition["noise_std"])
        or condition["noise_std"] < 0
        or not isinstance(condition["layout_seed"], int)
        or isinstance(condition["layout_seed"], bool)
        or condition["layout_seed"] < 0
    ):
        raise ValueError("valid frozen observation condition required")
    return {
        **chosen,
        "lock_sha256": file_sha256(path),
        "analysis": analysis,
        "dataset": dataset,
        "condition": condition,
        "cells": cells,
        "initial_seeds": initial_seeds,
    }


def _measures(data, physics, prediction, batch, *, reynolds, vorticity_scale):
    fields, target = physical(data, prediction), physical(data, batch.target_fields)
    metrics = regime_measures(fields, target, data.normalizer, reynolds=reynolds)
    for key, value in physics.residuals(prediction, batch).items():
        metrics[f"assisted_{key}_rms"] = (
            value.flatten(1).square().mean(1).sqrt() if value.ndim > 1 else value.abs()
        )
    common = min(64, data.n)
    metrics.update(
        {
            f"common{common}_{key}": value
            for key, value in regime_measures(
                periodic_resample(fields, common),
                periodic_resample(target, common),
                data.normalizer,
                reynolds=reynolds,
            ).items()
        }
    )
    metrics.update(structure_measures(fields, target, train_vorticity_rms=vorticity_scale))
    metrics.update(observation_discrepancies(prediction, batch))
    if any(not torch.isfinite(value).all() for value in metrics.values()):
        raise ValueError("nonfinite held-out reconstruction metric")
    return metrics


@torch.no_grad()
def evaluate_locked(
    run, lock_path, output, *, dataset_key="confirmation", condition_key="canonical"
):
    """Evaluate only named locked checkpoints, using the existing paired DDIM sampling."""
    run, output = Path(run).resolve(), Path(output).resolve()
    inputs = validate_lock(lock_path, run, dataset_key=dataset_key, condition_key=condition_key)
    cfg = inputs["resolved"]["config"]
    dataset, condition = inputs["dataset"], inputs["condition"]
    options = {
        "device": cfg["device"],
        "sensors": condition["sensors"],
        "reference_lattice": cfg["sensor_lattice"],
        "layout": condition["layout"],
        "noise_std": condition["noise_std"],
    }
    reader = ConfirmationData if dataset["reynolds"] == 40 else RegimeData
    if dataset["reynolds"] != 40:
        options["reynolds"] = dataset["reynolds"]
    data = reader(dataset["path"], PROJECT / cfg["dataset"], **options)
    steps = {}
    for label, record in inputs["checkpoints"].items():
        if not label or not label.replace("_", "").isalnum():
            raise ValueError("held-out arm labels must be nonempty alphanumeric/underscore names")
        checkpoint = torch.load(record["path"], map_location="cpu", weights_only=True)
        if checkpoint["config_hash"] != inputs["resolved"]["config_hash"]:
            raise ValueError("held-out checkpoint configuration mismatch")
        steps[label] = checkpoint["step"]
        if not isinstance(steps[label], int) or isinstance(steps[label], bool) or steps[label] < 0:
            raise ValueError("held-out checkpoint step must be a nonnegative integer")
        del checkpoint
    physics = KolmogorovPhysics(
        {"temporal_derivative_source": "DNS_instantaneous_vorticity_RHS"},
        data.spec,
        data.normalizer,
    )
    reference_batch = next(
        data.evaluation_batches(
            "test",
            seed=condition["layout_seed"],
            snapshots=cfg["evaluation_snapshots"],
            batch_size=cfg["batch_size"],
        )
    )
    # Infer the full schema from reference-vs-reference diagnostics, not model outcomes.
    metric_names = set(
        _measures(
            data,
            physics,
            reference_batch.target_fields,
            reference_batch,
            reynolds=dataset["reynolds"],
            vorticity_scale=inputs["source_audit"]["vorticity_train_rms"],
        )
    )
    del reference_batch
    protocol = {
        "lock_sha256": inputs["lock_sha256"],
        "source_run": str(run),
        "dataset_key": dataset_key,
        "condition_key": condition_key,
        "config_hash": inputs["resolved"]["config_hash"],
        "selected_steps": steps,
        "expected_cells": sorted(inputs["cells"]),
        "metric_names": sorted(metric_names),
        "runtime": {
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "numpy": np.__version__,
            "h5py": h5py.__version__,
            "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
            "device": torch.cuda.get_device_name(data.device)
            if data.device.type == "cuda"
            else "cpu",
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        },
        "interpretation": "locked held-out reconstruction; no method selection or adaptation",
    }
    # JSON normalizes tuple cells to lists before comparisons with an existing manifest.
    protocol = json.loads(json.dumps(protocol))
    manifest = output / "protocol.json"
    if manifest.exists() and json.loads(manifest.read_text()) != protocol:
        raise ValueError("held-out protocol changed; preserve the previous evaluation")
    write_json(manifest, protocol)
    result = []
    for label, record in inputs["checkpoints"].items():
        fixed = {
            "arm": label,
            "seed": cfg["seed"],
            "selected_step": steps[label],
            "checkpoint": str(Path(record["path"]).resolve()),
            "native_grid": data.n,
            "reynolds": dataset["reynolds"],
            "sensor_count": condition["sensors"],
            "sensor_layout": condition["layout"],
            "noise_std_training_units": condition["noise_std"],
            "layout_seed": condition["layout_seed"],
        }

        def validate_rows(rows, *, fixed=fixed):
            observed = {(r["trajectory"], r["frame"], r["draw"]) for r in rows}
            if observed != inputs["cells"] or len(rows) != len(observed):
                raise ValueError("held-out cache contains incomplete or duplicate sampling cells")
            metadata = set(fixed) | {"trajectory", "frame", "draw", "initial_seed"}
            for row in rows:
                if (
                    any(row.get(k) != value for k, value in fixed.items())
                    or row.get("initial_seed") != inputs["initial_seeds"][row["trajectory"]]
                ):
                    raise ValueError("held-out cache checkpoint/condition/seed mismatch")
                metrics = {k: v for k, v in row.items() if k not in metadata}
                if metrics.keys() != metric_names or any(
                    not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v)
                    for v in metrics.values()
                ):
                    raise ValueError("held-out cache has missing or nonfinite metrics")

        cache = output / f"{label}.json"
        identity = {"protocol_sha256": file_sha256(manifest), "checkpoint_sha256": record["sha256"]}
        if cache.exists():
            previous = json.loads(cache.read_text())
            if previous["identity"] != identity:
                raise ValueError("held-out cache identity differs from its locked protocol")
            validate_rows(previous["rows"])
            result.extend(previous["rows"])
            continue
        model = PeriodicContextDiffusion(3, (data.n, data.n), **cfg["model"]).to(data.device)
        load_checkpoint(record["path"], model, inputs["resolved"]["config_hash"])
        model.eval()
        rows = []
        for draw in range(cfg["evaluation_draws"]):
            for index, batch in enumerate(
                data.evaluation_batches(
                    "test",
                    seed=condition["layout_seed"],
                    snapshots=cfg["evaluation_snapshots"],
                    batch_size=cfg["batch_size"],
                )
            ):
                prediction = model.differentiable_reconstruct(
                    model_inputs(batch),
                    steps=cfg["sampling_steps"],
                    generator=torch.Generator(device=data.device).manual_seed(
                        2027 + index + 10000 * draw
                    ),
                )
                metrics = _measures(
                    data,
                    physics,
                    prediction,
                    batch,
                    reynolds=dataset["reynolds"],
                    vorticity_scale=inputs["source_audit"]["vorticity_train_rms"],
                )
                for j, trajectory in enumerate(batch.metadata["trajectory_ids"]):
                    rows.append(
                        {
                            **fixed,
                            "trajectory": trajectory,
                            "initial_seed": inputs["initial_seeds"][trajectory],
                            "frame": batch.metadata["frames"][j],
                            "draw": draw,
                            **{key: float(value[j]) for key, value in metrics.items()},
                        }
                    )
        validate_rows(rows)
        write_json(cache, {"identity": identity, "rows": rows})
        result.extend(rows)
        print(
            f"held-out {dataset_key}/{condition_key} source={cfg['seed']} {label}: {len(rows)} test rows",
            flush=True,
        )
        del model
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--lock", dest="lock_path", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset-key", default="confirmation")
    parser.add_argument("--condition-key", default="canonical")
    torch.set_num_threads(4)
    evaluate_locked(**vars(parser.parse_args()))
