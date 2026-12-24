"""Development-only fixed-model sensor stress; confirmation requires its own locked runner."""

import json
import math
from itertools import product
from pathlib import Path

import h5py
import numpy as np
import torch
from canonical_benchmark import PROJECT, file_sha256, load_checkpoint, model_inputs, write_json
from physics import KolmogorovPhysics
from scale_evaluate import physical
from scale_metrics import periodic_resample, static_measures
from scale_model import PeriodicContextDiffusion
from stress_data import StressData, observation_discrepancies
from structure_controls import structure_measures


@torch.no_grad()
def evaluate_condition(
    run,
    checkpoints,
    dataset,
    output,
    *,
    sensors=None,
    layout="on_reference",
    noise_std=0.0,
    layout_seed=2027,
):
    """Evaluate validation only, with unchanged model inputs/steps and paired noise."""
    run, dataset, output = Path(run).resolve(), (PROJECT / dataset).resolve(), Path(output)
    resolved = json.loads((run / "resolved_config.json").read_text())
    cfg = resolved["config"]
    checkpoints = list(checkpoints)
    if not checkpoints or len(set(checkpoints)) != len(checkpoints):
        raise ValueError("distinct nonempty checkpoints are required")
    source_dataset = PROJECT / cfg["dataset"]
    with h5py.File(source_dataset, "r") as source, h5py.File(dataset, "r") as target:
        if json.loads(target["metadata/json"][()]).get("role") == "confirmation_only":
            raise ValueError(
                "fresh confirmation requires the separately frozen confirmation analysis"
            )
        if not len(target["splits/validation"]) or not target.attrs.get("complete", False):
            raise ValueError("completed data with a nonempty validation split are required")
        for key in ("statistics/train_mean", "statistics/train_std", "coordinates"):
            if not np.array_equal(source[key][:], target[key][:]):
                raise ValueError(
                    "source normalization and physical grid must remain exactly unchanged"
                )
        if source.attrs["grid_shape"] != target.attrs["grid_shape"]:
            raise ValueError("source model grid and evaluation grid must agree")
        grid_size = json.loads(target.attrs["grid_shape"])[0]
        cells = set(
            product(
                map(int, target["splits/validation"][:]),
                map(
                    int,
                    np.linspace(
                        1, target["fields"].shape[1] - 2, cfg["evaluation_snapshots"]
                    ).astype(int),
                ),
                range(cfg["evaluation_draws"]),
            )
        )
    if sensors is None:
        sensors = cfg["sensors"]
    if not isinstance(layout_seed, int) or isinstance(layout_seed, bool) or layout_seed < 0:
        raise ValueError("nonnegative integer observation-layout seed required")
    if not math.isfinite(noise_std) or noise_std < 0:
        raise ValueError("finite nonnegative noise standard deviation required")
    audit_path = source_dataset.parent / "dns_audit.json"
    audit = json.loads(audit_path.read_text())
    protocol = {
        "dataset": str(dataset),
        "dataset_sha256": file_sha256(dataset),
        "config_hash": resolved["config_hash"],
        "checkpoints": {name: file_sha256(run / name) for name in checkpoints},
        "split": "validation",
        "sensors": sensors,
        "layout": layout,
        "noise_std_training_units": noise_std,
        "layout_seed": layout_seed,
        "sampling_steps": cfg["sampling_steps"],
        "snapshots": cfg["evaluation_snapshots"],
        "draws": cfg["evaluation_draws"],
        "reference_lattice": cfg["sensor_lattice"],
        "audit_sha256": file_sha256(audit_path),
        "source_files": {
            name: file_sha256(Path(__file__).with_name(name))
            for name in (
                "stress_evaluate.py",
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
        },
        "interpretation": "fixed-model development stress; not noise-aware retraining or confirmation",
    }
    manifest = output / "protocol.json"
    if manifest.exists() and json.loads(manifest.read_text()) != protocol:
        raise ValueError("stress protocol changed; preserve the previous condition")
    for name in checkpoints:
        if not (run / Path(name).parent / "complete.json").exists():
            raise ValueError("stress evaluation requires completed frozen checkpoints")
    write_json(manifest, protocol)
    data = StressData(
        dataset,
        device=cfg["device"],
        sensors=sensors,
        reference_lattice=cfg["sensor_lattice"],
        layout=layout,
        noise_std=noise_std,
    )
    physics = KolmogorovPhysics(
        {"temporal_derivative_source": "DNS_instantaneous_vorticity_RHS"},
        data.spec,
        data.normalizer,
    )
    result = []
    for name in checkpoints:
        checkpoint = torch.load(run / name, map_location="cpu", weights_only=True)
        if checkpoint["config_hash"] != resolved["config_hash"]:
            raise ValueError("stress checkpoint configuration mismatch")
        step = checkpoint["step"]
        del checkpoint

        def validate_rows(block, *, name=name, step=step):
            observed = {(r["trajectory"], r["frame"], r["draw"]) for r in block}
            if observed != cells or len(block) != len(cells):
                raise ValueError("stress cache has incomplete or duplicated sampling cells")
            required = {
                "arm": name,
                "seed": cfg["seed"],
                "selected_step": step,
                "native_grid": grid_size,
                "sensor_layout": layout,
                "sensor_count": sensors,
                "noise_std_training_units": noise_std,
                "layout_seed": layout_seed,
            }
            metadata = set(required) | {"trajectory", "frame", "draw"}
            for row in block:
                if any(row[k] != value for k, value in required.items()):
                    raise ValueError("stress cache checkpoint or condition mismatch")
                metrics = {k: v for k, v in row.items() if k not in metadata}
                if not {
                    "normalized_mse",
                    "vorticity_relative_l2",
                    "sensor_clean_rms_model_units",
                    "sensor_noisy_rms_model_units",
                    "measurement_noise_rms_model_units",
                } <= metrics.keys() or any(
                    not isinstance(v, (float, int)) or isinstance(v, bool) or not math.isfinite(v)
                    for v in metrics.values()
                ):
                    raise ValueError("stress cache has missing or nonfinite metrics")

        cache = output / f"{name.replace('/', '_')}.json"
        identity = {"protocol_sha256": file_sha256(manifest), "checkpoint": name}
        if cache.exists():
            previous = json.loads(cache.read_text())
            if previous["identity"] != identity:
                raise ValueError("stress cache identity changed")
            validate_rows(previous["rows"])
            result.extend(previous["rows"])
            continue
        model = PeriodicContextDiffusion(3, (data.n, data.n), **cfg["model"]).to(data.device)
        state = load_checkpoint(run / name, model, resolved["config_hash"])
        model.eval()
        rows = []
        for draw in range(cfg["evaluation_draws"]):
            for index, batch in enumerate(
                data.evaluation_batches(
                    "validation",
                    seed=layout_seed,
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
                fields, target = physical(data, prediction), physical(data, batch.target_fields)
                metrics = static_measures(fields, target, data.normalizer)
                for key, value in physics.residuals(prediction, batch).items():
                    metrics[f"assisted_{key}_rms"] = (
                        value.flatten(1).square().mean(1).sqrt() if value.ndim > 1 else value.abs()
                    )
                common = min(64, data.n)
                metrics.update(
                    {
                        f"common{common}_{key}": value
                        for key, value in static_measures(
                            periodic_resample(fields, common),
                            periodic_resample(target, common),
                            data.normalizer,
                        ).items()
                    }
                )
                metrics.update(
                    structure_measures(
                        fields, target, train_vorticity_rms=audit["vorticity_train_rms"]
                    )
                )
                metrics.update(observation_discrepancies(prediction, batch))
                if any(not torch.isfinite(value).all() for value in metrics.values()):
                    raise ValueError("nonfinite stress metric")
                for j, trajectory in enumerate(batch.metadata["trajectory_ids"]):
                    rows.append(
                        {
                            "arm": name,
                            "seed": cfg["seed"],
                            "trajectory": trajectory,
                            "frame": batch.metadata["frames"][j],
                            "draw": draw,
                            "selected_step": state["step"],
                            "native_grid": data.n,
                            "sensor_layout": layout,
                            "sensor_count": sensors,
                            "noise_std_training_units": noise_std,
                            "layout_seed": layout_seed,
                            **{key: float(value[j]) for key, value in metrics.items()},
                        }
                    )
        validate_rows(rows)
        write_json(cache, {"identity": identity, "rows": rows})
        result.extend(rows)
        print(
            f"stress {name} {layout} sensors={sensors} noise={noise_std}: {len(rows)} validation rows",
            flush=True,
        )
        del model
    return result
