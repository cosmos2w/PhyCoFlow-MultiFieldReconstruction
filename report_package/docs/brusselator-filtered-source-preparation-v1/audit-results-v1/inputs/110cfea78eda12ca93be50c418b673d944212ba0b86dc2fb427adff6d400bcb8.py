"""Static high-resolution evaluation and matched legacy-grid comparisons."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import h5py
import torch
from canonical_benchmark import PROJECT, file_sha256, load_checkpoint, model_inputs, write_json
from physics import KolmogorovPhysics
from scale_metrics import periodic_resample, static_measures
from scale_model import PeriodicContextDiffusion
from scale_streaming import data_from_config

from phycoflow_reconstruction.data.normalization import FieldNormalizer
from phycoflow_reconstruction.models.generative.diffusion_pde import DiffusionPDEModel


def physical(data, values):
    return data.normalizer.decode(values).transpose(1, 2).reshape(-1, 3, data.n, data.n).double()


def legacy_batch(batch, data, normalizer):
    if data.sensor_lattice != 64 or data.n % 64:
        raise ValueError("legacy comparison requires the identical 64-grid sensor lattice")
    factor = data.n // 64
    if bool((batch.obs_indices % factor != 0).any()) or bool(
        ((batch.obs_indices // data.n) % factor != 0).any()
    ):
        raise ValueError("legacy observations are off the common physical sensor lattice")
    ids = (batch.obs_indices // data.n // factor) * 64 + (batch.obs_indices % data.n // factor)
    fields = batch.obs_field_ids
    observed = (
        batch.obs_values[..., 0] * data.normalizer.scale.to(data.device)[fields]
        + data.normalizer.offset.to(data.device)[fields]
    )
    values = (observed - normalizer.offset.to(data.device)[fields]) / normalizer.scale.to(
        data.device
    )[fields]
    query = data.coords.reshape(data.n, data.n, 2)[::factor, ::factor].reshape(1, 4096, 2) / (
        2 * torch.pi
    )
    b = values.shape[0]
    return replace(
        batch,
        obs_values=values[..., None],
        obs_indices=ids,
        query_coords=query.expand(b, -1, -1),
        query_valid_mask=torch.ones(b, 4096, dtype=torch.bool, device=data.device),
        target_fields=None,
        logical_shapes=((64, 64),) * b,
        metadata={"query_indices": torch.arange(4096, device=data.device)[None].expand(b, -1)},
    )


@torch.no_grad()
def evaluate(
    run,
    checkpoints,
    *,
    split="validation",
    steps=None,
    legacy=False,
    snapshots=None,
    draws=None,
    cpu_storage=False,
):
    run = Path(run)
    resolved = json.loads((run / "resolved_config.json").read_text())
    cfg = resolved["config"]
    data = data_from_config({**cfg, "cpu_storage": True} if cpu_storage else cfg)
    steps = cfg["sampling_steps"] if steps is None else steps
    snapshots = cfg["evaluation_snapshots"] if snapshots is None else snapshots
    draws = cfg["evaluation_draws"] if draws is None else draws
    source_hash = hashlib.sha256(
        b"".join(
            (Path(__file__).parent / name).read_bytes()
            for name in (
                "scale_evaluate.py",
                "scale_metrics.py",
                "physical_metrics.py",
                "physics.py",
                "scale_data.py",
                "scale_streaming.py",
                "scale_model.py",
            )
        )
    ).hexdigest()
    physics = KolmogorovPhysics(
        {"temporal_derivative_source": "DNS_instantaneous_vorticity_RHS"},
        data.spec,
        data.normalizer,
    )
    entries = [(name, run / name, False) for name in checkpoints]
    if legacy:
        entries.append(
            (
                "Legacy64",
                PROJECT / "cases/kolmogorov/runs/canonical_pilot64_v_seed42/Base/best.pt",
                True,
            )
        )
    result = []
    for name, path, is_legacy in entries:
        identifier = {
            "checkpoint_sha256": file_sha256(path),
            "config_hash": resolved["config_hash"],
            "source_hash": source_hash,
            "split": split,
            "steps": steps,
            "snapshots": snapshots,
            "draws": draws,
            "legacy": is_legacy,
        }
        cache = (
            run
            / "static_evaluation"
            / f"{name.replace('/', '_')}_{split}_s{steps}_f{snapshots}_d{draws}.json"
        )
        if cache.exists():
            previous = json.loads(cache.read_text())
            if previous["identity"] == identifier:
                result.extend(previous["rows"])
                continue
        if is_legacy:
            original = json.loads((path.parents[1] / "resolved_config.json").read_text())
            with h5py.File(PROJECT / original["config"]["dataset"], "r") as h:
                oldnorm = FieldNormalizer(
                    h["statistics/train_mean"][:], h["statistics/train_std"][:]
                )
            model = DiffusionPDEModel(3, (64, 64), **original["config"]["model"]).to(data.device)
            checkpoint = load_checkpoint(path, model, original["config_hash"])
        else:
            model = PeriodicContextDiffusion(3, (data.n, data.n), **cfg["model"]).to(data.device)
            checkpoint = load_checkpoint(path, model, resolved["config_hash"])
        model.eval()
        rows = []
        for draw in range(draws):
            for i, batch in enumerate(
                data.evaluation_batches(split, snapshots=snapshots, batch_size=cfg["batch_size"])
            ):
                target = physical(data, batch.target_fields)
                generator = torch.Generator(device=data.device).manual_seed(2027 + i + 10000 * draw)
                if is_legacy:
                    prediction = model.differentiable_reconstruct(
                        legacy_batch(batch, data, oldnorm), steps=steps, generator=generator
                    )
                    fields = (
                        oldnorm.decode(prediction).transpose(1, 2).reshape(-1, 3, 64, 64).double()
                    )
                    measures = {}
                else:
                    prediction = model.differentiable_reconstruct(
                        model_inputs(batch), steps=steps, generator=generator
                    )
                    fields = physical(data, prediction)
                    measures = static_measures(fields, target, data.normalizer)
                    for key, value in physics.residuals(prediction, batch).items():
                        measures[f"assisted_{key}_rms"] = (
                            value.flatten(1).square().mean(1).sqrt()
                            if value.ndim > 1
                            else value.abs()
                        )
                common = min(64, data.n)
                measures.update(
                    {
                        f"common{common}_{k}": v
                        for k, v in static_measures(
                            periodic_resample(fields, common),
                            periodic_resample(target, common),
                            data.normalizer,
                        ).items()
                    }
                )
                if any(not torch.isfinite(value).all() for value in measures.values()):
                    raise FloatingPointError(f"nonfinite static metrics in {name}")
                for j, trajectory in enumerate(batch.metadata["trajectory_ids"]):
                    rows.append(
                        {
                            "arm": name,
                            "seed": cfg["seed"],
                            "trajectory": trajectory,
                            "frame": batch.metadata["frames"][j],
                            "draw": draw,
                            "selected_step": checkpoint["step"],
                            "native_grid": 64 if is_legacy else data.n,
                            **{k: float(v[j]) for k, v in measures.items()},
                        }
                    )
        write_json(
            cache,
            {
                "identity": identifier,
                "rows": rows,
                "storage": "cpu_staged" if data.fields.device.type == "cpu" else "device_resident",
            },
        )
        result.extend(rows)
        print(f"static evaluation {name}: {len(rows)} {split} predictions", flush=True)
        del model
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--checkpoints", nargs="+", required=True)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--snapshots", type=int)
    parser.add_argument("--draws", type=int)
    parser.add_argument("--legacy", action="store_true")
    parser.add_argument("--cpu-storage", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    rows = evaluate(**vars(args))
    print(
        json.dumps(
            {
                arm: {
                    metric: sum(r[metric] for r in rows if r["arm"] == arm)
                    / sum(r["arm"] == arm for r in rows)
                    for metric in ("common64_normalized_mse", "common64_vorticity_relative_l2")
                }
                for arm in sorted({r["arm"] for r in rows})
            },
            indent=2,
        )
    )
