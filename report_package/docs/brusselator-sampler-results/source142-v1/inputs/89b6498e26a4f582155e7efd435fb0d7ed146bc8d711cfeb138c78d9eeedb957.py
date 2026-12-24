"""Matched smoothing controls and spatial-feature diagnostics, without new training."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from canonical_benchmark import file_sha256, load_checkpoint, model_inputs, write_json
from scale_evaluate import physical
from scale_metrics import periodic_resample, static_measures
from scale_model import PeriodicContextDiffusion
from scale_streaming import data_from_config
from structure_controls import lowpass_control, structure_measures


@torch.no_grad()
def evaluate_controls(run, checkpoints, *, split="validation", smoothing=True, cpu_storage=True):
    if split not in {"validation", "test"}:
        raise ValueError("controls evaluate held-out data only")
    run = Path(run)
    resolved = json.loads((run / "resolved_config.json").read_text())
    cfg = resolved["config"]
    audit_path = Path(cfg["dataset"]).parent / "dns_audit.json"
    rms = json.loads(audit_path.read_text())["vorticity_train_rms"]
    data = data_from_config({**cfg, "cpu_storage": cpu_storage})
    controls = [("identity", None, False)]
    if smoothing:
        controls += [
            (f"lp{cutoff}_{'clamped' if clamp else 'free'}", cutoff, clamp)
            for cutoff in (8, 16, 32, 64)
            if cutoff <= data.n // 2
            for clamp in (False, True)
        ]
    result = []
    for name in checkpoints:
        path = run / name
        identity = {
            "checkpoint_hash": file_sha256(path),
            "config_hash": resolved["config_hash"],
            "audit_hash": file_sha256(audit_path),
            "split": split,
            "controls": [list(control) for control in controls],
            "source_files": {
                name: file_sha256(Path(__file__).with_name(name))
                for name in (
                    "scale_structure_evaluate.py",
                    "structure_controls.py",
                    "scale_metrics.py",
                    "physical_metrics.py",
                    "scale_model.py",
                )
            },
        }
        cache = (
            run
            / "structure_evaluation"
            / f"{name.replace('/', '_')}_{split}_smooth{int(smoothing)}.json"
        )
        if cache.exists():
            previous = json.loads(cache.read_text())
            if previous["identity"] != identity:
                raise ValueError("preserve existing structure evaluation: provenance differs")
            result.extend(previous["rows"])
            continue
        model = PeriodicContextDiffusion(3, (data.n, data.n), **cfg["model"]).to(data.device)
        checkpoint = load_checkpoint(path, model, resolved["config_hash"])
        model.eval()
        rows = []
        for draw in range(cfg["evaluation_draws"]):
            for i, batch in enumerate(
                data.evaluation_batches(
                    split, snapshots=cfg["evaluation_snapshots"], batch_size=cfg["batch_size"]
                )
            ):
                prediction = model.differentiable_reconstruct(
                    model_inputs(batch),
                    steps=cfg["sampling_steps"],
                    generator=torch.Generator(device=data.device).manual_seed(
                        2027 + i + 10000 * draw
                    ),
                )
                grid = prediction.transpose(1, 2).reshape(-1, 3, data.n, data.n).double()
                target = physical(data, batch.target_fields)
                for label, cutoff, clamp in controls:
                    observations = (
                        batch.obs_indices,
                        batch.obs_field_ids,
                        batch.obs_values[..., 0],
                    )
                    filtered = lowpass_control(
                        grid, cutoff=cutoff, observations=observations if clamp else None
                    )
                    normalized = filtered.flatten(2).transpose(1, 2)
                    fields = physical(data, normalized)
                    metrics = static_measures(fields, target, data.normalizer)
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
                    metrics.update(structure_measures(fields, target, train_vorticity_rms=rms))
                    observed = normalized[
                        torch.arange(normalized.shape[0], device=data.device)[:, None],
                        batch.obs_indices,
                        batch.obs_field_ids,
                    ]
                    metrics["observation_rms_model_units"] = (
                        (observed - batch.obs_values[..., 0]).square().mean(1).sqrt()
                    )
                    if any(not torch.isfinite(value).all() for value in metrics.values()):
                        raise FloatingPointError(f"nonfinite control metric in {name}/{label}")
                    for j, trajectory in enumerate(batch.metadata["trajectory_ids"]):
                        rows.append(
                            {
                                "arm": name,
                                "control": label,
                                "seed": cfg["seed"],
                                "trajectory": trajectory,
                                "frame": batch.metadata["frames"][j],
                                "draw": draw,
                                "selected_step": checkpoint["step"],
                                **{key: float(value[j]) for key, value in metrics.items()},
                            }
                        )
        write_json(cache, {"identity": identity, "rows": rows})
        result.extend(rows)
        print(f"structure evaluation {name}: {len(rows)} {split} predictions", flush=True)
        del model
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--checkpoints", nargs="+", required=True)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--no-smoothing", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    evaluate_controls(args.run, args.checkpoints, split=args.split, smoothing=not args.no_smoothing)
