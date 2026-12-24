"""Separate, authenticated resolution/smoothing controls; primary results stay frozen."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from cases.canonical_extension.data import file_sha256
from cases.canonical_extension.metrics import batch_metrics
from cases.canonical_extension.supplement import (
    common_band_metrics,
    fourier_cubic_reconstruct,
    smooth_reconstruct,
)
from cases.canonical_extension.training import write_json


@torch.no_grad()
def evaluate_supplement(
    experiment,
    checkpoint,
    output,
    *,
    split,
    mode,
    common_grids,
    grid=None,
    draws=2,
    batch_size=4,
    data=None,
    frames=None,
):
    data = experiment.data if data is None else data
    if (
        split not in {"validation", "test"}
        or mode not in {"raw", "smooth", "fourier_cubic"}
        or draws < 1
        or batch_size < 1
    ):
        raise ValueError("explicit valid supplementary evaluation settings required")
    if (mode == "smooth") != (grid is not None) or (mode == "fourier_cubic" and data.case != "ks"):
        raise ValueError("smoothing alone requires a grid; Fourier-cubic is KS only")
    if (
        data.normalizer.digest() != experiment.data.normalizer.digest()
        or data.normalization_source_sha256 != experiment.data.normalization_source_sha256
        or data.logical_shape != experiment.data.logical_shape
    ):
        raise ValueError("supplement must preserve source normalization and shape")
    path = experiment.output / checkpoint
    complete = path.parent / "complete.json"
    if not complete.exists() or json.loads(complete.read_text())["best_sha256"] != file_sha256(
        path
    ):
        raise ValueError("authenticated complete source checkpoint required")
    selected_step = json.loads(complete.read_text())["selected_step"]
    ids = [data.readers[split].trajectory_ids[i] for i in data.splits[split]]
    frame_ids = (
        [None]
        if data.case == "ks"
        else list(dict.fromkeys(frames or [1, data.nt // 2, data.nt - 2]))
    )
    expected = {(identifier, f, d) for identifier in ids for f in frame_ids for d in range(draws)}
    paths = [
        Path(__file__).with_name(n)
        for n in ("supplement_evaluation.py", "supplement.py", "metrics.py", "auxiliary.py")
    ]
    code_hash = hashlib.sha256(
        json.dumps({str(p): p.read_text() for p in paths}, sort_keys=True).encode()
    ).hexdigest()
    identity = {
        "case": data.case,
        "source_seed": experiment.cfg["seed"],
        "config_hash": experiment.config_hash,
        "checkpoint": checkpoint,
        "checkpoint_sha256": file_sha256(path),
        "selected_step": selected_step,
        "dataset_sha256": data.dataset_sha256,
        "normalization_sha256": data.normalizer.digest(),
        "normalization_source_sha256": data.normalization_source_sha256,
        "split": split,
        "trajectory_ids": ids,
        "frames": frame_ids,
        "draws": draws,
        "batch_size": batch_size,
        "sensor_protocol": data.protocol.to_dict(),
        "source_code_hash": code_hash,
        "sampling_steps": experiment.cfg["sampling_steps"],
        "mode": mode,
        "smoothing_grid": grid,
        "common_spatial_grids": list(common_grids),
        "device": str(data.device),
        "confirmation_claim": False,
    }
    output = Path(output)
    checksum = output.with_suffix(".sha256.json")
    if output.exists():
        if not checksum.exists() or json.loads(checksum.read_text())["sha256"] != file_sha256(
            output
        ):
            raise ValueError("supplement cache checksum mismatch")
        record = json.loads(output.read_text())
        actual = {(r["trajectory_id"], r["frame"], r["draw"]) for r in record["rows"]}
        if (
            record["identity"] != identity
            or actual != expected
            or len(record["rows"]) != len(expected)
        ):
            raise ValueError("supplement cache identity or coverage changed")
        if file_sha256(output.with_suffix(".examples.npz")) != record["examples_sha256"]:
            raise ValueError("supplement example checksum changed")
        return record
    model = experiment.load_model(path).eval()
    rows, examples = [], {}
    for draw in range(draws):
        for i, batch in enumerate(
            data.evaluation_batches(split, batch_size=batch_size, seed=2027, frames=frames)
        ):
            if mode == "fourier_cubic":
                prediction = fourier_cubic_reconstruct(model, batch, times=data.times)
            else:
                prediction = experiment.reconstruct(model, batch, seed=2027 + 100000 * draw + i)
                if mode == "smooth":
                    prediction = smooth_reconstruct(model, batch, prediction, grid=grid)
            metrics = {
                **batch_metrics(data, prediction, batch),
                **common_band_metrics(data, prediction, batch, grids=common_grids),
            }
            for j, sample in enumerate(batch.sample_ids):
                identifier, f = sample.rsplit(":", 1)
                frame = None if f == "all" else int(f)
                rows.append(
                    {
                        "source_seed": experiment.cfg["seed"],
                        "trajectory_id": identifier,
                        "frame": frame,
                        "draw": draw,
                        "metrics": {key: float(value[j]) for key, value in metrics.items()},
                    }
                )
                if draw == 0 and identifier in ids[:2]:
                    tag = f"ic{identifier}_f{f}"
                    for name, values in (
                        ("prediction", prediction),
                        ("target", batch.target_fields),
                    ):
                        examples[f"{tag}_{name}"] = (
                            data.normalizer.decode(values[j])
                            .transpose(0, 1)
                            .reshape(len(data.spec.field_names), *data.logical_shape)
                            .cpu()
                            .numpy()
                        )
                    examples[f"{tag}_obs_indices"] = (
                        batch.obs_indices[j, batch.obs_valid_mask[j]].cpu().numpy()
                    )
                    examples[f"{tag}_obs_field_ids"] = (
                        batch.obs_field_ids[j, batch.obs_valid_mask[j]].cpu().numpy()
                    )
    actual = {(r["trajectory_id"], r["frame"], r["draw"]) for r in rows}
    if actual != expected or len(rows) != len(expected):
        raise ValueError("supplement did not cover every declared IC/frame/draw")
    output.parent.mkdir(parents=True, exist_ok=True)
    example_path = output.with_suffix(".examples.npz")
    np.savez_compressed(example_path, **examples)
    record = {
        "complete": True,
        "identity": identity,
        "rows": rows,
        "examples_sha256": file_sha256(example_path),
        "interpretation": "supplementary diagnostic only; common-band errors do not replace native primary endpoints; smoothing is a non-PDE control, not a coherence specialist",
    }
    write_json(output, record)
    write_json(checksum, {"sha256": file_sha256(output)})
    return record
