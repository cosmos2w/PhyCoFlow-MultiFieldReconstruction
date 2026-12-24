"""Read-only complete-cohort evaluation; frames and draws are not independent ICs."""

import hashlib
import json
from pathlib import Path

import torch

from cases.canonical_extension.data import file_sha256
from cases.canonical_extension.metrics import batch_metrics
from cases.canonical_extension.model import model_inputs
from cases.canonical_extension.training import write_json


@torch.no_grad()
def evaluate_checkpoint(
    experiment, checkpoint, output, *, split, draws=2, batch_size=4, data=None, frames=None
):
    data = experiment.data if data is None else data
    if split not in {"validation", "test"} or draws < 1 or batch_size < 1:
        raise ValueError("evaluation requires validation/test and positive draws/batch size")
    if (
        data.normalizer.digest() != experiment.data.normalizer.digest()
        or data.normalization_source_sha256 != experiment.data.normalization_source_sha256
        or data.logical_shape != experiment.data.logical_shape
    ):
        raise ValueError("evaluation must preserve source normalization and logical shape")
    interpolation = checkpoint == "Interpolation"
    path = None if interpolation else experiment.output / checkpoint
    if path is not None:
        complete = path.parent / "complete.json"
        if not complete.exists() or json.loads(complete.read_text())["best_sha256"] != file_sha256(
            path
        ):
            raise ValueError("evaluation requires a completed authenticated selected checkpoint")
    selected_step = 0 if interpolation else json.loads(complete.read_text())["selected_step"]
    frame_ids = (
        [None]
        if data.case == "ks"
        else list(dict.fromkeys(frames or [1, data.nt // 2, data.nt - 2]))
    )
    if data.case == "ks" and frames is not None:
        raise ValueError("KS evaluation uses complete trajectories")
    identifiers = [data.readers[split].trajectory_ids[i] for i in data.splits[split]]
    expected = {
        (identifier, frame, draw)
        for identifier in identifiers
        for frame in frame_ids
        for draw in range(draws)
    }
    sources = [
        Path(__file__),
        Path(__file__).with_name("metrics.py"),
        Path(__file__).parents[1] / "ks/physics.py",
    ]
    source_hash = hashlib.sha256(
        json.dumps({str(p): p.read_text() for p in sources}, sort_keys=True).encode()
    ).hexdigest()
    identity = {
        "case": data.case,
        "source_seed": experiment.cfg["seed"],
        "config_hash": experiment.config_hash,
        "checkpoint": checkpoint,
        "checkpoint_sha256": None if path is None else file_sha256(path),
        "selected_step": selected_step,
        "dataset_sha256": data.dataset_sha256,
        "normalization_sha256": data.normalizer.digest(),
        "normalization_source_sha256": data.normalization_source_sha256,
        "split": split,
        "trajectory_ids": identifiers,
        "frames": frame_ids,
        "draws": draws,
        "batch_size": batch_size,
        "sensor_protocol": data.protocol.to_dict(),
        "source_code_hash": source_hash,
        "sampling_steps": experiment.cfg["sampling_steps"],
    }
    output = Path(output)
    checksum = output.with_suffix(".sha256.json")
    if output.exists():
        if not checksum.exists() or json.loads(checksum.read_text())["sha256"] != file_sha256(
            output
        ):
            raise ValueError("evaluation cache checksum mismatch")
        record = json.loads(output.read_text())
        actual = {(r["trajectory_id"], r["frame"], r["draw"]) for r in record["rows"]}
        if (
            record["identity"] != identity
            or not record["complete"]
            or actual != expected
            or len(record["rows"]) != len(expected)
        ):
            raise ValueError("evaluation cache identity or cohort coverage changed")
        return record
    model = experiment.make_model() if interpolation else experiment.load_model(path)
    model.eval()
    rows = []
    for draw in range(draws):
        for i, batch in enumerate(
            data.evaluation_batches(split, batch_size=batch_size, seed=2027, frames=frames)
        ):
            if interpolation:
                values, mask, context = model.conditioning(model_inputs(batch))
                prediction = (context * (1 - mask) + values * mask).flatten(2).transpose(1, 2)
            else:
                prediction = experiment.reconstruct(model, batch, seed=2027 + 100000 * draw + i)
            values = batch_metrics(data, prediction, batch)
            for j, sample in enumerate(batch.sample_ids):
                identifier, frame = sample.rsplit(":", 1)
                row = {
                    "source_seed": experiment.cfg["seed"],
                    "trajectory_id": identifier,
                    "frame": None if frame == "all" else int(frame),
                    "draw": draw,
                    "metrics": {key: float(value[j]) for key, value in values.items()},
                }
                rows.append(row)
    actual = {(r["trajectory_id"], r["frame"], r["draw"]) for r in rows}
    if actual != expected or len(rows) != len(expected):
        raise ValueError(
            "evaluation did not cover every declared trajectory/frame/draw exactly once"
        )
    record = {
        "complete": True,
        "identity": identity,
        "rows": rows,
        "aggregation": "average frames and draws within each IC/source before any uncertainty analysis; source seeds and ICs are crossed units",
    }
    write_json(output, record)
    write_json(checksum, {"sha256": file_sha256(output)})
    return record
