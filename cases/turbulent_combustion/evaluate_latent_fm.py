#!/usr/bin/env python
"""Evaluate one combustion LatentFM checkpoint on its fixed validation panel."""

import argparse
import json
import math
import sys
from dataclasses import replace
from functools import partial
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

CASE = Path(__file__).resolve().parent
sys.path.insert(0, str(CASE.parents[1] / "src"))

from phycoflow_reconstruction.config import load_config
from phycoflow_reconstruction.contracts import FieldSample, ObservationBatch
from phycoflow_reconstruction.data.manifest import SensorManifest, build_batch_from_manifest
from phycoflow_reconstruction.data.normalization import FieldNormalizer
from phycoflow_reconstruction.evaluation import reconstruction_metrics
from phycoflow_reconstruction.evaluation.checkpoint import (
    EvaluationRuntime,
    load_evaluation_runtime,
)
from phycoflow_reconstruction.training.model_lifecycle import evaluation_weight_context
from phycoflow_reconstruction.training.reconstruction_panel import TrainingReconstructionPanel
from phycoflow_reconstruction.training.reconstruction_preview import render_preview_payload
from phycoflow_reconstruction.training.run_store import (
    RunStore,
    file_sha256,
    load_project_checkpoint,
)


def save_preview_payload(
    path: Path,
    sample: FieldSample,
    batch: ObservationBatch,
    prediction: torch.Tensor,
    normalizer: FieldNormalizer,
    *,
    field_units: tuple[str, ...],
    show_observations: bool,
) -> None:
    """Capture the first fixed-panel reconstruction for rendering without another forward pass."""
    target = batch.target_fields
    assert target is not None and batch.obs_indices is not None
    if not bool(batch.query_valid_mask.all()):
        raise ValueError("combustion preview requires the complete valid grid")
    query_indices = batch.metadata["query_indices"][0].cpu()
    # Padded or invalid observations are masked by the renderer.
    obs_indices = batch.obs_indices[0].cpu().clamp_min(0)
    field_ids = batch.obs_field_ids[0].cpu()
    physical_observations = (
        batch.obs_values[0, :, 0].cpu() * normalizer.scale[field_ids] + normalizer.offset[field_ids]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        prediction_physical=normalizer.decode(prediction[0]).cpu().numpy(),
        target_physical=normalizer.decode(target[0]).cpu().numpy(),
        query_coords_physical=sample.coordinates_raw[query_indices].numpy(),
        obs_coords_physical=sample.coordinates_raw[obs_indices].numpy(),
        query_coords=batch.query_coords[0].cpu().numpy(),
        obs_coords=batch.obs_coords[0].cpu().numpy(),
        obs_values_physical=physical_observations.numpy(),
        obs_field_ids=field_ids.numpy(),
        obs_valid_mask=(
            batch.obs_valid_mask[0] if show_observations else torch.zeros_like(batch.obs_valid_mask[0])
        ).cpu().numpy(),
        logical_shape=np.asarray(sample.logical_shape),
        field_names=np.asarray(sample.field_names),
        field_units=np.asarray(field_units),
        sample_id=np.asarray(batch.sample_ids[0]),
    )


def write_preview(store: RunStore, payload: Path, panel_report: dict) -> str:
    run = store.run_dir
    example = dict(panel_report["examples"][0])
    epoch = panel_report["training_epoch"]
    paths = render_preview_payload(payload, epoch=epoch)
    with np.load(payload, allow_pickle=False) as arrays:
        grid = " × ".join(str(size) for size in arrays["logical_shape"])
    codec = panel_report["measurement"] == "dense_codec_distortion"
    stage = "Stage 0" if codec else "Stage 1"
    if codec:
        example.update(observed_point_field_indices=[], generation_steps=None)
        input_description = f"The codec received all fields on the complete {grid} grid. "
    else:
        sensor_count = len(example["observed_point_field_indices"])
        input_description = (
            f"The flow reconstructed all fields over the complete {grid} grid from "
            f"{sensor_count} temperature observations. Open circles mark the observations. "
        )
    preview = {
        **example,
        "split": panel_report["split"],
        "measurement": panel_report["measurement"],
        "training_epoch": epoch,
        "global_step": panel_report["global_step"],
        "checkpoint": panel_report["checkpoint"],
        "checkpoint_sha256": panel_report["checkpoint_sha256"],
        "device": panel_report["device"],
        "payload": str(payload.relative_to(run)),
        "figures": {path.suffix[1:]: str(path.relative_to(run)) for path in paths},
    }
    metrics_path = payload.parent / "latest_metrics.json"
    store.write_json(str(metrics_path.relative_to(run)), preview)
    (payload.parent / "README.md").write_text(
        "# LatentFM reconstruction preview\n\n"
        f"{stage} epoch {epoch:g} on the first frame of the fixed VALIDATION panel, "
        f"`{example['sample_id']}`, using `{panel_report['checkpoint']}`. "
        f"{input_description}Each error panel reports the relative L2 error "
        "on the plotted physical grid. The dataset supplies native values with unspecified field units.\n\n"
        "![Five-field ground truth, LatentFM reconstruction and absolute error](latest_reconstruction.png)\n\n"
        "[PDF master](latest_reconstruction.pdf) · [Frame metrics](latest_metrics.json) · "
        "[Prediction payload](latest_reconstruction.npz) · "
        f"[{panel_report['sample_count']}-frame validation](../reconstruction_panel/"
        f"{Path(panel_report['checkpoint']).stem}.json)\n",
        encoding="utf-8",
    )
    return str(metrics_path.relative_to(run))


def backfill_codec_preview(
    store: RunStore, runtime: EvaluationRuntime, payload: Path, report: dict
) -> None:
    """Render the cached panel's first codec example and keep the panel record intact."""
    if not report["valid"] or report["measurement"] != "dense_codec_distortion":
        raise ValueError("codec preview requires a valid dense-codec assessment")
    dataset = runtime.dataset
    example = report["examples"][0]
    manifest_path = store.run_dir / example["sensor_manifest"]
    if file_sha256(manifest_path) != example["sensor_manifest_sha256"]:
        raise ValueError("preview sensor manifest differs from the saved panel")
    sample = dataset[example["sample_index"]]
    manifest = SensorManifest.load(manifest_path)
    batch = build_batch_from_manifest([sample], manifest, dataset.path, query_points=None).to(
        runtime.device
    )
    if batch.sample_ids != (report["sample_ids"][0],):
        raise ValueError("preview frame differs from the saved panel")
    batch = replace(batch, obs_valid_mask=torch.zeros_like(batch.obs_valid_mask))
    target = batch.target_fields
    assert target is not None
    with evaluation_weight_context(runtime.model), torch.no_grad():
        prediction = runtime.model.reconstruct_codec(batch).prediction
        save_preview_payload(
            payload, sample, batch, prediction, dataset.normalizer,
            field_units=tuple(dataset.data_spec.field_units), show_observations=False,
        )
        metrics = reconstruction_metrics(
            prediction, target, batch, dataset.field_names, normalizer=dataset.normalizer
        )
    preview_example = {**example, "metrics": metrics}
    write_preview(
        store, payload, {**report, "examples": [preview_example], "device": str(runtime.device)}
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, help="An immutable epoch_NNN checkpoint name")
    parser.add_argument("--device")
    parser.add_argument("--preview", action="store_true", help="Render the first fixed-panel example")
    args = parser.parse_args()

    run = args.run.resolve()
    checkpoint = run / "checkpoints" / (Path(args.checkpoint).stem + ".pt")
    checkpoint_hash = file_sha256(checkpoint)
    report_path = run / "evaluation" / "reconstruction_panel" / f"{checkpoint.stem}.json"
    payload = run / "evaluation" / "training_preview" / "latest_reconstruction.npz"
    cached_report = None
    if report_path.is_file():
        report = json.loads(report_path.read_text())
        cached_report = report
        if report["checkpoint_sha256"] != checkpoint_hash:
            raise ValueError(f"checkpoint changed since assessment: {checkpoint}")
        if not args.preview:
            print(report_path)
            return 0 if report["valid"] else 1
        metrics_path = payload.parent / "latest_metrics.json"
        if metrics_path.is_file():
            preview = json.loads(metrics_path.read_text())
            if preview["checkpoint_sha256"] == checkpoint_hash and all(
                (run / relative).is_file()
                for relative in (preview["payload"], *preview["figures"].values())
            ):
                print(report_path)
                return 0 if report["valid"] else 1

    started = perf_counter()
    manifest = json.loads((run / "run_manifest.json").read_text())
    config = load_config(run / "resolved_config.yaml")
    if config["case"] != "turbulent_combustion" or config["model"]["name"] != "latent_fm":
        raise ValueError("expected a native combustion LatentFM run")
    global_step = int(load_project_checkpoint(checkpoint)["global_step"])
    if global_step % manifest["steps_per_epoch"]:
        raise ValueError("validation requires a complete reporting epoch")
    native_stage = int(config["model"]["stage"])
    codec = native_stage == 1
    runtime = load_evaluation_runtime(
        run, split="validation", checkpoint=checkpoint.name,
        sensor_config=CASE / "configs" / "sensors" / "T_only_random.yaml",
        generation_steps=None, device_name=args.device, include_temporal_derivative=False,
    )
    sample_count = int(config["evaluation"]["max_samples"])
    try:
        if codec and cached_report is not None:
            backfill_codec_preview(RunStore(run, runtime.config), runtime, payload, cached_report)
            print(report_path)
            return 0
        if sample_count < 1 or sample_count > len(runtime.dataset):
            raise ValueError("configured validation panel is outside the validation split")
        validation_frames = list(runtime.dataset.selection.frame_indices[:sample_count])
        field_units = tuple(runtime.dataset.data_spec.field_units)
    finally:
        runtime.dataset.close()
    runtime.config["evaluation"]["reconstruction_panel"] = {
        "sample_indices": list(range(sample_count)),
        "seeds": [runtime.seed],
        "generation_steps": runtime.generation_steps,
    }
    store = RunStore(run, runtime.config)
    panel = TrainingReconstructionPanel(
        runtime.config, model=runtime.model, store=store,
        steps_per_epoch=manifest["steps_per_epoch"], device=runtime.device,
        codec_reconstruction=codec,
    )
    capture = partial(
        save_preview_payload, payload, field_units=field_units, show_observations=not codec
    ) if args.preview else None
    report = panel(global_step, capture_first=capture)
    assert report is not None
    panel.close()

    per_field_rmse = {
        name: math.sqrt(mse) for name, mse in report["metrics"]["per_field_mse_physical"].items()
    }
    observed = None if codec else {
        "field": "T",
        "count_per_snapshot": 256,
        "expected_output": "native sparse-observation overwrite",
        "max_snapshot_normalized_mse": max(
            example["metrics"]["observed_entry_mse_normalized"] for example in report["examples"]
        ),
    }
    if observed is not None:
        observed["passed"] = observed["max_snapshot_normalized_mse"] == 0.0 and all(
            len(example["observed_point_field_indices"]) == 256 for example in report["examples"]
        )
    report.update(
        valid=all(math.isfinite(value) for value in per_field_rmse.values())
        and (observed is None or observed["passed"]),
        measurement="dense_codec_distortion" if codec else "native_sparse_flow_reconstruction",
        checkpoint=str(checkpoint.relative_to(run)),
        checkpoint_sha256=checkpoint_hash,
        resolved_config_sha256=file_sha256(run / "resolved_config.yaml"),
        validation_frame_indices=validation_frames,
        per_field_rmse_physical=per_field_rmse,
        observation_contract=observed,
        seconds=perf_counter() - started,
        device=str(runtime.device),
    )
    if args.preview and report["valid"]:
        report["preview"] = write_preview(store, payload, report)
    store.write_json(report_path.relative_to(run), report)
    print(report_path)
    return 0 if report["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
