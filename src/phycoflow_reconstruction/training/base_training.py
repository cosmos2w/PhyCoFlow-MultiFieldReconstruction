"""Shared plain base-training loop for every Phase-4 model adapter.

The loop is intentionally conventional and readable: sample a deterministic
mini-batch, build the common observation contract, compute the adapter's native
data/generative loss, update, and checkpoint atomically. `max_steps` truncates
only integration checks; normal configs run their declared epochs.
"""

from __future__ import annotations

import json
import math
from collections import deque
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

from ..data.factory import open_field_dataset
from ..data.manifest import dataset_fingerprint, manifest_from_batch
from ..data.normalization import FieldNormalizer
from ..data.training_batches import build_training_batch_source, dataset_field_bytes
from ..evaluation import reconstruction_metrics
from ..models import build_model
from ..registry import MODEL_REGISTRY
from ..utils.reproducibility import seed_everything
from .benchmark_telemetry import BenchmarkTelemetry
from .checkpointing import PeriodicCheckpointManager
from .common import (
    iter_unique_batch_indices,
)
from .model_lifecycle import (
    add_training_aux_state,
    after_optimizer_step,
    backward_and_clip_model_loss,
    evaluation_weight_context,
    load_training_aux_state,
)
from .monitoring import TrainingMonitor
from .reconstruction_preview import TrainingReconstructionPreview
from .run_store import (
    RunStore,
    checkpoint_model_state,
    file_sha256,
    load_model_state_strict,
    load_project_checkpoint,
)


def _build_dataset(config: Mapping[str, Any]):
    data = config["dataset"]
    if not bool(data.get("benchmark_eligible", True)) and not bool(
        data.get("allow_nonbenchmark", False)
    ):
        raise ValueError(
            "this dataset is an integration fixture, not a formal benchmark; set "
            "dataset.allow_nonbenchmark=true only for an acknowledged integration run"
        )
    return open_field_dataset(data)


def run_base_training(
    config: Mapping[str, Any],
    *,
    case_dir: str | Path,
    max_steps: int | None = None,
    resume: str | Path | None = None,
) -> Path:
    if config["stage"] != "base_training":
        raise ValueError("run_base_training accepts only stage=base_training")
    if (
        resume is None
        and config["model"]["name"] == "diffusion_pde"
        and config["model"].get("formulation", "ddpm") != "edm"
    ):
        raise ValueError(
            "New DiffusionPDE training requires the EDM profile in "
            "configs/models/diffusion_pde.yaml; archived DDPM runs remain loadable and resumable."
        )
    seed = int(config["runtime"].get("seed", 42))
    ordered_recording = bool(config["runtime"].get("ordered_base_recording", False))
    external_assessment = bool(config.get("evaluation", {}).get("external_assessment", False))
    seed_everything(
        seed,
        bool(config["runtime"].get("deterministic", True)),
        strict_algorithms=bool(config["runtime"].get("strict_algorithms", False)),
    )
    device = torch.device(config["runtime"].get("device", "cpu"))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")

    dataset = _build_dataset(config)
    if not len(dataset):
        raise ValueError(f"training split is empty for {config['dataset']['path']}")
    model_config = config["model"]
    codec_source = None
    if model_config.get("stage1_checkpoint_sha256") is not None:
        codec_path = model_config["stage1_checkpoint"]
        parent = load_project_checkpoint(codec_path)
        parent_normalizer = FieldNormalizer(**parent["normalization"])
        if parent_normalizer.digest() != dataset.normalizer.digest():
            raise ValueError("Stage0 codec normalization disagrees with the Stage1 training dataset")
        codec_source = {
            "checkpoint": codec_path,
            "sha256": model_config["stage1_checkpoint_sha256"],
            "global_step": parent["global_step"],
            "normalization_digest": parent_normalizer.digest(),
        }
        del parent
    model = build_model(model_config, dataset.data_spec).to(device)
    registry_entry = MODEL_REGISTRY.get(config["model"]["name"])
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    trainable_parameter_count = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    telemetry_settings = config.get("benchmark_telemetry", {})
    if not isinstance(telemetry_settings, Mapping):
        raise TypeError("benchmark_telemetry must be a mapping")
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["optimization"].get("lr", 1e-4)),
        weight_decay=float(config["optimization"].get("weight_decay", 0.0)),
    )

    if resume is None:
        experiment = config["output"].get("experiment_name", f"base_{config['model']['name']}")
        store = RunStore.create(case_dir, experiment, config)
        start_step = 0
    else:
        store = RunStore.resume(resume, config)
        checkpoint = store.load_checkpoint("last")
        checkpoint_normalizer = FieldNormalizer(**checkpoint["normalization"])
        if checkpoint_normalizer.digest() != dataset.normalizer.digest():
            raise ValueError("checkpoint normalization disagrees with the configured dataset")
        load_model_state_strict(model, checkpoint["model"])
        load_training_aux_state(model, checkpoint)
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_step = int(checkpoint["global_step"])
        if ordered_recording:
            store.recover_metric_histories(start_step)

    batch_size = int(config["optimization"].get("batch_size", 1))
    epochs = int(config["optimization"].get("epochs", 1))
    backward_loss_scale = float(config["optimization"].get("backward_loss_scale", 1.0))
    adaptive_backward_scaling = bool(
        config["optimization"].get("adaptive_backward_scaling", False)
    )
    steps_per_epoch = math.ceil(len(dataset) / batch_size)
    configured_steps = epochs * steps_per_epoch
    if start_step >= configured_steps:
        raise ValueError(f"run already reached configured_steps={configured_steps}")
    final_step = (
        min(configured_steps, start_step + max_steps) if max_steps is not None else configured_steps
    )
    query_points = (
        None if model.capabilities.structured_grid_required else config["model"].get("query_points")
    )
    index_generator = torch.Generator(device="cpu").manual_seed(seed + 17)
    if resume is not None:
        torch.set_rng_state(checkpoint["rng_state"]["torch_cpu"])
        if device.type == "cuda" and checkpoint["rng_state"].get("torch_cuda"):
            torch.cuda.set_rng_state_all(checkpoint["rng_state"]["torch_cuda"])
        index_generator.set_state(checkpoint["rng_state"]["index_generator"])
        backward_loss_scale = float(
            checkpoint.get("training_state", {}).get(
                "backward_loss_scale", backward_loss_scale
            )
        )
    store.update_manifest(
        dataset_path=str(dataset.path),
        dataset_fingerprint=dataset_fingerprint(dataset.path),
        dataset_split=dataset.split_name,
        split_strategy=dataset.selection.strategy,
        model_name=registry_entry.name,
        model_version=registry_entry.version,
        model_registry_metadata=registry_entry.metadata,
        benchmark_telemetry_enabled=bool(telemetry_settings.get("enabled", False)),
        normalization_method=dataset.normalizer.method,
        normalization_digest=dataset.normalizer.digest(),
    )
    if ordered_recording:
        store.update_manifest(training_split_sample_count=len(dataset), steps_per_epoch=steps_per_epoch)
    if codec_source is not None:
        store.update_manifest(latent_fm_stage0_source=codec_source)
    store.save_artifact("normalization.pt", dataset.normalizer.state_dict())
    store.write_json(
        "artifacts/split_manifest.json",
        {
            "split": dataset.selection.split,
            "strategy": dataset.selection.strategy,
            "trajectory_indices": list(dataset.selection.trajectory_indices),
            "frame_indices": list(dataset.selection.frame_indices),
        },
    )
    store.set_status("running", start_step=start_step, final_step=final_step)

    step_count = final_step - start_step
    sampled_indices = iter_unique_batch_indices(
        len(dataset),
        step_count,
        batch_size,
        generator=index_generator,
    )
    pending_index_states = deque()
    consumed_index_state = None

    def track_sampled_indices():
        # Workers may request future batches. Checkpoint only the RNG state of
        # the last accepted update, because requested batches are regenerated.
        for indices in sampled_indices:
            pending_index_states.append(index_generator.get_state())
            yield indices

    batch_source = build_training_batch_source(
        dataset,
        track_sampled_indices() if ordered_recording else sampled_indices,
        config,
        query_points=query_points,
        device=device,
        start_step=start_step,
    )
    store.update_manifest(
        training_data_strategy=batch_source.strategy,
        training_dataset_logical_bytes=dataset_field_bytes(dataset),
    )

    monitor = TrainingMonitor(
        store.run_dir,
        start_step=start_step,
        final_step=final_step,
        configured_steps=configured_steps,
        steps_per_epoch=steps_per_epoch,
        description=f"base:{config['model']['name']}",
        enabled=bool(config["runtime"].get("progress", True)),
        plot_every_steps=int(config["runtime"].get("plot_every_steps", 10)),
        resume_state=checkpoint.get("training_monitor") if ordered_recording and resume is not None else None,
    )
    preview = TrainingReconstructionPreview(
        config,
        store=store,
        steps_per_epoch=steps_per_epoch,
        device=device,
    )
    checkpoint_manager = PeriodicCheckpointManager(
        config,
        store=store,
        steps_per_epoch=steps_per_epoch,
    )
    reconstruction_panel = None
    if config.get("evaluation", {}).get("reconstruction_panel") is not None:
        from .reconstruction_panel import TrainingReconstructionPanel

        reconstruction_panel = TrainingReconstructionPanel(
            config, model=model, store=store, steps_per_epoch=steps_per_epoch, device=device
        )
        checkpoint_manager.panel_evaluator = reconstruction_panel
    telemetry = BenchmarkTelemetry.from_config(
        config,
        store.run_dir,
        device=device,
        steps_per_epoch=steps_per_epoch,
        parameter_count=parameter_count,
        trainable_parameter_count=trainable_parameter_count,
    )
    last_batch = None
    for step_offset, batch in enumerate(batch_source):
        global_step = start_step + step_offset
        telemetry.start_step(global_step)
        model.train()
        losses, gradient_norm, backward_loss_scale, backward_retries = (
            backward_and_clip_model_loss(
                model,
                batch,
                model.parameters(),
                float(config["optimization"].get("grad_clip", 1.0)),
                initial_scale=backward_loss_scale,
                adaptive=adaptive_backward_scaling,
                device=device,
                start_phase=telemetry.start_phase,
                end_phase=telemetry.end_phase,
            )
        )
        telemetry.start_phase("optimizer")
        optimizer.step()
        after_optimizer_step(model)
        telemetry.end_phase("optimizer")
        telemetry.finish_step()
        if (global_step + 1) % steps_per_epoch == 0:
            telemetry.finish_epoch((global_step + 1) // steps_per_epoch, flush=not ordered_recording)
        row = {
            "step": global_step + 1,
            "total": float(losses.total.detach().cpu()),
            "gradient_norm": float(torch.as_tensor(gradient_norm).detach().cpu()),
            "backward_loss_scale": backward_loss_scale,
            "backward_retries": backward_retries,
            **{name: float(value.detach().cpu()) for name, value in losses.components.items()},
        }
        if ordered_recording:
            consumed_index_state = pending_index_states.popleft()
            row["objective_condition_visits"] = len(batch.sample_ids)
        monitor.record(row, lr=optimizer.param_groups[0]["lr"])
        checkpoint_result = None
        terminal_external_save = external_assessment and global_step + 1 == final_step
        if not terminal_external_save and checkpoint_manager.due_for_preview_or_checkpoint(global_step + 1, preview):
            if ordered_recording and checkpoint_manager.due(global_step + 1):
                # Keep the full trace through the same recovery cursor as the checkpoint.
                telemetry.write()
            checkpoint_result = checkpoint_manager.save(
                _base_checkpoint_payload(
                    model,
                    optimizer,
                    global_step=global_step + 1,
                    config=config,
                    dataset=dataset,
                    evaluation_mse=None,
                    parameter_count=parameter_count,
                    trainable_parameter_count=trainable_parameter_count,
                    index_generator=index_generator,
                    device=device,
                    config_sha256=store.config_hash,
                    backward_loss_scale=backward_loss_scale,
                    consumed_index_state=consumed_index_state,
                    training_monitor=monitor.checkpoint_state() if ordered_recording else None,
                ),
                model=model,
                preview=preview,
                global_step=global_step + 1,
                fallback_metric=row["total"],
            )
        if checkpoint_result is not None:
            monitor.record_validation(checkpoint_manager.last_validation_report)
        monitor.finish_step(
            checkpoint_checked=(
                checkpoint_result is not None and checkpoint_manager.last_best_checked
            ),
            best_checkpoint_saved=(
                checkpoint_result is not None and checkpoint_result[1] is not None
            ),
        )
        last_batch = batch
    batch_source.close()
    telemetry.close()

    if last_batch is None:
        raise ValueError("training performed no optimizer steps")
    evaluation_mse = None
    if not external_assessment:
        model.eval()
        with evaluation_weight_context(model), torch.no_grad():
            evaluation_generator = torch.Generator(device=device).manual_seed(seed + 1_000_003)
            reconstruction = model.reconstruct(
                last_batch,
                steps=int(config.get("evaluation", {}).get("generation_steps", 2)),
                generator=evaluation_generator,
            )
            target = last_batch.target_fields
            metrics = (
                reconstruction_metrics(
                    reconstruction.prediction, target, last_batch, dataset.field_names
                )
                if target is not None
                else {}
            )
            evaluation_mse = metrics.get("mse_normalized")

    training_manifest = manifest_from_batch(last_batch, dataset.path, dataset.split_name)
    training_manifest.save(store.run_dir / "artifacts" / "training_sensor_manifest.json")
    store.update_manifest(training_sensor_manifest_sha256=training_manifest.digest())
    if not external_assessment:
        store.write_json(
            "evaluation/integration.json",
            {
                **metrics,
                "sample_ids": list(last_batch.sample_ids),
                "sensor_manifest_sha256": training_manifest.digest(),
                "scope": "last_training_batch_integration_check"
                if max_steps is not None
                else "training_endpoint",
            },
        )

    checkpoint = _base_checkpoint_payload(
        model,
        optimizer,
        global_step=final_step,
        config=config,
        dataset=dataset,
        evaluation_mse=evaluation_mse,
        parameter_count=parameter_count,
        trainable_parameter_count=trainable_parameter_count,
        index_generator=index_generator,
        device=device,
        config_sha256=store.config_hash,
        backward_loss_scale=backward_loss_scale,
        consumed_index_state=consumed_index_state,
        training_monitor=monitor.checkpoint_state() if ordered_recording else None,
    )
    saved = checkpoint_manager.save(
        checkpoint,
        model=model,
        preview=preview,
        global_step=final_step,
        fallback_metric=float(row["total"]),
        force=True,
    )
    if reconstruction_panel is not None:
        reconstruction_panel.close()
    if saved is None:
        raise RuntimeError("final checkpoint save was unexpectedly disabled")
    last_checkpoint, saved_best_checkpoint = saved
    if last_checkpoint is None:
        raise RuntimeError("forced final save did not create last.pt")
    monitor.record_validation(checkpoint_manager.last_validation_report)
    best_checkpoint_saved = saved_best_checkpoint is not None
    best_checkpoint = store.run_dir / "checkpoints" / "best.pt"
    if not external_assessment and not best_checkpoint.is_file():
        best_checkpoint = store.save_checkpoint("best", checkpoint)
        best_checkpoint_saved = True
    monitor.close(
        checkpoint_checked=True,
        best_checkpoint_saved=best_checkpoint_saved,
    )
    preview.close()
    if not external_assessment:
        manifest = json.loads((store.run_dir / "run_manifest.json").read_text())
        store.update_manifest(checkpoint_hashes={
            **manifest.get("checkpoint_hashes", {}),
            "last": file_sha256(last_checkpoint),
            "best": file_sha256(best_checkpoint),
        })
    status = "completed" if final_step >= configured_steps else "integration_truncated"
    store.set_status(
        status,
        global_step=final_step,
        configured_steps=configured_steps,
        evaluation_mse=evaluation_mse,
        parameter_count=parameter_count,
        trainable_parameter_count=trainable_parameter_count,
        peak_cuda_memory_bytes=torch.cuda.max_memory_allocated(device)
        if device.type == "cuda"
        else 0,
    )
    dataset.close()
    return store.run_dir


def _base_checkpoint_payload(
    model,
    optimizer,
    *,
    global_step: int,
    config: Mapping[str, Any],
    dataset,
    evaluation_mse: float | None,
    parameter_count: int,
    trainable_parameter_count: int,
    index_generator: torch.Generator,
    device: torch.device,
    config_sha256: str,
    backward_loss_scale: float,
    consumed_index_state: torch.Tensor | None = None,
    training_monitor: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the same resumable payload for periodic and terminal saves."""
    payload = {
        "model": checkpoint_model_state(model),
        "optimizer": optimizer.state_dict(),
        "global_step": int(global_step),
        "model_name": config["model"]["name"],
        "model_config": dict(config["model"]),
        "data_spec": asdict(dataset.data_spec),
        "normalization": dataset.normalizer.state_dict(),
        "evaluation_mse": evaluation_mse,
        "parameter_count": parameter_count,
        "trainable_parameter_count": trainable_parameter_count,
        "config_sha256": config_sha256,
        "training_state": {"backward_loss_scale": float(backward_loss_scale)},
        "rng_state": {
            "torch_cpu": torch.get_rng_state(),
            "torch_cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
            "index_generator": index_generator.get_state()
            if consumed_index_state is None
            else consumed_index_state,
        },
    }
    if training_monitor is not None:
        payload["training_monitor"] = training_monitor
    return add_training_aux_state(payload, model)
