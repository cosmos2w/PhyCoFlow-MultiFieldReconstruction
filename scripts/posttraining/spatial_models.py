"""Pretrained combustion prediction adapters for the spatial-support comparison."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import torch
from torch.utils.checkpoint import checkpoint

from phycoflow_reconstruction.config import load_config
from phycoflow_reconstruction.contracts import FieldSample, ObservationBatch
from phycoflow_reconstruction.data.manifest import dataset_fingerprint
from phycoflow_reconstruction.data.sensor_protocols import build_observation_batch
from phycoflow_reconstruction.models.flows.pointcloud.core.observation import (
    apply_endpoint_observation_consistency,
    build_smooth_observation_maps,
    scatter_observed_values,
)
from phycoflow_reconstruction.training.common import sensor_protocol_from_config
from phycoflow_reconstruction.training.source import load_source_model, source_hashes

_PRETRAINED = Path(__file__).resolve().parents[2] / "cases/turbulent_combustion/runs/01_Pretrained"
_SOURCES = {
    "DeepONet": ("DeepONet_Live_Epoch5000/run", 5000, "live", "d1a275b33f7f"),
    "FFM": (
        "FFM_Coverage_Smooth_Euler8_EMA_Epoch5000/run",
        5000,
        "ema_materialized",
        "aa2b2c2d6e96",
    ),
    "GeoFNO": ("_Sources/GeoFNO_Live_Epoch2580", 2580, "live", "3e50b1e36cdb"),
}
_FIELDS = ("CH4", "CO", "T", "U_1", "p")
_GRID_SHAPE = (100, 403)


class SpatialModel:
    """Trainable source weights with matched observation and query indices.

    Keep the model in evaluation mode for the native FFM rollout. Gradients
    follow the caller's PyTorch gradient mode. Frame IDs index the opened
    split. Point models evaluate the requested sites. GeoFNO applies the
    globally coupled operator on its native grid before gathering sites.
    """

    def __init__(
        self,
        name: str,
        device: str | torch.device,
        *,
        split: str = "train",
        ffm_query_slots: int = 16_384,
        ffm_checkpointing: bool = True,
    ) -> None:
        if name not in _SOURCES:
            raise ValueError(f"unknown spatial comparison model {name!r}")
        if split not in {"train", "validation"}:
            raise ValueError("spatial comparison opens only train or validation")
        if ffm_query_slots < 1:
            raise ValueError("FFM query slots per chunk must be positive")
        self.name = name
        self.device = torch.device(device)
        self.ffm_query_slots = ffm_query_slots
        self.ffm_checkpointing = ffm_checkpointing

        run, epoch, weight_view, checkpoint_hash_prefix = _SOURCES[name]
        run_dir = (_PRETRAINED / run).resolve()
        self.config = load_config(run_dir / "resolved_config.yaml")
        self.config.update(
            source_run=str(run_dir),
            source_checkpoint="last",
            source={"weight_view": weight_view},
        )
        snapshot_receipt = run_dir / "snapshot_receipt.json"
        if snapshot_receipt.is_file():
            self.config["source"].update(
                admission="frozen_snapshot", snapshot_receipt=str(snapshot_receipt)
            )
        self.config["dataset"].update(split=split, physical_measure="native_rectilinear_area")
        self.config["runtime"]["device"] = str(self.device)
        hashes = source_hashes(self.config)
        if not hashes["checkpoint"].startswith(checkpoint_hash_prefix):
            raise ValueError(f"checkpoint for {name} disagrees with the pretrained catalog")
        self.model, self.dataset, source = load_source_model(self.config, self.device)
        self.model.eval()
        sample = self.dataset[0]
        if (
            sample.logical_shape != _GRID_SHAPE
            or sample.field_names != _FIELDS
            or sample.coordinates.shape != (40_300, 2)
        ):
            self.dataset.close()
            raise ValueError("the source does not use the native five-field combustion grid")
        self.coordinates = sample.coordinates_raw.to(self.device)
        self.mass = self.dataset.physical_weights.to(self.device)
        self._model_coordinates = sample.coordinates.to(self.device)
        self._native_ids = torch.arange(sample.values.shape[0])
        self._frame_ids = (0,)
        self._frame_samples = [sample]
        self._protocol = sensor_protocol_from_config(self.config)
        self.identity = {
            "name": name,
            "source_run": str(run_dir),
            "checkpoint": str(run_dir / "checkpoints/last.pt"),
            "reporting_epoch": epoch,
            "checkpoint_sha256": hashes["checkpoint"],
            "resolved_config_sha256": hashes["resolved_config"],
            **source,
            "split": split,
            "dataset_fingerprint": dataset_fingerprint(self.dataset.path),
            "normalizer_sha256": self.dataset.normalizer.digest(),
            "native_measure_sha256": self.dataset.physical_measure_receipt["sha256"],
            "fields": list(_FIELDS),
            "grid_shape": list(_GRID_SHAPE),
            "sensor_protocol": self._protocol.to_dict(),
            "query_execution": "native_grid_then_gather" if name == "GeoFNO" else "requested_sites",
            "members": 2 if name == "FFM" else 1,
        }
        if name == "FFM":
            self._steps = int(self.config["evaluation"]["generation_steps"])
            if (
                self._steps != 8
                or self.model.ode_solver != "euler"
                or self.model.obs_consistency_mode != "endpoint_smooth"
                or self.model.rollout_velocity_limit != 12.0
            ):
                raise ValueError("expected the Coverage EMA Smooth Euler8 rollout")
            self.identity.update(
                generation_steps=self._steps,
                solver=self.model.ode_solver,
                observation_consistency=self.model.obs_consistency_mode,
                prior_coupling="independent native draws indexed by shared site IDs",
                ffm_query_slots=ffm_query_slots,
                ffm_checkpointing=ffm_checkpointing,
            )

    def _samples(self, frame_ids: Sequence[int]) -> list[FieldSample]:
        ids = tuple(int(index) for index in frame_ids)
        if not ids or any(index < 0 or index >= len(self.dataset) for index in ids):
            raise IndexError("frame IDs must be non-empty and within the opened split")
        if ids != self._frame_ids:
            self._frame_samples = [self.dataset[index] for index in ids]
            self._frame_ids = ids
        return self._frame_samples

    def _sites(self, site_ids: torch.Tensor) -> torch.Tensor:
        if site_ids.ndim != 1 or site_ids.numel() == 0 or site_ids.dtype != torch.long:
            raise ValueError("site IDs must be a non-empty one-dimensional long tensor")
        ids = site_ids.cpu()
        if bool(((ids < 0) | (ids >= self._native_ids.numel())).any()):
            raise IndexError("site IDs must resolve to native combustion points")
        return ids

    def reference(self, frame_ids: Sequence[int], site_ids: torch.Tensor) -> torch.Tensor:
        """Return normalized truth as [condition, requested site, field]."""
        sites = self._sites(site_ids)
        return torch.stack([sample.values[sites] for sample in self._samples(frame_ids)]).to(
            self.device
        )

    def predict(self, frame_ids: Sequence[int], site_ids: torch.Tensor, seed: int) -> torch.Tensor:
        """Return [member, condition, requested site, field] in original site order."""
        sites = self._sites(site_ids)
        native_order = torch.equal(sites, self._native_ids)
        complete_grid = native_order or self.name == "GeoFNO"
        batch = build_observation_batch(
            self._samples(frame_ids),
            replace(self._protocol, seed=int(seed)),
            query_indices=None if complete_grid else sites,
        )
        # Fitting targets and physical weights are consumed by the comparison,
        # outside the reconstruction model.
        batch = replace(batch, target_fields=None, metadata={}).to(self.device)
        device_sites = sites.to(self.device)
        if self.name == "FFM":
            return self._predict_ffm(batch, device_sites, int(seed), native_order=native_order)

        prediction = self.model.forward_batch(batch)
        if self.name == "GeoFNO" and not native_order:
            prediction = prediction.index_select(1, device_sites)
        return prediction.unsqueeze(0)

    def _predict_ffm(
        self,
        batch: ObservationBatch,
        sites: torch.Tensor,
        seed: int,
        *,
        native_order: bool,
    ) -> torch.Tensor:
        model = self.model
        backbone = model.model
        batch_size = batch.query_coords.shape[0]
        value_map, mask_map = build_smooth_observation_maps(
            coords=batch.query_coords,
            obs_coords=batch.obs_coords,
            obs_values=batch.obs_values,
            obs_mask=batch.obs_valid_mask,
            obs_field_ids=batch.obs_field_ids,
            n_fields=model.num_fields,
            sigma=model.obs_consistency_sigma,
            chunk_size=model.obs_consistency_chunk_size,
        )
        native_coordinates = self._model_coordinates.unsqueeze(0).expand(batch_size, -1, -1)
        # Draw on the native support so identical seeds couple identical
        # physical points across arms, including when their query orders differ.
        generator = torch.Generator(device=self.device).manual_seed(seed)
        with torch.no_grad():
            initial = []
            for _ in range(2):
                native_state = model.sample_source(native_coordinates, generator=generator)
                initial.append(
                    native_state if native_order else native_state.index_select(1, sites)
                )
            states = torch.stack(initial)

        condition = backbone.prepare_condition_context(
            batch.obs_coords, batch.obs_values, batch.obs_valid_mask, batch.obs_field_ids
        )
        times = torch.linspace(0.0, 1.0, self._steps + 1, device=self.device, dtype=states.dtype)

        def integrate(coords, starts, values, mask):
            # CQ queries read the same sensor latents and top-k sensor support
            # at each site. The cached features retain the parameter graph.
            query = backbone.prepare_rollout_query_context(
                coords, condition, cache_level="static_features"
            )
            endpoints = []
            for state in starts.unbind(0):
                for index in range(self._steps):
                    time = times[index].expand(batch_size)
                    learned = backbone.forward_query_chunk(time, state, coords, condition, query)
                    drift = apply_endpoint_observation_consistency(
                        state,
                        model._limit_rollout_velocity(learned),
                        time,
                        values,
                        mask,
                        strength=model.obs_consistency_strength,
                        schedule_power=model.obs_consistency_schedule_power,
                    )
                    state = state + (times[index + 1] - times[index]) * drift
                endpoints.append(state)
            return torch.stack(endpoints)

        chunk_size = max(1, self.ffm_query_slots // batch_size)
        use_checkpoint = self.ffm_checkpointing and torch.is_grad_enabled()
        chunks = []
        for start in range(0, sites.numel(), chunk_size):
            chunk = slice(start, start + chunk_size)
            inputs = (
                batch.query_coords[:, chunk],
                states[:, :, chunk],
                value_map[:, chunk],
                mask_map[:, chunk],
            )
            endpoint = (
                checkpoint(integrate, *inputs, use_reentrant=False)
                if use_checkpoint
                else integrate(*inputs)
            )
            chunks.append(endpoint)
        prediction = torch.cat(chunks, dim=2)
        if model.obs_consistency_final_clamp:
            positions = torch.full(
                (self._native_ids.numel(),), -1, dtype=torch.long, device=self.device
            )
            positions[sites] = torch.arange(sites.numel(), device=self.device)
            clamp_indices = positions[batch.obs_indices.clamp_min(0)]
            clamp_mask = batch.obs_valid_mask & (clamp_indices >= 0)
            prediction = torch.stack(
                [
                    scatter_observed_values(
                        state, batch.obs_values, clamp_mask, clamp_indices, batch.obs_field_ids
                    )
                    for state in prediction.unbind(0)
                ]
            )
        return prediction
