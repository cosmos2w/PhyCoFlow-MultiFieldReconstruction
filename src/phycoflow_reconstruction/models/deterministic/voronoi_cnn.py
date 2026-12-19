"""Voronoi-assisted full-grid regression following Fukami et al. (2021)."""

from __future__ import annotations

import math

import torch
from torch import nn

from ...contracts import ModelCapabilities, ObservationBatch
from ...data.observations import rasterize_observations
from ..base import BaseReconstructionModel


class VoronoiCNNRegressor(BaseReconstructionModel):
    capabilities = ModelCapabilities(
        "grid", False, True, True, False, ("base_training", "post_training")
    )

    def __init__(
        self,
        num_fields: int,
        logical_shape: tuple[int, ...],
        hidden_channels: int = 48,
        layers: int = 7,
    ) -> None:
        super().__init__()
        if len(logical_shape) != 2:
            raise ValueError("Voronoi-CNN requires a two-dimensional logical grid")
        for name, value in (("hidden_channels", hidden_channels), ("layers", layers)):
            if type(value) is not int or value < 1:
                raise ValueError(f"Voronoi-CNN {name} must be a positive integer")
        self.num_fields = num_fields
        self.logical_shape = logical_shape
        convolutions: list[nn.Module] = []
        in_channels = 2 * num_fields
        for _ in range(layers):
            convolutions.extend(
                [nn.Conv2d(in_channels, hidden_channels, kernel_size=7, padding=3), nn.ReLU()]
            )
            in_channels = hidden_channels
        convolutions.append(nn.Conv2d(hidden_channels, num_fields, kernel_size=3, padding=1))
        self.network = nn.Sequential(*convolutions)
        for layer in self.network:
            if isinstance(layer, nn.Conv2d):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward_batch(self, batch: ObservationBatch) -> torch.Tensor:
        point_count = math.prod(self.logical_shape)
        if (
            batch.query_coords.shape[1] != point_count
            or batch.logical_shapes != (self.logical_shape,) * batch.query_coords.shape[0]
        ):
            raise ValueError("Voronoi-CNN requires complete queries on its native logical grid")
        query_indices = batch.metadata.get("query_indices")
        if query_indices is not None and torch.any(
            query_indices != torch.arange(point_count, device=batch.query_coords.device)
        ):
            raise ValueError("Voronoi-CNN requires native grid query order")
        if batch.metadata.get("protocol", {}).get("name") == "structured_block_mean":
            raise ValueError("Voronoi-CNN requires point observations, not block means")

        _, sensor_mask = rasterize_observations(batch, self.num_fields)
        nearest_values = self._voronoi_values(batch).reshape_as(sensor_mask)
        prediction = self.network(torch.cat((nearest_values, sensor_mask), dim=1))
        return prediction.flatten(start_dim=2).transpose(1, 2)

    def _voronoi_values(self, batch: ObservationBatch) -> torch.Tensor:
        sensor_values = batch.obs_values.squeeze(-1)
        valid_fields = batch.obs_field_ids[batch.obs_valid_mask].unique().tolist()
        fields = {
            field: batch.obs_valid_mask & (batch.obs_field_ids == field)
            for field in valid_fields
        }
        filled = sensor_values.new_zeros(
            batch.query_coords.shape[0], self.num_fields, batch.query_coords.shape[1]
        )
        # Bound pairwise workspace without changing the nearest-neighbor rule.
        for start in range(0, batch.query_coords.shape[1], 2048):
            queries = batch.query_coords[:, start : start + 2048]
            distances = torch.cdist(
                queries, batch.obs_coords, compute_mode="donot_use_mm_for_euclid_dist"
            )
            for field, eligible in fields.items():
                nearest = distances.masked_fill(~eligible[:, None, :], torch.inf).argmin(-1)
                values = sensor_values.gather(1, nearest)
                filled[:, field, start : start + queries.shape[1]] = values.masked_fill(
                    ~eligible.any(-1, keepdim=True), 0
                )
        return filled
