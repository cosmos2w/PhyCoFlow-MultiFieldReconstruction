"""Full-grid CNN with Voronoi or learned sparse-observation embeddings."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from ...contracts import ModelCapabilities, ObservationBatch
from ...data.observations import rasterize_observations
from ..base import BaseReconstructionModel


class _MLPGridEmbedding(nn.Module):
    """Project a canonically packed observation set to a coarse feature grid."""

    def __init__(
        self,
        num_fields: int,
        logical_shape: tuple[int, ...],
        coordinate_dim: int,
        sensor_capacity: int,
        hidden_dim: int,
    ) -> None:
        super().__init__()
        self.num_fields = num_fields
        self.logical_shape = logical_shape
        self.point_count = math.prod(logical_shape)
        self.coordinate_dim = coordinate_dim
        self.sensor_capacity = sensor_capacity
        self.coarse_shape = tuple(math.ceil(size / 16) for size in logical_shape)
        features_per_sensor = 1 + coordinate_dim + num_fields + 1
        self.project = nn.Sequential(
            nn.Linear(sensor_capacity * features_per_sensor, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 2 * hidden_dim),
            nn.GELU(),
            nn.Linear(2 * hidden_dim, math.prod(self.coarse_shape)),
        )
        self.lift = nn.Conv2d(1, 2 * num_fields, kernel_size=1)

    def forward(self, batch: ObservationBatch) -> torch.Tensor:
        if batch.obs_indices is None:
            raise ValueError("Voronoi-CNN MLP embedding requires observation point indices")
        if batch.obs_coords.shape[-1] != self.coordinate_dim:
            raise ValueError("Voronoi-CNN MLP embedding received the wrong coordinate dimension")
        valid = batch.obs_valid_mask
        if torch.any(valid.sum(dim=1) > self.sensor_capacity):
            raise ValueError("Voronoi-CNN MLP embedding exceeded its sensor capacity")
        fields = batch.obs_field_ids.long()
        indices = batch.obs_indices.long()
        invalid_field = (fields < 0) | (fields >= self.num_fields)
        invalid_point = (indices < 0) | (indices >= self.point_count)
        if torch.any(valid & (invalid_field | invalid_point)):
            raise ValueError("Voronoi-CNN MLP embedding received an invalid field or point index")
        # Sort real observations before padding, then by field and native point.
        order_key = fields * self.point_count + indices
        order_key = order_key.masked_fill(~valid, self.num_fields * self.point_count)
        order = order_key.argsort(dim=1, stable=True)[:, :self.sensor_capacity]
        present = valid.gather(1, order)
        values = batch.obs_values.gather(1, order.unsqueeze(-1))
        coords = batch.obs_coords.gather(
            1, order.unsqueeze(-1).expand(-1, -1, self.coordinate_dim)
        )
        field_ids = fields.gather(1, order).masked_fill(~present, 0)
        field_codes = F.one_hot(field_ids, self.num_fields).to(values.dtype)
        features = torch.cat((values, coords, field_codes, present.unsqueeze(-1)), dim=-1)
        features = features.masked_fill(~present.unsqueeze(-1), 0)
        features = F.pad(features, (0, 0, 0, self.sensor_capacity - order.shape[1]))
        coarse = self.project(features.flatten(1)).reshape(-1, 1, *self.coarse_shape)
        return F.interpolate(
            self.lift(coarse), size=self.logical_shape, mode="bilinear", align_corners=False
        )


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
        coordinate_dim: int = 2,
        embedding: str = "voronoi",
        embedding_sensor_capacity: int | None = None,
        embedding_hidden_dim: int | None = None,
    ) -> None:
        super().__init__()
        if len(logical_shape) != 2:
            raise ValueError("Voronoi-CNN requires a two-dimensional logical grid")
        for name, value in (("hidden_channels", hidden_channels), ("layers", layers)):
            if type(value) is not int or value < 1:
                raise ValueError(f"Voronoi-CNN {name} must be a positive integer")
        if embedding not in ("voronoi", "mlp"):
            raise ValueError("Voronoi-CNN embedding must be voronoi or mlp")
        if embedding == "voronoi" and (
            embedding_sensor_capacity is not None or embedding_hidden_dim is not None
        ):
            raise ValueError("Voronoi-CNN embedding settings require embedding=mlp")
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
        self.mlp_embedding = None
        if embedding == "mlp":
            if type(embedding_sensor_capacity) is not int or embedding_sensor_capacity < 1:
                raise ValueError("Voronoi-CNN MLP embedding requires a positive sensor capacity")
            width = 128 if embedding_hidden_dim is None else embedding_hidden_dim
            if type(width) is not int or width < 1:
                raise ValueError("Voronoi-CNN embedding_hidden_dim must be a positive integer")
            self.mlp_embedding = _MLPGridEmbedding(
                num_fields, logical_shape, coordinate_dim, embedding_sensor_capacity, width
            )

    def forward_batch(self, batch: ObservationBatch) -> torch.Tensor:
        return self._predict(self._features(batch))

    def prepare_paired_rollout(self, batch, config, *, draws, **kwargs):
        """Only the parameter-free Voronoi raster is shared within this action."""
        if self.mlp_embedding is not None or draws != 1 or config["observation_consistency"]["mode"] != "none":
            return None
        features = self._features(batch)

        def predict(model):
            return (model._predict(features),)

        return predict

    def _features(self, batch: ObservationBatch) -> torch.Tensor:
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

        if self.mlp_embedding is None:
            _, sensor_mask = rasterize_observations(batch, self.num_fields)
            nearest_values = self._voronoi_values(batch).reshape_as(sensor_mask)
            features = torch.cat((nearest_values, sensor_mask), dim=1)
        else:
            features = self.mlp_embedding(batch)
        return features

    def _predict(self, features):
        prediction = self.network(features)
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
