"""Final-clamp parity on the native grid and the fixed SSS support."""

from dataclasses import replace
from unittest.mock import patch

import pytest
import torch
from helpers.pointcloud import _small_core_config

from phycoflow_reconstruction.coherence import observation
from phycoflow_reconstruction.contracts import ObservationBatch
from phycoflow_reconstruction.models.flows.pointcloud.adapters.gl_rbf_cq_adapter import GLRbfCQ
from phycoflow_reconstruction.training.rollout import differentiable_reconstruction


def _batch(count, *, repeated=False):
    rng = torch.Generator().manual_seed(901)
    coords = torch.rand(2, 64, 2, generator=rng)
    query = torch.stack([torch.randperm(64, generator=rng)[:count].sort().values for _ in range(2)])
    points = torch.arange(2, 64, 4).repeat_interleave(3).repeat(2, 1)
    fields = torch.arange(3).repeat(2, 16)
    valid = torch.ones_like(points, dtype=torch.bool)
    valid[1, -4:] = False
    if repeated:
        points[:, 3] = points[:, 0]
    return ObservationBatch(
        obs_coords=coords.gather(1, points[..., None].expand(-1, -1, 2)),
        obs_values=torch.randn(2, 48, 1, generator=rng),
        obs_field_ids=fields,
        obs_valid_mask=valid,
        query_coords=coords.gather(1, query[..., None].expand(-1, -1, 2)),
        query_valid_mask=torch.ones_like(query, dtype=torch.bool),
        target_fields=None,
        sample_ids=("a", "b"),
        obs_indices=points,
        logical_shapes=((8, 8), (8, 8)),
        metadata={"query_indices": query},
    )


def _fast(batch):
    return replace(batch, metadata={**batch.metadata, "_spatial_fast_clamp": True})


@pytest.mark.parametrize("count", [16, 64])
@pytest.mark.parametrize("repeated", [False, True])
def test_spatial_clamp_matches_values_and_both_input_gradients(count, repeated):
    rng = torch.Generator().manual_seed(414)
    batch = _batch(count, repeated=repeated)
    batch.obs_values.requires_grad_(True)
    state = torch.randn(2, count, 3, generator=rng, requires_grad=True)
    cotangent = torch.randn(state.shape, generator=rng)

    def evaluate(inputs):
        value = observation.clamp_observations(state, inputs)
        return value, *torch.autograd.grad(value, (state, batch.obs_values), cotangent)

    expected = evaluate(batch)
    actual = evaluate(_fast(batch))
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert (actual[1] == 0).any() and (actual[1] != 0).any()


def test_spatial_clamp_is_opt_in_and_only_for_full_strength():
    batch = _batch(16)
    state = torch.ones(2, 16, 3)
    with patch.object(observation, "_indexed_final_clamp", wraps=observation._indexed_final_clamp) as fast:
        observation.clamp_observations(state, batch)
        observation.clamp_observations(state, _fast(batch), strength=0.25)
        fast.assert_not_called()


def test_gl_rbf_cq_checkpointed_rollout_uses_spatial_clamp_with_exact_parameter_gradients():
    config = _small_core_config(2)
    config.pop("model_name")
    config.pop("coord_dim")
    config.update(prior="rff", rff_features=16, rff_lengthscale=0.15)
    torch.manual_seed(87)
    model = GLRbfCQ(
        coordinate_dim=2,
        num_fields=3,
        logical_shape=(8, 8),
        rollout_checkpointing=True,
        rollout_context_cache="static_features",
        **config,
    ).eval()
    batch = _batch(16)

    def evaluate(inputs):
        value = differentiable_reconstruction(
            model,
            inputs,
            steps=2,
            solver="euler",
            generator=torch.Generator().manual_seed(123),
            observation_config={"mode": "endpoint_smooth", "final_clamp": True},
        )
        gradients = torch.autograd.grad(
            value.square().mean(), model.parameters(), allow_unused=True
        )
        return value, gradients

    expected = evaluate(batch)
    with patch.object(observation, "_indexed_final_clamp", wraps=observation._indexed_final_clamp) as fast:
        actual = evaluate(_fast(batch))
        fast.assert_called_once()
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
