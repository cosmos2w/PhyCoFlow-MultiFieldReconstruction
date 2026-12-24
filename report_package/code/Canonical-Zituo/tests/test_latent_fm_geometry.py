import hashlib
from dataclasses import replace

import pytest
import torch

from phycoflow_reconstruction.contracts import DataSpec, FieldSample
from phycoflow_reconstruction.data.observations import rasterize_observations, reshape_full_target
from phycoflow_reconstruction.data.sensor_protocols import SensorProtocol, build_observation_batch
from phycoflow_reconstruction.models import build_model
from phycoflow_reconstruction.training.rollout import differentiable_reconstruction


def _batch(shape):
    field_names = ("CH4", "CO", "T", "U_1", "p")
    y, x = torch.meshgrid(
        torch.linspace(0, 1, shape[0]), torch.linspace(0, 1, shape[1]), indexing="ij"
    )
    coords = torch.stack((x, y), -1).reshape(-1, 2)
    sample = FieldSample(
        values=torch.stack((x, y, x + 2 * y, x - y, x * y), -1).reshape(-1, 5),
        coordinates=coords,
        coordinates_raw=coords,
        time=torch.tensor(0.0),
        trajectory_id="combustion_grid",
        time_index=0,
        conditions=torch.empty(0),
        field_names=field_names,
        logical_shape=shape,
    )
    batch = build_observation_batch(
        [sample],
        SensorProtocol(field_counts={"T": 1}),
        manifest_indices={"combustion_grid:0": [[len(coords) - 1, 2]]},
    )
    return batch, DataSpec(field_names, ("1",) * 5, 2, shape, mesh_type="structured")


def _assert_module_gradient(module):
    gradients = [parameter.grad for parameter in module.parameters()]
    assert all(gradient is not None and torch.isfinite(gradient).all() for gradient in gradients)
    assert any(torch.count_nonzero(gradient) for gradient in gradients)


@pytest.mark.parametrize("shape", [(100, 403), (8, 10)])
@pytest.mark.parametrize("conditioning_mode", ["local_raster", "global_sensor_attention"])
def test_latent_fm_codec_and_target_free_conditioning(tmp_path, shape, conditioning_mode):
    batch, spec = _batch(shape)
    config = {"name": "latent_fm", "latent_channels": 4, "stage": 1}
    codec = build_model(config, spec)
    loss = codec.training_loss(batch)
    loss.total.backward()
    _assert_module_gradient(codec.autoencoder)

    decoded = codec.reconstruct_codec(batch).prediction
    torch.testing.assert_close((decoded - batch.target_fields).square().mean(), loss.total)
    if shape[1] % 2 == 0:
        target = reshape_full_target(batch)
        legacy = codec.autoencoder.decoder(codec.autoencoder.encoder(target))
        assert torch.equal(decoded, legacy.flatten(2).transpose(1, 2))

    checkpoint = tmp_path / "codec.pt"
    torch.save(
        {"model_name": "latent_fm", "model_config": config, "model": codec.state_dict()}, checkpoint
    )
    stage_two_config = dict(
        config, stage=2, stage1_checkpoint=str(checkpoint),
        stage1_checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
    )
    flow = build_model(dict(stage_two_config, conditioning_mode=conditioning_mode), spec)
    local_flow = build_model(stage_two_config, spec)
    if conditioning_mode == "local_raster":
        local_flow.load_state_dict(flow.state_dict(), strict=True)
        assert all(not key.startswith("global_condition.") for key in flow.state_dict())
    if shape == (8, 10):
        with pytest.raises(ValueError, match="Stage-1 checkpoint SHA-256 mismatch"):
            build_model(dict(stage_two_config, stage1_checkpoint_sha256="0" * 64), spec)
    flow.training_loss(batch).total.backward()
    _assert_module_gradient(flow.condition_encoder)
    _assert_module_gradient(flow.velocity)
    if conditioning_mode == "global_sensor_attention":
        _assert_module_gradient(flow.global_condition)
    assert all(parameter.grad is None for parameter in flow.autoencoder.parameters())

    with torch.no_grad():
        sparse = replace(batch, target_fields=None)
        encoder_inputs = []
        hook = flow.condition_encoder.register_forward_pre_hook(
            lambda _module, inputs: encoder_inputs.append(inputs[0])
        )
        result = flow.reconstruct(sparse, steps=2, generator=torch.Generator().manual_seed(17))
        hook.remove()
        prediction = result.prediction
        height, width = shape
        assert prediction.shape == (1, height * width, 5)
        assert torch.isfinite(prediction).all()
        assert prediction[0, -1, 2] == batch.obs_values[0, 0, 0]
        assert encoder_inputs[0][0, 2, -1, width - 1] == batch.obs_values[0, 0, 0]
        assert encoder_inputs[0][0, 7, -1, width - 1] == 1

        rollout = differentiable_reconstruction(
            flow, sparse, steps=2, solver="euler",
            generator=torch.Generator().manual_seed(17), observation_config={"mode": "none"},
        )
        assert torch.equal(prediction, rollout)
        if width % 2:
            assert encoder_inputs[0].shape[-1] == width + 1
            assert not torch.count_nonzero(encoder_inputs[0][..., -1])
        elif conditioning_mode == "local_raster":
            values, mask = rasterize_observations(sparse, spec.num_fields)
            condition = flow.condition_encoder(torch.cat((values, mask), 1))
            latent = torch.randn(
                (1, 4, height // 2, width // 2), generator=torch.Generator().manual_seed(17)
            )
            for step in range(2):
                latent = latent + flow.velocity(latent, condition, torch.tensor([step / 2])) / 2
            legacy = flow.autoencoder.decoder(latent) * (1 - mask) + values * mask
            assert torch.equal(prediction, legacy.flatten(2).transpose(1, 2))


def test_native_velocity_limit_preserves_in_band_rollout_and_gradients(tmp_path):
    batch, spec = _batch((8, 10))
    codec_config = {"name": "latent_fm", "latent_channels": 4, "stage": 1}
    codec = build_model(codec_config, spec)
    checkpoint = tmp_path / "codec.pt"
    torch.save(
        {"model_name": "latent_fm", "model_config": codec_config, "model": codec.state_dict()},
        checkpoint,
    )
    flow = build_model(dict(codec_config, stage=2, stage1_checkpoint=str(checkpoint)), spec)
    sparse = replace(batch, target_fields=None)
    parameters = tuple(parameter for parameter in flow.parameters() if parameter.requires_grad)

    def rollout(step_observer=None):
        return differentiable_reconstruction(
            flow, sparse, steps=8, solver="euler",
            generator=torch.Generator().manual_seed(17), observation_config={"mode": "native"},
            step_observer=step_observer,
        )

    baseline = rollout()
    baseline_grads = torch.autograd.grad(baseline.square().sum(), parameters)
    flow.native_velocity_limit = 12.0
    trace = []
    bounded = rollout(lambda step, state: trace.append((step, state.requires_grad, bool(state.isfinite().all()))))
    bounded_grads = torch.autograd.grad(bounded.square().sum(), parameters)
    assert torch.equal(baseline, bounded)
    assert trace == [(step, False, True) for step in range(9)]
    assert all(torch.equal(a, b) for a, b in zip(baseline_grads, bounded_grads))
    assert torch.equal(
        bounded,
        flow.reconstruct(sparse, steps=8, generator=torch.Generator().manual_seed(17)).prediction,
    )

    velocities = torch.tensor([-1e6, -18.0, -12.0, 0.0, 12.0, 18.0, 1e6], requires_grad=True)
    limited = flow._limit_native_velocity(velocities)
    assert torch.all(limited.abs() <= 24.0)
    assert torch.equal(limited, -limited.flip(0))
    assert torch.equal(limited[2:5], velocities[2:5])
    gradients, = torch.autograd.grad(limited.sum(), velocities)
    assert torch.equal(gradients[2:5], torch.ones(3))
    assert torch.all((gradients[[1, 5]] > 0) & (gradients[[1, 5]] < 1))

    # A large predicted drift exercises the same tail in the fresh-fit loss.
    hook = flow.velocity.register_forward_hook(lambda _module, _inputs, output: output + 30.0)
    try:
        torch.manual_seed(19)
        guarded_loss = flow.training_loss(batch).total
        flow.native_velocity_limit = None
        torch.manual_seed(19)
        original_loss = flow.training_loss(batch).total
    finally:
        hook.remove()
    assert 0 < guarded_loss < original_loss
    flow.zero_grad(set_to_none=True)
    guarded_loss.backward()
    _assert_module_gradient(flow.velocity)
    assert all(parameter.grad is None for parameter in flow.autoencoder.parameters())


def test_global_sensor_condition_uses_distant_observations_and_only_valid_tokens(tmp_path):
    torch.manual_seed(5)
    batch, spec = _batch((24, 96))
    config = {"name": "latent_fm", "latent_channels": 4, "stage": 1}
    codec = build_model(config, spec)
    checkpoint = tmp_path / "codec.pt"
    torch.save(
        {"model_name": "latent_fm", "model_config": config, "model": codec.state_dict()}, checkpoint
    )
    flow = build_model(
        dict(config, stage=2, stage1_checkpoint=str(checkpoint),
             conditioning_mode="global_sensor_attention"),
        spec,
    )
    points = torch.tensor([[2303, 1120]])
    ids = torch.tensor([[2, 2]])
    sparse = replace(
        batch, target_fields=None, obs_indices=points, obs_field_ids=ids,
        obs_coords=batch.query_coords[:, points[0]],
        obs_values=batch.target_fields[:, points[0], 2:3],
        obs_valid_mask=torch.ones_like(ids, dtype=torch.bool),
    )

    def encode(observations):
        values, mask = rasterize_observations(observations, spec.num_fields)
        return flow._encode_condition(observations, values, mask)

    original = encode(sparse)
    changed = encode(replace(sparse, obs_values=sparse.obs_values + torch.tensor([[[2.0], [0.0]]])))
    assert not torch.allclose(original[..., 0, 0], changed[..., 0, 0])
    padded = replace(
        sparse,
        obs_indices=torch.tensor([[1120, -1, 2303]]),
        obs_field_ids=torch.tensor([[2, -99, 2]]),
        obs_coords=torch.cat(
            (sparse.obs_coords[:, 1:], torch.full((1, 1, 2), float("nan")), sparse.obs_coords[:, :1]), 1
        ),
        obs_values=torch.cat(
            (sparse.obs_values[:, 1:], torch.full((1, 1, 1), float("nan")), sparse.obs_values[:, :1]), 1
        ),
        obs_valid_mask=torch.tensor([[True, False, True]]),
    )
    torch.testing.assert_close(original, encode(padded))
    empty = replace(padded, obs_valid_mask=torch.zeros_like(padded.obs_valid_mask))
    values, mask = rasterize_observations(empty, spec.num_fields)
    local = flow.condition_encoder(torch.cat((values, mask), 1))
    assert torch.equal(encode(empty), local)
