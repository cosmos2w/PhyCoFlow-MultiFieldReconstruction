"""Value, gradient, update, and recovery parity of shared rollout contexts."""

from copy import deepcopy
from dataclasses import replace

import pytest
import torch
from helpers.physical import model_config, post_config, sample

from phycoflow_reconstruction.contracts import DataSpec
from phycoflow_reconstruction.data.sensor_protocols import SensorProtocol, build_observation_batch
from phycoflow_reconstruction.models import build_model


@pytest.mark.parametrize("cache", ["condition", "geometry", "static_features"])
@pytest.mark.parametrize("checkpointed", [False, True])
def test_shared_rollout_values_gradients_updates_and_reload(cache, checkpointed):
    torch.manual_seed(216)
    field = sample()
    batch = build_observation_batch(
        [field],
        SensorProtocol(name="structured_block_mean", field_counts={"phi": 16, "vx": 4, "vy": 4}),
    )
    batch = replace(
        batch,
        **{
            key: getattr(batch, key).double()
            for key in ("obs_coords", "obs_values", "query_coords", "target_fields")
        },
    )
    config = model_config()
    config["rollout_checkpointing"] = checkpointed
    baseline = (
        build_model(config, DataSpec(field.field_names, ("dimensionless",) * 3, 3, (8, 8)))
        .double()
        .eval()
    )
    optimized = deepcopy(baseline)
    optimized.rollout_context_cache = cache
    optimizers = [torch.optim.Adam(m.parameters(), lr=1e-5) for m in (baseline, optimized)]
    for step in range(2):
        predictions, gradients = [], []
        for model, optimizer in zip((baseline, optimized), optimizers):
            optimizer.zero_grad(set_to_none=True)
            prediction = model.differentiable_reconstruct(
                batch, steps=3, generator=torch.Generator().manual_seed(234 + step)
            )
            (prediction - batch.target_fields).square().mean().backward()
            predictions.append(prediction.detach())
            gradients.append(
                [
                    p.grad.detach().clone() if p.grad is not None else None
                    for p in model.parameters()
                ]
            )
            optimizer.step()
        torch.testing.assert_close(*predictions, rtol=2e-5, atol=3e-6)
        for a, b in zip(*gradients):
            assert (a is None) == (b is None)
            if a is not None:
                torch.testing.assert_close(a, b, rtol=2e-4, atol=3e-6)
        for a, b in zip(baseline.parameters(), optimized.parameters()):
            torch.testing.assert_close(a, b, rtol=2e-5, atol=2e-7)
        # Simulate recovery: cached autograd state must not survive reconstruction.
        restored = deepcopy(optimized)
        restored.load_state_dict(optimized.state_dict())
        optimizer_state = deepcopy(optimizers[1].state_dict())
        optimizers[1] = torch.optim.Adam(restored.parameters(), lr=1e-5)
        optimizers[1].load_state_dict(optimizer_state)
        optimized = restored


@pytest.mark.parametrize("mode", ["endpoint", "endpoint_smooth"])
def test_zero_strength_rollout_applies_only_native_final_observation_clamp(mode):
    from phycoflow_reconstruction.training.rollout import differentiable_rf_rollout

    torch.manual_seed(217)
    field = sample()
    protocol = SensorProtocol(name="random_uniform", field_counts={"phi": 8, "vx": 6, "vy": 6})
    batch = replace(build_observation_batch([field], protocol), target_fields=None)
    settings = {
        "name": "pointcloud_ffm", "backbone": "gl_rbf_enh", "hidden_dim": 16,
        "latent_dim": 8, "num_latents": 4, "heads": 2, "latent_blocks": 1,
    }
    model = build_model(settings, DataSpec(field.field_names, ("dimensionless",) * 3, 3, (8, 8))).eval()
    with torch.no_grad():
        native = model.reconstruct(batch, steps=4, generator=torch.Generator().manual_seed(103)).prediction
        unclamped = differentiable_rf_rollout(
            model, batch, steps=4, solver="euler", generator=torch.Generator().manual_seed(103),
            observation_config={"mode": "none"},
        )
        endpoint = differentiable_rf_rollout(
            model, batch, steps=4, solver="euler", generator=torch.Generator().manual_seed(103),
            observation_config={"mode": mode, "strength": 0.0, "final_clamp": True},
        )
    assert not torch.equal(native, unclamped)
    assert torch.equal(endpoint, native)


def test_shared_rollout_rejects_training_dropout_mode():
    field = sample()
    model = build_model(
        {**model_config(), "rollout_context_cache": "condition"},
        DataSpec(field.field_names, ("dimensionless",) * 3, 3, (8, 8)),
    )
    batch = build_observation_batch(
        [field],
        SensorProtocol(name="structured_block_mean", field_counts={"phi": 16, "vx": 4, "vy": 4}),
    )
    with pytest.raises(ValueError, match="eval mode"):
        model.differentiable_reconstruct(batch, steps=2)


def test_rollout_execution_survives_source_inheritance(tmp_path):
    import yaml

    from phycoflow_reconstruction.cli import _load_case_config
    from phycoflow_reconstruction.config import validate_config

    source = tmp_path / "source"
    source.mkdir()
    config = post_config(tmp_path / "synthetic.h5", source)
    (source / "resolved_config.yaml").write_text(yaml.safe_dump(config))
    config["model"] = {"name": "gl_rbf_cq"}
    validate_config(config)
    path = tmp_path / "posttrain.yaml"
    path.write_text(yaml.safe_dump(config))
    resolved = _load_case_config(path, tmp_path, "fixture", [])
    assert (
        resolved["model"]["physical_field_transform"] == model_config()["physical_field_transform"]
    )
    assert resolved["optimization"]["rollout_execution"] == {
        "context_cache": "static_features",
        "checkpointing": True,
    }
    assert resolved["source"]["inherited_base_keys"] == ["dataset", "model", "observations"]


def test_inherited_source_allows_live_ema_evaluation_for_persistence(tmp_path):
    import yaml

    from phycoflow_reconstruction.cli import _load_case_config

    source = tmp_path / "source"
    source.mkdir()
    config = post_config(tmp_path / "synthetic.h5", source)
    config["model"]["model_ema_eval"] = True
    (source / "resolved_config.yaml").write_text(yaml.safe_dump(config))
    config["model"] = {"model_ema_eval": False}
    path = tmp_path / "posttrain.yaml"
    path.write_text(yaml.safe_dump(config))

    resolved = _load_case_config(path, tmp_path, "fixture", [])
    assert resolved["model"]["model_ema_eval"] is False
    assert resolved["model"]["name"] == "gl_rbf_cq"
    assert resolved["source"]["config_origins"]["model.model_ema_eval"] == "child_config"


@pytest.mark.parametrize("inherit", [False, True])
def test_rollout_execution_accepts_ordinary_cq(tmp_path, inherit):
    from phycoflow_reconstruction.config import validate_config

    config = post_config(tmp_path / "synthetic.h5", tmp_path / "source")
    config["inherit_base_config"] = inherit
    config["model"].pop("physical_field_transform")
    validate_config(config)


@pytest.mark.parametrize("cache", ["condition", "geometry", "static_features"])
@pytest.mark.parametrize("checkpointed", [False, True])
@pytest.mark.parametrize("mode", ["none", "hard", "endpoint_smooth"])
def test_ordinary_cq_rollout_context_parity(cache, checkpointed, mode):
    from phycoflow_reconstruction.training.rollout import differentiable_rf_rollout

    torch.manual_seed(216)
    field = sample()
    batch = build_observation_batch(
        [field], SensorProtocol(name="structured_block_mean", field_counts={"phi": 16, "vx": 4, "vy": 4})
    )
    # Duplicate sensor coordinates exercise tied nearest-neighbor choices.
    batch.obs_coords[:, 1] = batch.obs_coords[:, 0]
    config = model_config()
    config.pop("physical_field_transform")
    baseline = build_model(config, DataSpec(field.field_names, ("dimensionless",) * 3, 3, (8, 8))).eval()
    optimized = deepcopy(baseline)
    optimized.rollout_context_cache = cache
    baseline.rollout_checkpointing = optimized.rollout_checkpointing = checkpointed
    optimizers = [torch.optim.Adam(m.parameters(), lr=1e-5) for m in (baseline, optimized)]
    outcomes = []
    for model, optimizer in zip((baseline, optimized), optimizers):
        prediction = differentiable_rf_rollout(model, batch, steps=4, solver="euler", generator=torch.Generator().manual_seed(234), observation_config={"mode": mode})
        prediction.square().mean().backward()
        gradients = [None if p.grad is None else p.grad.detach().clone() for p in model.parameters()]
        optimizer.step()
        outcomes.append((prediction.detach(), gradients))
    torch.testing.assert_close(outcomes[0][0], outcomes[1][0], rtol=2e-5, atol=3e-6)
    for left, right in zip(outcomes[0][1], outcomes[1][1]):
        assert (left is None) == (right is None)
        if left is not None:
            torch.testing.assert_close(left, right, rtol=2e-4, atol=3e-6)
    for left, right in zip(baseline.parameters(), optimized.parameters()):
        torch.testing.assert_close(left, right, rtol=2e-5, atol=2e-7)


@pytest.mark.parametrize("cache", ["none", "static_features"])
def test_ordinary_cq_limits_euler_drift_before_observation_guidance(cache, monkeypatch):
    from phycoflow_reconstruction.training import rollout

    field = sample()
    batch = build_observation_batch(
        [field], SensorProtocol(name="random_uniform", field_counts={"phi": 8})
    )
    config = model_config()
    config.pop("physical_field_transform")
    config.update(rollout_velocity_limit=12.0, rollout_context_cache=cache, rollout_checkpointing=True)
    model = build_model(config, DataSpec(field.field_names, ("dimensionless",) * 3, 3, (8, 8))).eval()
    drift = torch.tensor([1.0, 36.0, -36.0], requires_grad=True)
    monkeypatch.setattr(model, "sample_source", lambda *args, **kwargs: torch.zeros_like(batch.target_fields))
    monkeypatch.setattr(model, "velocity", lambda _batch, state, _time: drift.expand_as(state))
    monkeypatch.setattr(
        model.model, "forward_query_chunk", lambda _time, state, *_args: drift.expand_as(state)
    )
    guidance = rollout.guide_endpoint_velocity
    received = []

    def capture(state, learned, *args, **kwargs):
        received.append(learned[0, 0].detach())
        return guidance(state, learned, *args, **kwargs)

    monkeypatch.setattr(rollout, "guide_endpoint_velocity", capture)
    prediction = rollout.differentiable_rf_rollout(
        model, batch, steps=8, solver="euler",
        generator=torch.Generator().manual_seed(234),
        observation_config={"mode": "endpoint_smooth"},
    )
    assert len(received) == 8
    for velocity in received:
        assert velocity[0] == 1.0 and 12.0 < velocity[1] < 24.0
        assert velocity[1] == -velocity[2]
    observed = prediction[0, batch.obs_indices[0], batch.obs_field_ids[0]]
    torch.testing.assert_close(observed, batch.obs_values[0, :, 0], rtol=0, atol=0)
    prediction.sum().backward()
    assert torch.isfinite(drift.grad).all() and (drift.grad.abs() > 0).all()
