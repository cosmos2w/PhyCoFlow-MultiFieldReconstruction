"""Check member, observation and gradient parity for opt-in rollout execution."""

from dataclasses import replace

import pytest
import torch
from helpers.physical import model_config, sample

from phycoflow_reconstruction.contracts import DataSpec
from phycoflow_reconstruction.data.sensor_protocols import SensorProtocol, build_observation_batch
from phycoflow_reconstruction.models import build_model
from phycoflow_reconstruction.training.multitask import EndpointBoundary
from phycoflow_reconstruction.training.rollout import (
    configure_rollout_execution,
    differentiable_reconstruction,
)


def _conditions(dtype=torch.float32):
    field = sample()
    samples = [
        replace(field, values=field.values + 0.2 * row, time_index=row)
        for row in range(3)
    ]
    batch = build_observation_batch(
        samples, SensorProtocol(field_counts={"phi": 5, "vx": 4, "vy": 3}),
    )
    batch = replace(
        batch,
        **{
            name: getattr(batch, name).to(dtype=dtype)
            for name in ("obs_coords", "obs_values", "query_coords", "target_fields")
        },
    )
    return batch, DataSpec(field.field_names, ("1",) * 3, 3, (8, 8))


def _cq(spec, prior):
    config = model_config()
    del config["physical_field_transform"]
    config.update(prior=prior, rff_features=7, rollout_context_cache="static_features")
    return build_model(config, spec).double().eval()


@pytest.mark.parametrize("solver,mode", [("euler", "hard"), ("heun", "endpoint_smooth")])
def test_condition_chunks_preserve_draws_observations_and_factored_rows(solver, mode):
    batch, spec = _conditions(torch.float64)
    reference = batch.target_fields
    batch = replace(batch, target_fields=None)
    model = _cq(spec, prior="rff")
    parameters = list(model.parameters())
    global_rng = torch.get_rng_state()

    def run():
        endpoints = []
        generator_states, traces = [], []
        boundary = EndpointBoundary()
        for draw, seed in enumerate((208, 9041)):
            generator = torch.Generator().manual_seed(seed)
            if draw == 0:
                torch.randperm(47, generator=generator)  # Query selection precedes the first draw.
            trace = []
            endpoint = differentiable_reconstruction(
                model, batch, steps=2, solver=solver, generator=generator,
                observation_config={"mode": mode, "strength": 0.4, "final_clamp": True},
                step_observer=lambda step, state, trace=trace: trace.append((step, state)),
            )
            generator_states.append((generator, generator.get_state()))
            traces.append(trace)
            endpoints.append(endpoint)
        gradients = None
        if torch.is_grad_enabled():
            first, second = (boundary.leaf(endpoint) for endpoint in endpoints)
            dense = ((first - reference) * (second - reference)).mean()
            selected = first[:, ::5].square().mean() + second[:, ::5].mean()
            gradients = boundary.rows([dense, selected], parameters, chunk_size=1)
            batched = boundary.rows([dense, selected], parameters, chunk_size=2)
            torch.testing.assert_close(batched, gradients, rtol=1e-7, atol=1e-8)
        for generator, state in generator_states:
            assert torch.equal(generator.get_state(), state)
        return endpoints, traces, [state for _, state in generator_states], gradients

    baseline, baseline_traces, baseline_states, baseline_grads = run()
    configure_rollout_execution(model, {"condition_chunk_size": 2, "checkpointing": True})
    chunked, traces, states, gradients = run()
    with torch.no_grad():
        for_preflight, preflight_traces, preflight_states, _ = run()

    assert not torch.equal(*chunked)
    assert torch.equal(torch.get_rng_state(), global_rng)
    assert all(torch.equal(a, b) for a, b in zip(states, baseline_states, strict=True))
    assert all(torch.equal(a, b) for a, b in zip(states, preflight_states, strict=True))
    for wanted, actual in zip(baseline, chunked, strict=True):
        torch.testing.assert_close(actual, wanted, rtol=1e-8, atol=1e-9)
        rows, sensors = torch.where(batch.obs_valid_mask)
        assert torch.equal(
            actual[rows, batch.obs_indices[rows, sensors], batch.obs_field_ids[rows, sensors]],
            batch.obs_values[rows, sensors, 0],
        )
    for wanted, actual in zip(baseline, for_preflight, strict=True):
        torch.testing.assert_close(actual, wanted, rtol=1e-8, atol=1e-9)
    for monitored in (traces, preflight_traces):
        for wanted, actual in zip(baseline_traces, monitored, strict=True):
            assert [step for step, _ in actual] == [0, 1, 2]
            assert all(not state.requires_grad for _, state in actual)
            for (_, expected_state), (_, state) in zip(wanted, actual, strict=True):
                torch.testing.assert_close(state, expected_state, rtol=1e-8, atol=1e-9)
    assert torch.all(gradients.abs().amax(dim=1) > 0)
    torch.testing.assert_close(gradients, baseline_grads, rtol=1e-7, atol=1e-8)


def test_condition_chunking_rejects_unsupported_prior_and_rollout_modes():
    batch, spec = _conditions(torch.float64)
    with pytest.raises(ValueError, match="RFF prior"):
        configure_rollout_execution(_cq(spec, prior="iid"), {"condition_chunk_size": 2})
    model = _cq(spec, prior="rff")
    with pytest.raises(ValueError, match="positive integer"):
        configure_rollout_execution(model, {"condition_chunk_size": True})
    configure_rollout_execution(model, {"condition_chunk_size": 2})

    def run(observation_config):
        return differentiable_reconstruction(
            model, batch, steps=2, solver="euler", generator=torch.Generator().manual_seed(17),
            observation_config=observation_config,
        )

    with pytest.raises(ValueError, match="pointwise final clamp"):
        run({"mode": "endpoint_smooth", "final_clamp": False})
    model.train()
    with pytest.raises(ValueError, match="eval mode"):
        run({"mode": "hard", "final_clamp": True})


def test_latent_velocity_checkpoint_recomputes_without_changing_rollout(tmp_path):
    batch, spec = _conditions()
    reference = batch.target_fields
    batch = replace(batch, target_fields=None)
    codec_config = {"name": "latent_fm", "latent_channels": 4, "stage": 1}
    codec = build_model(codec_config, spec)
    checkpoint = tmp_path / "codec.pt"
    torch.save(
        {"model_name": "latent_fm", "model_config": codec_config, "model": codec.state_dict()},
        checkpoint,
    )
    model = build_model(dict(codec_config, stage=2, stage1_checkpoint=str(checkpoint)), spec)
    model.eval()
    parameters = tuple(parameter for parameter in model.parameters() if parameter.requires_grad)
    velocity_calls = []
    hook = model.velocity.register_forward_pre_hook(lambda *_: velocity_calls.append(1))

    def run():
        trace = []
        generator = torch.Generator().manual_seed(514)
        values = differentiable_reconstruction(
            model, batch, steps=3, solver="euler", generator=generator,
            observation_config={"mode": "native"},
            step_observer=lambda step, state, trace=trace: trace.append((step, state)),
        )
        gradients = torch.autograd.grad((values - reference).square().mean(), parameters)
        assert [step for step, _ in trace] == [0, 1, 2, 3]
        return values, trace, gradients, generator.get_state()

    try:
        expected, expected_trace, expected_grads, expected_state = run()
        assert len(velocity_calls) == 3
        configure_rollout_execution(model, {"checkpointing": True})
        actual, trace, gradients, generator_state = run()
        assert len(velocity_calls) == 9
    finally:
        hook.remove()

    assert torch.equal(expected, actual)
    assert torch.equal(expected_state, generator_state)
    assert all(torch.equal(a, b) for (_, a), (_, b) in zip(expected_trace, trace, strict=True))
    assert all(torch.equal(a, b) for a, b in zip(expected_grads, gradients, strict=True))
