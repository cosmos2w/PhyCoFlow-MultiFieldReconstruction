"""Coverage replay on a three-field problem with uneven point and condition blocks."""

from dataclasses import replace

import pytest
import torch
from helpers.physical import model_config, sample

from phycoflow_reconstruction.contracts import DataSpec
from phycoflow_reconstruction.data.sensor_protocols import SensorProtocol, build_observation_batch
from phycoflow_reconstruction.models import build_model
from phycoflow_reconstruction.models.flows.pointcloud.runtime.coverage_replay import CoverageReplay
from phycoflow_reconstruction.training.multitask import EndpointBoundary
from phycoflow_reconstruction.training.rollout import (
    configure_rollout_execution,
    differentiable_reconstruction,
)


@pytest.mark.parametrize("steps", [4, 8])
def test_coverage_replay_rows_and_calibration(steps):
    torch.manual_seed(47)
    reference = sample()
    samples = [
        replace(reference, time_index=i, values=reference.values + i * 0.1) for i in range(3)
    ]
    batch = build_observation_batch(
        samples,
        SensorProtocol(field_counts={"phi": 5, "vx": 4, "vy": 3}),
    )
    batch = replace(
        batch,
        obs_coords=batch.obs_coords.double(),
        obs_values=batch.obs_values.double(),
        query_coords=batch.query_coords.double(),
        target_fields=None,
    )
    fixture = model_config()
    del fixture["physical_field_transform"]
    fixture.update(
        prior="rff",
        rff_features=7,
        gather_mode="topk_rbf_glres",
        neighbor_backend="torch",
        cq_measurement_support_mode="rbf_value_coverage",
        cq_readout_mode="lowrank",
        cq_time_conditioning="sinusoidal_film",
        learnable_rbf_sigma=True,
        reconstruction_query_chunk_size=23,
        gather_query_chunk_size=16,
    )
    spec = DataSpec(reference.field_names, ("1",) * 3, 3, (8, 8))
    model = build_model(fixture, spec).double().eval()
    configure_rollout_execution(
        model,
        {
            "condition_chunk_size": 2,
            "context_cache": "static_features",
            "checkpointing": True,
        },
    )
    parameters = [p for p in model.parameters() if p.requires_grad]
    cfg = {
        "observation_consistency": {
            "mode": "endpoint_smooth",
            "strength": 1.0,
            "sigma": 0.05,
            "schedule_power": 2.0,
            "chunk_size": 32,
            "final_clamp": True,
        }
    }
    cfg["rollout"] = {"solver": "euler", "steps": steps}
    expected = []
    weights = []
    for seed in (87, 101):
        generator = torch.Generator().manual_seed(seed)
        weights.append(model.sample_rff_weights(batch.query_coords, generator=generator))
        generator.manual_seed(seed)
        expected.append(
            differentiable_reconstruction(
                model,
                batch,
                steps=steps,
                solver="euler",
                generator=generator,
                observation_config=cfg["observation_consistency"],
            )
        )
    cotangents = [tuple(torch.randn_like(x) for x in expected) for _ in range(5)]
    gradients = [
        torch.autograd.grad(
            expected, parameters, grad_outputs=row, retain_graph=True, allow_unused=True
        )
        for row in cotangents
    ]
    reference_rows = torch.stack(
        [
            torch.cat(
                [
                    (torch.zeros_like(p) if g is None else g).flatten()
                    for p, g in zip(parameters, row, strict=True)
                ]
            )
            for row in gradients
        ]
    )

    engine = CoverageReplay(model, batch, tuple(weights), cfg)
    actual = engine.predictions(model)
    for x, y in zip(actual, expected, strict=True):
        torch.testing.assert_close(x, y, rtol=1e-10, atol=1e-11)
    boundary = EndpointBoundary()
    boundary.parameter_rows = engine.parameter_rows
    leaves = [boundary.leaf(x) for x in actual]

    def linear(row, endpoints):
        return sum((x * v).sum() for x, v in zip(endpoints, row, strict=True))

    pending = {"shape": 0.0}
    boundary.defer_probe({"shape": linear(cotangents[-1], actual)}, pending, actual)
    family_rows, field = boundary.joint_selected_family_field_rows(
        [linear(row, leaves) for row in cotangents[:3]],
        parameters,
        field_loss=linear(cotangents[3], leaves),
    )
    torch.testing.assert_close(family_rows, reference_rows[:3], rtol=1e-10, atol=1e-11)
    torch.testing.assert_close(field, reference_rows[3], rtol=1e-10, atol=1e-11)
    torch.testing.assert_close(
        pending["shape"], reference_rows[4].norm().item(), rtol=1e-10, atol=1e-11
    )
    assert (
        model.prepare_paired_rollout(
            batch, cfg, generator=generator, draws=2, member_seed=None, boundary=boundary
        )
        is None
    )
