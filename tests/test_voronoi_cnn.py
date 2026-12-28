"""Voronoi input geometry and the shared base-training recovery path."""

import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch
import yaml

from phycoflow_reconstruction.config import load_config
from phycoflow_reconstruction.config.validate import validate_config
from phycoflow_reconstruction.contracts import DataSpec, ObservationBatch
from phycoflow_reconstruction.models import build_model
from phycoflow_reconstruction.training.run_store import load_project_checkpoint

CASE = Path(__file__).resolve().parents[1] / "cases" / "turbulent_combustion"
PROFILE = CASE / "configs/base/voronoi_cnn.yaml"
MLP_PROFILE = CASE / "configs/base/voronoi_cnn_mlp_embedding.yaml"


def test_voronoi_input_uses_only_valid_same_field_observations():
    x = torch.tensor([0.0, 0.25, 1.0])
    y = torch.tensor([0.0, 1.0])
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    coordinates = torch.stack((xx, yy), dim=-1).reshape(-1, 2).expand(2, -1, -1)
    indices = torch.tensor([[0, 2, 4], [2, 0, 4]])
    batch = ObservationBatch(
        obs_coords=coordinates.gather(1, indices[..., None].expand(-1, -1, 2)),
        obs_values=torch.tensor([[[2.0], [10.0], [-3.0]], [[7.0], [999.0], [999.0]]]),
        obs_field_ids=torch.tensor([[0, 0, 1], [0, 0, 1]]),
        obs_valid_mask=torch.tensor([[True, True, True], [True, False, False]]),
        query_coords=coordinates,
        query_valid_mask=torch.ones(2, 6, dtype=torch.bool),
        target_fields=None,
        sample_ids=("first", "second"),
        obs_indices=indices,
        logical_shapes=((2, 3), (2, 3)),
        metadata={"query_indices": torch.arange(6).expand(2, -1)},
    )
    spec = DataSpec(("temperature", "pressure"), ("1", "1"), 2, (2, 3), mesh_type="structured")
    model = build_model({"name": "voronoi_cnn"}, spec)
    inputs = []
    hook = model.network.register_forward_pre_hook(lambda _module, args: inputs.append(args[0]))
    assert model.reconstruct(batch).prediction.shape == (2, 6, 2)
    hook.remove()
    expected = torch.tensor(
        [
            [[2, 2, 10, 2, 2, 10], [-3] * 6, [1, 0, 1, 0, 0, 0], [0, 0, 0, 0, 1, 0]],
            [[7] * 6, [0] * 6, [0, 0, 1, 0, 0, 0], [0] * 6],
        ],
        dtype=torch.float32,
    )
    torch.testing.assert_close(inputs[0].flatten(start_dim=2), expected, rtol=0, atol=0)
    with pytest.raises(ValueError, match="native grid query order"):
        model.reconstruct(replace(batch, metadata={"query_indices": torch.arange(5, -1, -1)}))


def test_mlp_embedding_is_order_invariant_and_uses_geometry_and_field_identity():
    yy, xx = torch.meshgrid(torch.linspace(0, 1, 5), torch.linspace(0, 1, 19), indexing="ij")
    coords = torch.stack((xx, yy), dim=-1).reshape(1, -1, 2)
    indices = torch.tensor([[2, 48, 66, -1]])
    batch = ObservationBatch(
        obs_coords=coords[:, [2, 48, 66, 0]],
        obs_values=torch.tensor([[[1.0], [-2.0], [3.0], [float("nan")]]]),
        obs_field_ids=torch.tensor([[0, 0, 1, -1]]),
        obs_valid_mask=torch.tensor([[True, True, True, False]]),
        query_coords=coords,
        query_valid_mask=torch.ones(1, 95, dtype=torch.bool),
        target_fields=None,
        sample_ids=("example",),
        obs_indices=indices,
        logical_shapes=((5, 19),),
        metadata={"query_indices": torch.arange(95)[None]},
    )
    spec = DataSpec(("temperature", "pressure"), ("1", "1"), 2, (5, 19))
    config = {"name": "voronoi_cnn", "hidden_channels": 4, "layers": 1}
    torch.manual_seed(9)
    reference = build_model(config, spec)
    torch.manual_seed(9)
    model = build_model(
        {**config, "embedding": "mlp", "embedding_sensor_capacity": 3,
         "embedding_hidden_dim": 8},
        spec,
    )
    _assert_same(reference.network.state_dict(), model.network.state_dict())
    prediction = model.reconstruct(batch).prediction
    assert prediction.shape == (1, 95, 2) and torch.isfinite(prediction).all()
    order = [3, 2, 0, 1]
    reordered = replace(batch, **{
        key: getattr(batch, key)[:, order]
        for key in ("obs_coords", "obs_values", "obs_field_ids", "obs_valid_mask", "obs_indices")
    })
    torch.testing.assert_close(
        prediction, model.reconstruct(reordered).prediction, rtol=0, atol=0
    )
    moved = replace(batch, obs_coords=coords[:, [16, 48, 66, 0]],
                    obs_indices=torch.tensor([[16, 48, 66, -1]]))
    renamed = replace(batch, obs_field_ids=torch.tensor([[0, 1, 1, -1]]))
    assert not torch.allclose(prediction, model.reconstruct(moved).prediction)
    assert not torch.allclose(prediction, model.reconstruct(renamed).prediction)

    loss_batch = replace(batch, target_fields=torch.zeros_like(prediction))
    model.training_loss(loss_batch).total.backward()
    assert model.mlp_embedding.project[0].weight.grad.abs().sum() > 0
    with pytest.raises(ValueError, match="exceeded its sensor capacity"):
        model.reconstruct(replace(batch, obs_valid_mask=torch.ones_like(batch.obs_valid_mask)))


def test_mlp_profile_checks_capacity_and_keeps_baseline_observations():
    baseline = load_config(PROFILE)
    candidate = load_config(MLP_PROFILE)
    validate_config(candidate)
    for section in ("dataset", "observations", "optimization", "evaluation"):
        assert candidate[section] == baseline[section]
    candidate["observations"]["fields"]["T"] = {"count_min": 192, "count_max": 384}
    with pytest.raises(ValueError, match="below the maximum observation count 384"):
        validate_config(candidate)
    candidate["model"]["embedding_sensor_capacity"] = 384
    validate_config(candidate)
    candidate["model"]["embedding"] = "voronoi"
    with pytest.raises(ValueError, match="settings require embedding=mlp"):
        validate_config(candidate)


@pytest.mark.parametrize(
    ("section", "key", "value", "message"),
    [
        ("dataset", "grid_shape", [24], "two-dimensional"),
        ("observations", "protocol", "structured_block_mean", "point observations"),
        ("evaluation", "query_points", 10, "query_points: null"),
        ("model", "layers", 0, "positive integer"),
    ],
)
def test_profile_rejects_incompatible_model_inputs(section, key, value, message):
    config = load_config(PROFILE)
    config[section][key] = value
    with pytest.raises(ValueError, match=message):
        validate_config(config)


def _train(*args):
    result = subprocess.run(
        [sys.executable, str(CASE / "run.py"), "train-base", *map(str, args)],
        env=dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1"),
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return Path(result.stdout.strip().splitlines()[-1])


def _assert_same(left, right):
    if isinstance(left, torch.Tensor):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    elif isinstance(left, dict):
        assert list(left) == list(right)
        for key in left:
            _assert_same(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        for first, second in zip(left, right):
            _assert_same(first, second)
    else:
        assert left == right


@pytest.mark.parametrize("profile", [PROFILE, MLP_PROFILE], ids=["voronoi", "mlp"])
def test_voronoi_base_training_resumes_and_appends_in_a_fresh_process(tmp_path, profile):
    pytest.importorskip("matplotlib")
    dataset = tmp_path / "fields.h5"
    rows, columns = 5, 7
    yy, xx = np.meshgrid(np.arange(rows), np.arange(columns), indexing="ij")
    coordinates = np.stack((xx, yy, np.zeros_like(xx)), axis=-1).astype(np.float32)
    with h5py.File(dataset, "w") as handle:
        fields = np.random.default_rng(42).normal(size=(1, 20, rows, columns, 1, 5))
        handle.create_dataset("fields", data=fields.astype(np.float32))
        handle.create_dataset("coordinates", data=coordinates[..., None, :])
        handle.create_dataset("time", data=np.arange(20, dtype=np.float32))
        handle.create_dataset("conditions", data=np.zeros((1, 1), dtype=np.float32))

    config = load_config(profile)
    config["dataset"].update(path=str(dataset), grid_shape=[rows, columns], normalization="none")
    config["dataset"].pop("normalization_stats_path")
    config["observations"]["fields"] = {"T": {"count_min": 2, "count_max": 4}}
    config["model"].update(hidden_channels=4, layers=1)
    if config["model"].get("embedding") == "mlp":
        config["model"].update(embedding_sensor_capacity=4, embedding_hidden_dim=8)
    config["optimization"].update(epochs=2, batch_size=4)
    config["runtime"].update(device="cpu", num_workers=1, progress=False)
    config["evaluation"]["max_samples"] = 1
    config["output"]["experiment_name"] = str(tmp_path / "uninterrupted")
    config_path = tmp_path / "source.yaml"
    config_path.write_text(yaml.safe_dump(config))

    uninterrupted = _train("--config", config_path)
    resumed = _train(
        "--config", config_path, "--max-steps", 5,
        "--override", f"output.experiment_name={tmp_path / 'resumed'}",
    )
    _train("--config", resumed / "resolved_config.yaml", "--resume", resumed)
    full_state = load_project_checkpoint(uninterrupted / "checkpoints/last.pt")
    resumed_state = load_project_checkpoint(resumed / "checkpoints/last.pt")
    for key in ("model", "optimizer", "rng_state", "training_state", "training_monitor"):
        _assert_same(full_state[key], resumed_state[key])
    for name in ("history.jsonl", "recording_definitions.json"):
        assert (uninterrupted / "logs" / name).read_bytes() == (resumed / "logs" / name).read_bytes()
    definitions = json.loads((resumed / "logs/recording_definitions.json").read_text())
    assert definitions["loss_component_accumulation_order"] == ["data_mse"]
    rows = (resumed / "logs/history.jsonl").read_text().splitlines()
    assert [json.loads(row)["epoch"] for row in rows] == [1, 2]
    assert (resumed / "logs/loss_history.pdf").read_bytes().startswith(b"%PDF-")
    assert (resumed / "logs/loss_history.png").is_file()


def test_paired_voronoi_reuses_only_observations(monkeypatch):
    from types import SimpleNamespace

    from helpers.physical import sample

    from phycoflow_reconstruction.data.sensor_protocols import (
        SensorProtocol,
        build_observation_batch,
    )
    from phycoflow_reconstruction.training.fidelity_quadrature import paired_source_field_risks
    from phycoflow_reconstruction.training.post_training import _physical_endpoint_risk

    reference = sample()
    batch = build_observation_batch(
        [reference], SensorProtocol(field_counts={"phi": 5, "vx": 4, "vy": 3})
    )
    spec = DataSpec(reference.field_names, ("1",) * 3, 3, (8, 8))
    cfg = {"name": "voronoi_cnn", "layers": 1, "hidden_channels": 4}
    child, source = (build_model(cfg, spec).eval() for _ in range(2))
    expected = [model.forward_batch(batch) for model in (child, source)]
    params = tuple(child.parameters())
    ref_grad = torch.autograd.grad(expected[0].square().sum(), params)
    settings = {"observation_consistency": {"mode": "none"}}
    prepared = child.prepare_paired_rollout(batch, settings, draws=1)
    for model, target in zip((child, source), expected, strict=True):
        monkeypatch.setattr(model, "_voronoi_values", lambda _: pytest.fail("repeated input construction"))
        torch.testing.assert_close(prepared(model)[0], target, atol=0, rtol=0)
    grad = torch.autograd.grad(prepared(child)[0].square().sum(), params)
    torch.testing.assert_close(grad, ref_grad, atol=0, rtol=0)
    # The unchanged SOURCE must run its own network on the same spatial input.
    weights = torch.linspace(0.5, 1.5, 64)
    dataset = SimpleNamespace(physical_weights=weights)
    endpoint = {
        "members": (expected[0],), "prediction": expected[0], "target": batch.target_fields,
        "mask": batch.query_valid_mask, "measure": {"generated_weights": weights[None]},
        "paired_rollout": prepared,
    }
    risk = paired_source_field_risks(
        source, endpoint, dataset, settings, absolute_step=1, rollout_seed=47, device="cpu"
    )
    expected_risk = _physical_endpoint_risk(
        {**endpoint, "members": (expected[1],), "prediction": expected[1]}, dataset
    ).mean(0)
    torch.testing.assert_close(risk, expected_risk, atol=0, rtol=0)
    assert not risk.requires_grad
    learned = build_model({**cfg, "embedding": "mlp", "embedding_sensor_capacity": 16,
                           "embedding_hidden_dim": 8}, spec)
    assert learned.prepare_paired_rollout(batch, settings, draws=1) is None
