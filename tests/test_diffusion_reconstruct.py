"""Native-grid conditional diffusion, static wet support, and fresh-process recovery."""

import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch
import yaml

from phycoflow_reconstruction.cli import run_case_cli
from phycoflow_reconstruction.config import load_config, validate_config
from phycoflow_reconstruction.data.factory import open_field_dataset
from phycoflow_reconstruction.data.manifest import SensorManifest, build_batch_from_manifest
from phycoflow_reconstruction.data.training_batches import build_training_batch_source
from phycoflow_reconstruction.evaluation.checkpoint import evaluate_run
from phycoflow_reconstruction.evaluation.reconstruction_visualization import (
    render_reconstruction_payload,
)
from phycoflow_reconstruction.models import build_model
from phycoflow_reconstruction.training.run_store import load_project_checkpoint
from scripts.data.expand_compact_masked_grid import expand_masked_grid

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def coastal_grid(tmp_path):
    rows, cols = np.mgrid[:6, :9]
    coordinates = np.stack((cols + rows * 0.02, rows + cols * 0.02), axis=-1)
    valid = np.ones(rows.shape, dtype=bool)
    valid[1:3, 3:5] = False
    indices = np.argwhere(valid)[::-1]
    field_names = ["temperature", "salinity", "eastward", "northward"]
    times = np.arange(10)
    # The late frames have a disjoint value band so a held-out statistics leak is detectable.
    values = (
        np.arange(len(indices))[None, :, None]
        + np.arange(4)[None, None, :]
        + np.where(times[:, None, None] < 8, times[:, None, None], 10000)
    ).astype(np.float32)
    compact = tmp_path / "compact.h5"
    with h5py.File(compact, "w") as handle:
        handle["fields"] = values[None, :, :, None, None, :]
        handle["conditions"] = np.empty((1, 0), dtype=np.float32)
        handle["time"] = times
        handle["trajectory_id"] = [b"coastal_window"]
        handle["coordinates"] = coordinates[valid][::-1]
        handle["bbox_static_mask"] = valid
        handle["native_grid_indices"] = indices
    expanded = tmp_path / "native.h5"
    expand_masked_grid(compact, expanded, coordinates, area=np.ones(rows.shape))

    config = load_config(ROOT / "configs/defaults/diffusion_reconstruct_base.yaml")
    config.update(
        case="coastal_slice",
        dataset={
            "path": str(expanded),
            "field_names": field_names,
            "normalization": "mean_std",
            "grid_shape": [6, 9],
            "coordinate_dim": 2,
            "physical_measure": {
                "provider": "structured_domain",
                "placement": "cell",
                "units": "m",
                "metric": "euclidean",
                "crs": "synthetic planar",
                "colocated": True,
            },
        },
        observations={
            "protocol": "random_uniform",
            "seed": 41,
            "fields": {"temperature": {"count_min": 2, "count_max": 4}, "eastward": {"count": 3}},
        },
    )
    config["model"].update(
        block_out_channels=[8, 16],
        layers_per_block=1,
        cross_attention_levels=[1],
        attention_heads=2,
        norm_groups=4,
        condition_width=16,
        condition_layers=1,
        patch_size=4,
        train_microbatch_size=1,
        precision="fp32",
    )
    config["optimization"].update(epochs=2, batch_size=4)
    config["runtime"].update(device="cpu", progress=False, num_workers=0)
    config["evaluation"].update(max_samples=1, generation_steps=2)
    config["evaluation"]["preview"]["generation_steps"] = 2
    config["evaluation"]["reconstruction_panel"]["generation_steps"] = 2
    config["checkpointing"] = {
        "enabled": True,
        "every_epochs": 1,
        "epochs": [1, 2],
        "panel_milestones_only": True,
        "selection_metric": "reconstruction_mse",
    }
    config["benchmark_telemetry"]["enabled"] = False
    return config, valid, indices, values


def test_compact_export_and_masked_native_batch(coastal_grid, tmp_path, monkeypatch, capsys):
    config, valid, indices, values = coastal_grid
    validate_config(config)
    config_path = tmp_path / "coastal.yaml"
    config_path.write_text(yaml.safe_dump(config))
    monkeypatch.setattr(sys, "argv", ["run.py", "validate", "--config", str(config_path)])
    assert run_case_cli("coastal_slice", tmp_path) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["native_grid"] == {"shape": [6, 9], "valid_sites": int(valid.sum())}
    with h5py.File(config["dataset"]["path"], "r") as handle:
        raster = handle["fields"][0, 0, :, :, 0]
        np.testing.assert_array_equal(raster[indices[:, 0], indices[:, 1]], values[0])
        np.testing.assert_array_equal(handle["sss_geometry/valid"][:], valid)
        np.testing.assert_allclose(handle["statistics/train_mean"][:], values[:8].mean(axis=(0, 1)))
        np.testing.assert_allclose(handle["statistics/train_std"][:], values[:8].std(axis=(0, 1)))
    dataset = open_field_dataset(config["dataset"])
    loader = build_training_batch_source(
        dataset,
        [[0, 1, 2]],
        config,
        query_points=None,
        device=torch.device("cpu"),
        start_step=0,
    )
    try:
        batch = next(iter(loader))
        assert batch.logical_shapes == ((6, 9),) * 3
        assert torch.equal(batch.query_valid_mask[0], torch.from_numpy(valid.reshape(-1)))
        assert batch.query_valid_mask.gather(1, batch.obs_indices.clamp_min(0))[
            batch.obs_valid_mask
        ].all()
        assert set(batch.obs_field_ids[batch.obs_valid_mask].tolist()) == {0, 2}
        assert (batch.target_fields[~batch.query_valid_mask] == 0).all()
    finally:
        loader.close()
        dataset.close()


def test_loss_and_sampler_use_only_valid_native_support(coastal_grid):
    pytest.importorskip("diffusers")
    pytest.importorskip("transformers")
    config, _, _, _ = coastal_grid
    dataset = open_field_dataset(config["dataset"])
    loader = build_training_batch_source(
        dataset,
        [[0, 1, 2]],
        config,
        query_points=None,
        device=torch.device("cpu"),
        start_step=0,
    )
    try:
        batch = next(iter(loader))
        model = build_model(config["model"], dataset.data_spec)
    finally:
        loader.close()
        dataset.close()
    sentinel = replace(
        batch,
        target_fields=batch.target_fields.masked_fill(
            ~batch.query_valid_mask[..., None], torch.nan
        ),
    )
    torch.manual_seed(10)
    full_loss = model.training_loss(batch).total
    full_loss.backward()
    gradients = [param.grad.clone() for param in model.parameters()]
    model.zero_grad(set_to_none=True)
    torch.manual_seed(10)
    microbatch_loss = model.training_backward(sentinel).total
    torch.testing.assert_close(full_loss, microbatch_loss)
    for param, expected in zip(model.parameters(), gradients, strict=True):
        torch.testing.assert_close(param.grad, expected, rtol=1e-4, atol=2e-6)

    model.eval()
    prediction = model.reconstruct(
        replace(batch, target_fields=None), generator=torch.Generator().manual_seed(45), steps=3
    )
    repeated = model.reconstruct(sentinel, generator=torch.Generator().manual_seed(45), steps=3)
    other = model.reconstruct(sentinel, generator=torch.Generator().manual_seed(46), steps=3)
    assert torch.isfinite(prediction.prediction).all()
    torch.testing.assert_close(prediction.prediction, repeated.prediction, rtol=0, atol=0)
    assert not torch.equal(prediction.prediction, other.prediction)
    assert (prediction.prediction[~batch.query_valid_mask] == 0).all()
    sample, position = batch.obs_valid_mask.nonzero(as_tuple=True)
    torch.testing.assert_close(
        prediction.prediction[
            sample, batch.obs_indices[sample, position], batch.obs_field_ids[sample, position]
        ],
        batch.obs_values[sample, position, 0],
        rtol=0,
        atol=0,
    )
    grad_prediction = model.differentiable_reconstruct(
        replace(batch, target_fields=None),
        generator=torch.Generator().manual_seed(45),
        steps=3,
    )
    assert grad_prediction.requires_grad
    grad_prediction[:, :, 1].square().mean().backward()
    assert all(torch.isfinite(param.grad).all() for param in model.parameters())


def test_fresh_process_resume_keeps_optimizer_rng_ema_and_history(tmp_path, coastal_grid):
    pytest.importorskip("diffusers")
    pytest.importorskip("transformers")
    config, valid, _, _ = coastal_grid
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    worker = """
import sys
from pathlib import Path

import torch

from phycoflow_reconstruction.cli import run_case_cli

torch.set_num_threads(1)
mode, config_path, root = sys.argv[1:]
root = Path(root)
sys.argv = ['run.py', 'train-base', '--config', config_path]
if mode == 'partial':
    sys.argv += ['--max-steps', '1']
if mode == 'resume':
    resume = next((root / 'runs').glob('*/*'))
    sys.argv = ['run.py', 'train-base', '--config', str(resume / 'resolved_config.yaml'),
                '--resume', str(resume)]
raise SystemExit(run_case_cli('coastal_slice', root))
"""
    for job, stage in (("full", "full"), ("recovered", "partial"), ("recovered", "resume")):
        subprocess.run(
            [sys.executable, "-c", worker, stage, str(path), str(tmp_path / job)], check=True
        )
    full, resumed = (next((tmp_path / job / "runs").glob("*/*")) for job in ("full", "recovered"))
    def history(run_dir):
        return [json.loads(line) for line in (run_dir / "logs/history.jsonl").read_text().splitlines()]

    assert history(full) == history(resumed)
    for run_dir in (full, resumed):
        assert (run_dir / "checkpoints/best.pt").is_file()
        assert list((run_dir / "logs").glob("*.png"))
        assert list((run_dir / "logs").glob("*.pdf"))
        preview = run_dir / "evaluation/training_preview"
        with np.load(preview / "latest_reconstruction.npz") as payload:
            np.testing.assert_array_equal(payload["query_valid_mask"], valid.ravel())
            prediction = payload["prediction_physical"][valid.ravel()]
            target = payload["target_physical"][valid.ravel()]
        report = json.loads((preview / "latest_metrics.json").read_text())
        assert report["metrics"]["mse_physical"] == pytest.approx(np.square(prediction - target).mean())
    assert json.loads((full / "logs/recording_definitions.json").read_text()) == json.loads(
        (resumed / "logs/recording_definitions.json").read_text()
    )
    before = load_project_checkpoint(full / "checkpoints/last.pt")
    after = load_project_checkpoint(resumed / "checkpoints/last.pt")
    assert before["global_step"] == after["global_step"] == 4
    for key in ("model", "optimizer", "rng_state"):
        torch.testing.assert_close(before[key], after[key], rtol=0, atol=0)
    assert before["training_monitor"] == after["training_monitor"]
    ema_before = before["training_aux_state"]["model_ema"]
    ema_after = after["training_aux_state"]["model_ema"]
    assert ema_before.keys() == ema_after.keys()
    assert {key: ema_before[key] for key in ema_before if key != "shadow"} == {
        key: ema_after[key] for key in ema_after if key != "shadow"
    }
    torch.testing.assert_close(ema_before["shadow"], ema_after["shadow"], rtol=0, atol=0)

    manifest_path = resumed / "evaluation/reconstruction_panel/sensor_manifests/frame_000000.json"
    manifest = SensorManifest.load(manifest_path)
    sample_id, query_indices = next(iter(manifest.query_indices.items()))
    dataset = open_field_dataset(config["dataset"], split="validation")
    try:
        with pytest.raises(ValueError, match="does not cover the valid native grid"):
            build_batch_from_manifest(
                [dataset[0]],
                replace(manifest, query_indices={sample_id: query_indices[1:]}),
                dataset.path,
                native_grid=True,
            )
    finally:
        dataset.close()
    report_path = evaluate_run(resumed, case_dir=tmp_path, sensor_manifest=manifest_path)
    report = json.loads(report_path.read_text())
    assert report["compute"]["query_points_per_sample"] == int(valid.sum())
    assert report["observed_entry_mse_normalized"] == 0.0
    payload_path = report_path.parent / "reconstruction.npz"
    with np.load(payload_path) as payload:
        np.testing.assert_array_equal(payload["query_valid_mask"][0], valid.ravel())
        prediction = payload["prediction_physical"][0, valid.ravel()]
        target = payload["target_physical"][0, valid.ravel()]
    assert report["mse_physical"] == pytest.approx(np.square(prediction - target).mean())
    assert render_reconstruction_payload(payload_path, tmp_path / "coastal.pdf", dpi=72).is_file()
