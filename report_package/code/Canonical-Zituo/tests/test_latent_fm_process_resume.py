"""Exercise native combustion LatentFM appends after a fresh-process resume."""

import json
import os
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import torch
import yaml

from phycoflow_reconstruction.config import load_config
from phycoflow_reconstruction.training.run_store import file_sha256, load_project_checkpoint

CASE = Path(__file__).resolve().parents[1] / "cases" / "turbulent_combustion"


def _write_h5(path):
    rows, columns = 17, 19
    yy, xx = np.meshgrid(np.arange(rows), np.arange(columns), indexing="ij")
    coordinates = np.stack((xx, yy, np.zeros_like(xx)), axis=-1).astype(np.float32)
    with h5py.File(path, "w") as handle:
        fields = np.random.default_rng(42).normal(size=(1, 10, rows, columns, 1, 5))
        handle.create_dataset("fields", data=fields.astype(np.float32))
        handle.create_dataset("coordinates", data=coordinates[..., None, :])
        handle.create_dataset("time", data=np.arange(10, dtype=np.float32))
        handle.create_dataset("conditions", data=np.zeros((1, 1), dtype=np.float32))


def _call(script, *args):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    result = subprocess.run(
        [sys.executable, str(CASE / script), *map(str, args)],
        env=env, capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return Path(result.stdout.strip().splitlines()[-1])


def _same(left, right):
    if isinstance(left, torch.Tensor):
        assert torch.equal(left, right)
    elif isinstance(left, dict):
        assert list(left) == list(right)
        for key, value in left.items():
            _same(value, right[key])
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            _same(a, b)
    else:
        assert left == right


def test_native_latent_fm_fresh_process_resume_and_assessment(tmp_path):
    dataset_path = tmp_path / "fields.h5"
    _write_h5(dataset_path)
    config = load_config(CASE / "configs/base/latent_fm_stage0.yaml")
    config["dataset"].update(path=str(dataset_path), grid_shape=[17, 19], normalization="none")
    config["dataset"].pop("normalization_stats_path")
    config["observations"]["fields"] = {"T": {"count": 4}}
    config["runtime"].update(device="cpu", progress=False)
    config["optimization"].update(epochs=1, batch_size=2)
    config["evaluation"]["max_samples"] = 1
    config["checkpointing"]["epochs"] = [1]
    config["output"]["experiment_name"] = str(tmp_path / "codec")
    stage0_config = tmp_path / "stage0.yaml"
    stage0_config.write_text(yaml.safe_dump(config))
    codec = _call("run.py", "train-base", "--config", stage0_config)
    codec_checkpoint = codec / "checkpoints/epoch_001.pt"
    codec_report = _call("evaluate_latent_fm.py", "--run", codec, "--checkpoint", "epoch_001", "--device", "cpu")
    codec_result = json.loads(codec_report.read_text())
    assert codec_result["measurement"] == "dense_codec_distortion"
    assert codec_result["checkpoint_sha256"] == file_sha256(codec_checkpoint)
    codec_report_hash = file_sha256(codec_report)
    _call(
        "evaluate_latent_fm.py", "--run", codec, "--checkpoint", "epoch_001",
        "--device", "cpu", "--preview",
    )
    assert file_sha256(codec_report) == codec_report_hash
    codec_preview = codec / "evaluation/training_preview"
    preview_metrics = json.loads((codec_preview / "latest_metrics.json").read_text())
    assert preview_metrics["measurement"] == "dense_codec_distortion"
    assert preview_metrics["checkpoint_sha256"] == codec_result["checkpoint_sha256"]
    assert preview_metrics["sample_id"] == codec_result["sample_ids"][0]
    assert (codec / preview_metrics["figures"]["pdf"]).is_file()
    with np.load(codec / preview_metrics["payload"], allow_pickle=False) as payload:
        assert payload["prediction_physical"].shape == (17 * 19, 5)
        assert not payload["obs_valid_mask"].any()

    config["model"].update(
        stage=2, stage1_checkpoint=str(codec_checkpoint),
        stage1_checkpoint_sha256=file_sha256(codec_checkpoint),
    )
    config["optimization"]["epochs"] = 2
    config["checkpointing"]["epochs"] = [1, 2]
    config["runtime"]["num_workers"] = 1
    config["output"]["experiment_name"] = str(tmp_path / "flow")
    stage1_config = tmp_path / "stage1.yaml"
    stage1_config.write_text(yaml.safe_dump(config))
    uninterrupted = _call("run.py", "train-base", "--config", stage1_config)
    interrupted = _call(
        "run.py", "train-base", "--config", stage1_config, "--max-steps", 2,
        "--override", f"output.experiment_name={tmp_path / 'flow_resume'}",
    )
    saved_config = interrupted / "resolved_config.yaml"
    _call("run.py", "train-base", "--config", saved_config, "--resume", interrupted, "--max-steps", 2)
    _call("run.py", "train-base", "--config", saved_config, "--resume", interrupted)
    full_state = load_project_checkpoint(uninterrupted / "checkpoints/last.pt")
    resumed_state = load_project_checkpoint(interrupted / "checkpoints/last.pt")
    for key in ("model", "optimizer", "rng_state", "training_state", "training_monitor"):
        _same(full_state[key], resumed_state[key])
    for name in ("logs/history.jsonl", "logs/recording_definitions.json"):
        assert (uninterrupted / name).read_bytes() == (interrupted / name).read_bytes()
    assert (interrupted / "logs/loss_history.pdf").is_file()
    result_manifest = json.loads((interrupted / "run_manifest.json").read_text())
    assert result_manifest["latent_fm_stage0_source"]["sha256"] == file_sha256(codec_checkpoint)
    assert {"epoch_001", "epoch_002", "last"} <= result_manifest["checkpoint_hashes"].keys()

    flow_report = _call(
        "evaluate_latent_fm.py", "--run", interrupted, "--checkpoint", "epoch_002",
        "--device", "cpu", "--preview",
    )
    flow_result = json.loads(flow_report.read_text())
    assert flow_result["measurement"] == "native_sparse_flow_reconstruction"
    assert flow_result["observation_contract"]["passed"]
    assert flow_result["sample_ids"] == codec_result["sample_ids"]
    preview = json.loads((interrupted / flow_result["preview"]).read_text())
    assert preview["checkpoint_sha256"] == flow_result["checkpoint_sha256"]
    assert preview["sample_id"] == flow_result["sample_ids"][0]
    assert all((interrupted / preview["figures"][suffix]).is_file() for suffix in ("png", "pdf"))
    with np.load(interrupted / preview["payload"], allow_pickle=False) as payload:
        assert payload["prediction_physical"].shape == (17 * 19, 5)
