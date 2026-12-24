"""Matched post-training continuation, immutable sources and real resumption."""

import pytest
import torch
from test_canonical_extension_numerics import case_module
from test_canonical_extension_training import engineering_dataset


def source_experiment(tmp_path, *, temporal_ratio=4):
    Data = case_module("canonical_extension", "training_data").CanonicalData
    Runner = case_module("canonical_extension", "training").CanonicalExperiment
    data = Data(
        engineering_dataset(tmp_path, "ks"),
        case="ks",
        engineering_only=True,
        temporal_ratio=temporal_ratio,
    )
    cfg = {
        "seed": 142,
        "model": {
            "base_channels": 4,
            "channel_multipliers": [1, 2],
            "num_res_blocks": 1,
            "time_embed_dim": 16,
            "attention_levels": [],
            "training_timesteps": 16,
        },
        "sampling_steps": 2,
        "batch_size": 3,
        "validation_limit": 1,
        "native_steps": 1,
        "alignment_steps": 1,
        "native_lr": 0.001,
        "alignment_lr": 0.0001,
        "validate_every": 1,
        "checkpoint_every": 1,
        "warmup_steps": 1,
        "weight_decay": 0.0,
        "grad_clip": 1.0,
        "ema_decay": 0.9,
        "native_retention": 0.1,
    }
    exp = Runner(cfg, data, tmp_path / "source")
    exp.train_phase("Native")
    exp.train_phase("Base")
    return exp


def test_post_data_continuation_is_matched_resumable_and_preserves_base(tmp_path):
    Post = case_module("canonical_extension", "post").CanonicalPost
    exp = source_experiment(tmp_path)
    original = (exp.output / "Base/best.pt").read_bytes()
    settings = {
        "steps": 2,
        "lr": 0.0001,
        "validate_every": 1,
        "checkpoint_every": 1,
        "calibration_batches": 2,
        "auxiliary": {
            "ks_lag_steps": [1, 3],
            "ks_band_edges": [0.05, 0.5, 1.0, 2.0],
            "ks_floor": 1e-15,
            "ks_support_fraction": 1e-10,
            "ks_spatial_grid": 32,
            "ks_topology_slices": 3,
        },
    }
    first = Post(exp, settings, profile="post_a")
    assert first.train_child("Data", 0, max_updates=1)["complete"] is False
    assert Post(exp, settings, profile="post_a").train_child("Data", 0)["complete"] is True
    second = Post(exp, settings, profile="post_b")
    second.train_child("Data", 0)
    a, b = [
        torch.load(exp.output / p / "Data/resume.pt", weights_only=False)
        for p in ("post_a", "post_b")
    ]
    for key in a["model_state"]:
        torch.testing.assert_close(a["model_state"][key], b["model_state"][key], atol=0, rtol=0)
    assert (exp.output / "Base/best.pt").read_bytes() == original
    with pytest.raises(ValueError, match="identity"):
        Post(exp, {**settings, "lr": 0.001}, profile="post_a")
    exp.data.close()


def test_calibration_uses_training_only_and_single_field_child_has_live_gradients(tmp_path):
    Post = case_module("canonical_extension", "post").CanonicalPost
    exp = source_experiment(tmp_path)
    settings = {
        "steps": 1,
        "lr": 0.0001,
        "validate_every": 1,
        "checkpoint_every": 1,
        "calibration_batches": 2,
        "auxiliary": {
            "ks_lag_steps": [1, 3],
            "ks_band_edges": [0.05, 0.5, 1.0, 2.0],
            "ks_floor": 1e-15,
            "ks_support_fraction": 1e-10,
            "ks_spatial_grid": 32,
            "ks_topology_slices": 3,
        },
    }
    post = Post(exp, settings)
    calibration = post.calibration()
    assert calibration["split"] == "train"
    assert calibration["scales"]["B_SF"] > 0
    assert calibration["scales"]["PDE"] > 0
    assert post.calibration() == calibration
    record = post.train_child("B_SF", 0.01)
    assert record["complete"] is True
    assert record["terms"] == ("B_SF",)
    state = torch.load(post.output / "B_SF_w0.01/resume.pt", weights_only=False)
    assert state["history"][-1]["raw_auxiliary"]["B_SF"] > 0
    post.train_child("Data", 0)
    control = torch.load(post.output / "Data/resume.pt", weights_only=False)["history"][-1]
    assert control["training_mse"] == state["history"][-1]["training_mse"]
    assert control["native_retention_loss"] == state["history"][-1]["native_retention_loss"]
    post.train_child("A+B_SF", 0.01)
    combined = torch.load(post.output / "A+B_SF_w0.01/resume.pt", weights_only=False)["history"][-1]
    expected = (
        combined["training_mse"]
        + 0.1 * combined["native_retention_loss"]
        + 0.01 * sum(calibration["scales"][n] * v for n, v in combined["raw_auxiliary"].items()) / 2
    )
    assert combined["training_loss"] == pytest.approx(expected, rel=1e-6)
    exp.data.close()
