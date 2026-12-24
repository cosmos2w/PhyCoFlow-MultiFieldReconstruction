"""Real CPU residual-source continuation through the unchanged post-training API."""

import pytest
import torch
from test_canonical_extension_training import engineering_dataset


def test_residual_post_preserves_source_units_and_exact_resume(tmp_path):
    from cases.canonical_extension.post import CanonicalPost
    from cases.canonical_extension.training_data import CanonicalData
    from cases.canonical_residual.training import ResidualExperiment

    torch.set_num_threads(2)
    data = CanonicalData(
        engineering_dataset(tmp_path, "ks"), case="ks", engineering_only=True, temporal_ratio=2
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
        "batch_size": 2,
        "validation_limit": 1,
        "native_steps": 1,
        "alignment_steps": 1,
        "native_lr": 0.001,
        "alignment_lr": 0.0001,
        "validate_every": 1,
        "checkpoint_every": 1,
        "warmup_steps": 1,
        "weight_decay": 1e-6,
        "grad_clip": 1.0,
        "ema_decay": 0.9,
        "residual_native_retention": 0.1,
    }
    try:
        experiment = ResidualExperiment(cfg, data, tmp_path / "source")
        experiment.train_phase("Native")
        experiment.train_phase("Base")
        source = (experiment.output / "Base/best.pt").read_bytes()
        settings = {
            "steps": 2,
            "lr": 2e-5,
            "validate_every": 1,
            "checkpoint_every": 1,
            "calibration_batches": 2,
            "auxiliary": {
                "ks_lag_steps": [1, 3],
                "ks_band_edges": [0.05, 0.5, 1.0, 2.0],
                "ks_floor": 1e-12,
                "ks_support_fraction": 1e-8,
                "ks_spatial_grid": 32,
                "ks_topology_slices": 3,
            },
        }
        first = CanonicalPost(experiment, settings, profile="integration_a")
        assert first.train_child("Data", 0, max_updates=1)["complete"] is False
        resumed = CanonicalPost(experiment, settings, profile="integration_a")
        assert resumed.train_child("Data", 0)["complete"] is True
        direct = CanonicalPost(experiment, settings, profile="integration_b")
        direct.train_child("Data", 0)
        states = [
            torch.load(p.output / "Data/resume.pt", weights_only=False, map_location="cpu")
            for p in (resumed, direct)
        ]
        for key in states[0]["model_state"]:
            torch.testing.assert_close(
                states[0]["model_state"][key], states[1]["model_state"][key], rtol=0, atol=0
            )
        for row in states[0]["history"][1:]:
            expected = (
                row["training_mse"]
                + 0.1 * experiment.cfg["residual_scale"] ** 2 * row["native_retention_loss"]
            )
            assert row["training_loss"] == pytest.approx(expected, rel=1e-6)
        assert (experiment.output / "Base/best.pt").read_bytes() == source
    finally:
        data.close()
