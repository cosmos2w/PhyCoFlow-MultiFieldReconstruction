"""Train-only residual units and authenticated, resumable source experiments."""

import json
import math

import pytest
import torch
from test_canonical_extension_training import engineering_dataset


def test_scale_uses_all_training_ics_and_agrees_with_direct_training_residuals(tmp_path):
    from cases.canonical_extension.training_data import CanonicalData
    from cases.canonical_residual.model import KSResidualDiffusion
    from cases.canonical_residual.training import calibrate_residual_scale

    data = CanonicalData(
        engineering_dataset(tmp_path, "ks"), case="ks", engineering_only=True, temporal_ratio=2
    )
    record = calibrate_residual_scale(data, tmp_path / "scale.json", batch_size=2)
    model = KSResidualDiffusion(
        data.logical_shape,
        times=data.times,
        residual_scale=1,
        base_channels=4,
        channel_multipliers=(1, 2),
        num_res_blocks=1,
        time_embed_dim=16,
        attention_levels=(),
        training_timesteps=16,
    )
    squared, count, ids = 0.0, 0, []
    for batch in data.evaluation_batches("train", batch_size=2):
        prediction = model.decode_residual(batch, torch.zeros_like(batch.target_fields))
        squared += float((prediction.double() - batch.target_fields.double()).square().sum())
        count += prediction.numel()
        ids.extend(batch.sample_ids)
    assert math.isclose(record["scale"], math.sqrt(squared / count), rel_tol=1e-12)
    assert record["sample_ids"] == ids and len(ids) == 4
    assert record["identity"]["split"] == "train"
    assert calibrate_residual_scale(data, tmp_path / "scale.json", batch_size=2) == record
    data.close()


def test_residual_source_resume_matches_uninterrupted_training_and_full_field_evaluation(tmp_path):
    from cases.canonical_extension.evaluation import evaluate_checkpoint
    from cases.canonical_extension.training_data import CanonicalData
    from cases.canonical_residual.training import ResidualExperiment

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
        "native_steps": 2,
        "alignment_steps": 2,
        "native_lr": 0.001,
        "alignment_lr": 0.0001,
        "validate_every": 1,
        "checkpoint_every": 1,
        "warmup_steps": 1,
        "weight_decay": 0.0,
        "grad_clip": 1.0,
        "ema_decay": 0.9,
        "residual_native_retention": 0.1,
    }
    run = ResidualExperiment(cfg, data, tmp_path / "run")
    assert run.train_phase("Native", max_updates=1)["complete"] is False
    resumed = ResidualExperiment(cfg, data, tmp_path / "run")
    assert resumed.train_phase("Native")["complete"] is True
    assert resumed.train_phase("Base", max_updates=1)["complete"] is False
    resumed = ResidualExperiment(cfg, data, tmp_path / "run")
    assert resumed.train_phase("Base")["complete"] is True
    other = ResidualExperiment(cfg, data, tmp_path / "other")
    other.train_phase("Native")
    other.train_phase("Base")
    for phase in ("Native", "Base"):
        a, b = [
            torch.load(p / phase / "resume.pt", weights_only=False, map_location="cpu")
            for p in (run.output, other.output)
        ]
        for key in a["model_state"]:
            torch.testing.assert_close(a["model_state"][key], b["model_state"][key], atol=0, rtol=0)
    assert math.isclose(run.cfg["native_retention"], 0.1 * run.cfg["residual_scale"] ** 2)
    evaluation = evaluate_checkpoint(
        resumed, "Base/best.pt", tmp_path / "eval.json", split="validation", draws=2, batch_size=1
    )
    assert evaluation["complete"] and len(evaluation["rows"]) == 2
    assert all(math.isfinite(r["metrics"]["normalized_mse"]) for r in evaluation["rows"])
    calibration = json.loads((run.output / "residual_calibration.json").read_text())
    assert run.cfg["residual_scale"] == calibration["scale"]
    with pytest.raises(ValueError, match="identity"):
        ResidualExperiment({**cfg, "sampling_steps": 4}, data, run.output)
    from cases.canonical_extension.training import write_json

    write_json(run.output / "residual_calibration.json", {**calibration, "scale": 100.0})
    with pytest.raises(ValueError, match="checksum"):
        ResidualExperiment(cfg, data, run.output)
    data.close()
