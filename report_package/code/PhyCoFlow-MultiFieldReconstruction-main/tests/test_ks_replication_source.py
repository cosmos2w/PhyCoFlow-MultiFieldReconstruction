"""Source replication retains both completed phases and independent physics."""

import json

import torch
from test_canonical_extension_post import source_experiment


def test_source_acquisition_retains_full_budgets_and_training_only_units(tmp_path):
    from cases.canonical_replication.ks_source import acquire_source
    from cases.canonical_residual.training import ResidualExperiment

    parent = source_experiment(tmp_path, temporal_ratio=2)
    cfg = {k: v for k, v in parent.cfg.items() if k != "native_retention"}
    cfg.update(residual_native_retention=0.1, native_steps=2, alignment_steps=2)
    source = ResidualExperiment(cfg, parent.data, tmp_path / "replication")
    result = acquire_source(source)
    assert result["complete"] and result["engineering_only"] is True
    assert set(result["evaluations"]) == {"Native", "Base", "Interpolation"}
    assert result["phases"]["Native"]["steps"] == result["phases"]["Base"]["steps"] == 2
    assert result["phases"]["Base"]["parent_sha256"] == result["phases"]["Native"]["best_sha256"]
    calibration = json.loads((source.output / "residual_calibration.json").read_text())
    assert calibration["identity"]["split"] == "train"
    assert source.cfg["native_retention"] == 0.1 * calibration["scale"] ** 2
    for role, record in result["evaluations"].items():
        assert record["identity"]["split"] == "validation" and record["identity"]["draws"] == 2
        assert len(record["rows"]) == 2
        assert "derivative_composite_error" in record["rows"][0]["metrics"]
        assert record["identity"]["checkpoint"] == (
            "Interpolation" if role == "Interpolation" else f"{role}/best.pt"
        )
    assert not (source.output / "replication_post_v1").exists()
    uninterrupted = ResidualExperiment(cfg, parent.data, tmp_path / "uninterrupted")
    uninterrupted.train_phase("Native")
    uninterrupted.train_phase("Base")
    for phase in ("Native", "Base"):
        staged = torch.load(
            source.output / phase / "resume.pt", map_location="cpu", weights_only=False
        )
        direct = torch.load(
            uninterrupted.output / phase / "resume.pt", map_location="cpu", weights_only=False
        )
        for field in ("model_state", "ema_state"):
            for key in staged[field]:
                torch.testing.assert_close(staged[field][key], direct[field][key], atol=0, rtol=0)
        assert staged["step"] == direct["step"] == 2
    parent.data.close()
