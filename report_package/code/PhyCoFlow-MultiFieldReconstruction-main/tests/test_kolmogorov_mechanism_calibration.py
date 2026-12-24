"""Gradient-budget controls use frozen sources and training data only."""

from pathlib import Path

import torch
import yaml
from test_kolmogorov_physics import load_case_module


def test_calibration_is_reproducible_and_matches_historical_anchor_scale(tmp_path, monkeypatch):
    case = Path(__file__).resolve().parents[1] / "cases/kolmogorov"
    monkeypatch.syspath_prepend(str(case))
    torch.set_num_threads(2)
    module = load_case_module("scale_mechanism_calibrate")
    path = tmp_path / "dns.h5"
    load_case_module("large_dataset").generate_large_dataset(
        path,
        n=16,
        trajectories=12,
        batch_size=4,
        burn_in=0.02,
        duration=0.08,
        save_dt=0.02,
        dt=0.01,
        device="cpu",
    )
    data = load_case_module("scale_data").ScaleData(path, device="cpu", sensors=8, sensor_lattice=8)
    cfg = yaml.safe_load((case / "configs/canonical/scale256.yaml").read_text())
    cfg.update(dataset=str(path), device="cpu", sampling_steps=2, calibration_batches=1)
    cfg["model"].update(base_channels=4, channel_multipliers=[1, 2], time_embed_dim=8)
    exp = load_case_module("scale_experiment").ScaleExperiment(cfg, data, tmp_path / "run")
    canonical = load_case_module("canonical_benchmark")
    (exp.output / "Base").mkdir()
    canonical.save_checkpoint(
        exp.output / "Base/best.pt", exp.make_model(), step=1, config_hash=exp.config_hash
    )
    canonical.write_json(exp.output / "Base/complete.json", {})
    parent = canonical.file_sha256(exp.output / "Base/best.pt")
    first = module.calibrate_mechanisms(exp)
    second = module.calibrate_mechanisms(exp)
    assert first == second
    assert len(first["scales"]) == 17
    assert set(first["training_trajectory_ids"]).issubset(data.splits["train"])
    assert canonical.file_sha256(exp.output / "Base/best.pt") == parent
    historical = load_case_module("scale_posttrain").ScalePostExperiment(
        exp,
        {
            "fourier_extension": True,
            "calibration_batches": 1,
            "coherence_grid": 8,
            "vorticity_scale": 1.0,
        },
        profile="historical",
    )
    assert first["scales"]["full_complex_p1_b0"] == historical.calibration()["B_fourier"]
