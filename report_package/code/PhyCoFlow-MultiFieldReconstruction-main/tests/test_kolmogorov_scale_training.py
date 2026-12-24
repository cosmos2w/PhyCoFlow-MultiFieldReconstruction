"""The stronger frozen source has reproducible native and alignment phases."""

import json
from pathlib import Path

import torch
import yaml
from test_kolmogorov_physics import load_case_module


def test_strong_source_training_resumes_exactly_and_retains_native_parent(tmp_path, monkeypatch):
    case = Path(__file__).resolve().parents[1] / "cases/kolmogorov"
    monkeypatch.syspath_prepend(str(case))
    torch.set_num_threads(2)
    generator = load_case_module("large_dataset")
    path = tmp_path / "dns.h5"
    generator.generate_large_dataset(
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
    cfg.update(
        native_steps=2,
        alignment_steps=2,
        native_validate_every=1,
        alignment_validate_every=1,
        sampling_steps=2,
        validation_snapshots=1,
        device="cpu",
        dataset=str(path),
        warmup_steps=1,
    )
    cfg["model"].update(base_channels=4, channel_multipliers=[1, 2], time_embed_dim=8)
    module = load_case_module("scale_experiment")
    full = module.ScaleExperiment(cfg, data, tmp_path / "full")
    full.train_phase("Native")
    resumed = module.ScaleExperiment(cfg, data, tmp_path / "resumed")
    resumed.train_phase("Native", max_updates=1)
    assert not (tmp_path / "resumed/Native/complete.json").exists()
    resumed.train_phase("Native")
    a = torch.load(tmp_path / "full/Native/last.pt", weights_only=True)["model_state"]
    b = torch.load(tmp_path / "resumed/Native/last.pt", weights_only=True)["model_state"]
    assert all(torch.equal(a[k], b[k]) for k in a)
    parent = module.file_sha256(tmp_path / "full/Native/best.pt")
    full.train_phase("Base")
    assert module.file_sha256(tmp_path / "full/Native/best.pt") == parent
    assert json.loads((tmp_path / "full/Base/complete.json").read_text())["source_hash"] == parent

    # New post-training children must start at the immutable aligned source and
    # resume without changing the stochastic data/noise schedule.
    post_module = load_case_module("scale_posttrain")
    settings = {
        "steps": 2,
        "validate_every": 1,
        "lr": 1e-5,
        "calibration_batches": 1,
        "coherence_grid": 8,
        "vorticity_scale": 1.0,
    }
    aligned = module.file_sha256(tmp_path / "full/Base/best.pt")
    post = post_module.ScalePostExperiment(full, settings, profile="post_test")
    post.train_child("Data", 0, max_updates=1)
    assert not (tmp_path / "full/post_test/Data/complete.json").exists()
    post.train_child("Data", 0)
    independent = post_module.ScalePostExperiment(full, settings, profile="post_full")
    independent.train_child("Data", 0)
    a = torch.load(tmp_path / "full/post_test/Data/last.pt", weights_only=True)["model_state"]
    b = torch.load(tmp_path / "full/post_full/Data/last.pt", weights_only=True)["model_state"]
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert module.file_sha256(tmp_path / "full/Base/best.pt") == aligned
    post.train_child("ABC_omega", 0.1)
    post.train_child("PDE", 0.1)
    assert (tmp_path / "full/post_test/ABC_omega_w0.1/complete.json").exists()
    assert (tmp_path / "full/post_test/PDE_w0.1/complete.json").exists()
    assert module.file_sha256(tmp_path / "full/Base/best.pt") == aligned
    fourier = post_module.ScalePostExperiment(
        full, {**settings, "fourier_extension": True}, profile="post_fourier_v1"
    )
    fourier.train_child("ABC_fourier", 0.1)
    assert (tmp_path / "full/post_fourier_v1/ABC_fourier_w0.1/complete.json").exists()
    assert module.file_sha256(tmp_path / "full/Base/best.pt") == aligned
