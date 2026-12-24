"""Matched benchmark contracts use the real dataset and model adapter."""

from pathlib import Path

import torch
from test_kolmogorov_physics import load_case_module


def test_training_batch_has_shared_velocity_sensors_and_target_free_inference(
    tmp_path, monkeypatch
):
    case = Path(__file__).resolve().parents[1] / "cases" / "kolmogorov"
    monkeypatch.syspath_prepend(str(case))
    simulation = load_case_module("simulation")
    simulation.generate_dataset(
        tmp_path / "tiny.h5",
        n=16,
        trajectories=10,
        burn_in=0.02,
        duration=0.2,
        save_dt=0.1,
        dt=0.01,
        device="cpu",
    )
    benchmark = load_case_module("canonical_benchmark")
    data = benchmark.PilotData(tmp_path / "tiny.h5", device="cpu", sensors=8)
    batch = data.training_batch(4, seed=123)
    assert torch.equal(batch.obs_indices[:, :8], batch.obs_indices[:, 8:])
    assert set(batch.obs_field_ids.unique().tolist()) == {0, 1}
    assert batch.target_fields.shape == (4, 256, 3)
    inference = benchmark.model_inputs(batch)
    assert inference.target_fields is None
    assert "sample_context" not in inference.metadata
    assert torch.equal(inference.obs_values, batch.obs_values)


def test_real_diffusion_children_share_source_and_all_losses_backpropagate(tmp_path, monkeypatch):
    import json

    import yaml

    case = Path(__file__).resolve().parents[1] / "cases" / "kolmogorov"
    monkeypatch.syspath_prepend(str(case))
    torch.set_num_threads(2)
    simulation = load_case_module("simulation")
    simulation.generate_dataset(
        tmp_path / "tiny.h5",
        n=16,
        trajectories=10,
        burn_in=0.02,
        duration=0.4,
        save_dt=0.1,
        dt=0.01,
        device="cpu",
    )
    benchmark = load_case_module("canonical_benchmark")
    cfg = yaml.safe_load((case / "configs/canonical/pilot64.yaml").read_text())
    cfg.update(
        base_steps=2,
        post_steps=2,
        sampling_steps=2,
        batch_size=4,
        validation_snapshots=1,
        calibration_batches=1,
        evaluation_snapshots=1,
        evaluation_draws=1,
        forecast_horizon=0.1,
        coherence_stride=2,
    )
    cfg["model"].update(base_channels=4, channel_multipliers=[1, 2], time_embed_dim=8)
    cfg["coherence"]["C"]["geometry"]["grid_shape"] = [8, 8]
    cfg["coherence"]["B"]["graph"]["num_modes"] = 12
    data = benchmark.PilotData(tmp_path / "tiny.h5", device="cpu", sensors=8)
    out = tmp_path / "run"
    out.mkdir()
    base = benchmark.train_base(cfg, data, out, "integration")
    before = benchmark.file_sha256(out / "Base/best.pt")
    auxiliary = benchmark.AuxiliaryObjectives(cfg, data)
    scales = benchmark.calibration(cfg, data, base, auxiliary, out)
    for arm in benchmark.ARMS:
        benchmark.train_child(cfg, data, out, "integration", arm, 0.1, auxiliary, scales)
    assert benchmark.file_sha256(out / "Base/best.pt") == before
    report = json.loads((out / "ABC_w0.1/complete.json").read_text())
    assert report["source_hash"] == before
    rows = benchmark.evaluate(cfg, data, out, "integration")
    assert len({row["arm"] for row in rows}) == 10
    assert all(row["projection_relative_l2"] >= 0 for row in rows)
    # A bounded execution window must preserve the optimizer and exact update sequence.
    import shutil

    resumed = tmp_path / "resumed"
    resumed.mkdir()
    shutil.copytree(out / "Base", resumed / "Base")
    benchmark.train_child(
        cfg, data, resumed, "integration", "Data", 0.1, auxiliary, scales, max_updates=1
    )
    assert not (resumed / "Data/complete.json").exists()
    benchmark.train_child(cfg, data, resumed, "integration", "Data", 0.1, auxiliary, scales)
    expected = torch.load(out / "Data/last.pt", weights_only=True)["model_state"]
    actual = torch.load(resumed / "Data/last.pt", weights_only=True)["model_state"]
    assert all(torch.equal(expected[k], actual[k]) for k in expected)
