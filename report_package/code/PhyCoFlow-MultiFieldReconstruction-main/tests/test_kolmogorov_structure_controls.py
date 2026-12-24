"""Smoothing controls and spatial feature metrics reveal different failure modes."""

from pathlib import Path

import torch
from test_kolmogorov_physics import load_case_module


def test_lowpass_removes_only_excluded_modes_and_clamping_is_explicit(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "cases/kolmogorov"))
    module = load_case_module("structure_controls")
    axis = torch.arange(64, dtype=torch.float64) * 2 * torch.pi / 64
    low = torch.sin(3 * axis)[None, None, None, :].expand(2, 3, 64, -1)
    fields = low + 0.5 * torch.sin(20 * axis)[None, None, None, :]
    filtered = module.lowpass_control(fields, cutoff=16)
    torch.testing.assert_close(filtered, low, atol=1e-14, rtol=1e-14)
    indices = torch.tensor([[0, 11], [2, 21]])
    field_ids = torch.tensor([[0, 1], [1, 0]])
    values = torch.tensor([[2.0, 3.0], [4.0, 5.0]], dtype=torch.float64)
    clamped = module.lowpass_control(fields, cutoff=16, observations=(indices, field_ids, values))
    flat = clamped.flatten(2).transpose(1, 2)
    torch.testing.assert_close(flat[torch.arange(2)[:, None], indices, field_ids], values)
    assert torch.count_nonzero(clamped != filtered) == 4
    torch.testing.assert_close(module.lowpass_control(fields, cutoff=None), fields, rtol=0, atol=0)


def test_signed_feature_error_detects_wrong_structures_despite_equal_energy(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "cases/kolmogorov"))
    module = load_case_module("structure_controls")
    axis = torch.arange(64, dtype=torch.float64) * 2 * torch.pi / 64
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    reference = torch.stack((torch.cos(y), torch.zeros_like(x), torch.zeros_like(x)))[None]
    perfect = module.structure_measures(reference, reference, train_vorticity_rms=0.4)
    wrong = module.structure_measures(-reference, reference, train_vorticity_rms=0.4)
    assert perfect["vortex_overlap_error_1sigma"] == 0
    assert perfect["vortex_overlap_error_2sigma"] == 0
    assert wrong["vortex_overlap_error_1sigma"] == 1
    assert wrong["vortex_overlap_error_2sigma"] == 1
    assert wrong["vorticity_tail_contribution_relative_l2"] > 0
    assert wrong["reference_vorticity_tail_fraction"] > 0
    empty = module.structure_measures(reference * 0, reference * 0, train_vorticity_rms=0.4)
    assert all(torch.isfinite(value).all() for value in empty.values())
    assert empty["vortex_overlap_error_2sigma"] == 0


def test_control_evaluation_preserves_sensor_values_and_reuses_matching_cache(
    tmp_path, monkeypatch
):
    import yaml

    case = Path(__file__).resolve().parents[1] / "cases/kolmogorov"
    monkeypatch.syspath_prepend(str(case))
    torch.set_num_threads(2)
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
    cfg.update(
        dataset=str(path),
        device="cpu",
        sampling_steps=2,
        sensors=8,
        sensor_lattice=8,
        evaluation_snapshots=1,
        evaluation_draws=1,
    )
    cfg["model"].update(base_channels=4, channel_multipliers=[1, 2], time_embed_dim=8)
    exp = load_case_module("scale_experiment").ScaleExperiment(cfg, data, tmp_path / "run")
    canonical = load_case_module("canonical_benchmark")
    (exp.output / "Base").mkdir()
    canonical.save_checkpoint(
        exp.output / "Base/best.pt", exp.make_model(), step=1, config_hash=exp.config_hash
    )
    canonical.write_json(tmp_path / "dns_audit.json", {"vorticity_train_rms": 1.0})
    module = load_case_module("scale_structure_evaluate")
    first = module.evaluate_controls(exp.output, ["Base/best.pt"])
    second = module.evaluate_controls(exp.output, ["Base/best.pt"])
    assert first == second and len(first) == 6
    assert {row["control"] for row in first} == {"identity", "lp8_free", "lp8_clamped"}
    assert all(
        row["observation_rms_model_units"] == 0 for row in first if row["control"] != "lp8_free"
    )
