"""Controlled spectral ablations preserve the historical Fourier objective."""

from pathlib import Path

import torch
from test_kolmogorov_physics import load_case_module


def test_full_complex_power_anchor_matches_historical_value_and_gradient(monkeypatch):
    case = Path(__file__).resolve().parents[1] / "cases/kolmogorov"
    monkeypatch.syspath_prepend(str(case))
    historical = load_case_module("fourier_coherence")
    mechanism = load_case_module("spectral_mechanism")
    torch.manual_seed(19)
    reference = torch.randn(4, 3, 32, 32, dtype=torch.float64)
    prediction = torch.randn_like(reference).requires_grad_()
    expected = sum(historical.fourier_components(prediction, reference).values()) / 2
    actual = mechanism.spectral_loss(prediction, reference)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    a = torch.autograd.grad(actual, prediction, retain_graph=True)[0]
    b = torch.autograd.grad(expected, prediction)[0]
    torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_complex_detects_sign_reversal_that_magnitude_and_power_do_not(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "cases/kolmogorov"))
    module = load_case_module("spectral_mechanism")
    torch.manual_seed(25)
    reference = torch.randn(4, 3, 32, 32, dtype=torch.float64)
    prediction = reference.clone()
    prediction[:, 1] *= -1
    magnitude = module.spectral_loss(prediction, reference, coherence="magnitude")
    complex_loss = module.spectral_loss(prediction, reference, coherence="complex")
    assert magnitude < 1e-25
    assert complex_loss > 0.1


def test_restricted_support_ignores_only_excluded_frequency_perturbation(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "cases/kolmogorov"))
    module = load_case_module("spectral_mechanism")
    torch.manual_seed(26)
    reference = torch.randn(4, 3, 64, 64, dtype=torch.float64)
    axis = torch.arange(64, dtype=torch.float64) * (2 * torch.pi / 64)
    prediction = (reference + torch.sin(20 * axis)[None, None, None, :]).requires_grad_()
    restricted = module.spectral_loss(prediction, reference, support="restricted")
    full = module.spectral_loss(prediction, reference, support="full")
    assert restricted < 1e-24
    assert full > 1e-3
    full.backward()
    assert torch.isfinite(prediction.grad).all() and prediction.grad.norm() > 0


def test_power_toggle_detects_amplitude_without_changing_coherence_weight(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "cases/kolmogorov"))
    module = load_case_module("spectral_mechanism")
    torch.manual_seed(27)
    reference = torch.randn(4, 3, 32, 32, dtype=torch.float64)
    prediction = 2 * reference
    without = module.spectral_loss(prediction, reference, power=False)
    with_power = module.spectral_loss(prediction, reference, power=True)
    power_only = module.spectral_loss(prediction, reference, coherence="none", power=True)
    assert without < 1e-25
    torch.testing.assert_close(with_power, 0.5 * torch.log(torch.tensor(4.0)).double() ** 2)
    torch.testing.assert_close(with_power, power_only, rtol=0, atol=1e-25)


def test_cross_band_term_detects_changed_ensemble_coupling_at_equal_modal_power(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "cases/kolmogorov"))
    module = load_case_module("spectral_mechanism")
    axis = torch.arange(64, dtype=torch.float64) * (2 * torch.pi / 64)
    amps = torch.arange(1, 5, dtype=torch.float64)[:, None]
    low = amps * torch.sin(2 * axis)
    middle = amps.flip(0) * torch.sin(8 * axis)
    high = amps * torch.sin(20 * axis)
    reference = (low + middle + high)[:, None, None, :].expand(-1, 3, 64, -1)
    prediction = (low + middle + high[[1, 0, 3, 2]])[:, None, None, :].expand(-1, 3, 64, -1)
    plain = module.spectral_loss(prediction, reference, bands=False)
    coupled = module.spectral_loss(prediction, reference, bands=True)
    assert plain < 1e-20
    assert coupled > 1e-3


def test_reference_is_a_fixed_target_not_a_gradient_recipient(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "cases/kolmogorov"))
    module = load_case_module("spectral_mechanism")
    torch.manual_seed(28)
    reference = torch.randn(4, 3, 32, 32, dtype=torch.float64, requires_grad=True)
    prediction = torch.randn_like(reference, requires_grad=True)
    module.spectral_loss(prediction, reference, bands=True).backward()
    assert reference.grad is None
    assert torch.isfinite(prediction.grad).all() and prediction.grad.norm() > 0


def test_common_translation_and_empty_reference_support_are_well_defined(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "cases/kolmogorov"))
    module = load_case_module("spectral_mechanism")
    torch.manual_seed(29)
    reference = torch.randn(4, 3, 32, 32, dtype=torch.float64)
    for support in ("full", "restricted"):
        loss = module.spectral_loss(reference.roll(3, -1), reference, support=support, bands=True)
        assert loss < 1e-24
    prediction = torch.zeros_like(reference, requires_grad=True)
    loss = module.spectral_loss(prediction, torch.zeros_like(reference), bands=True)
    loss.backward()
    assert loss == 0 and torch.isfinite(prediction.grad).all()


def test_mechanism_training_resumes_exactly_and_preserves_source(tmp_path, monkeypatch):
    import yaml

    case = Path(__file__).resolve().parents[1] / "cases/kolmogorov"
    monkeypatch.syspath_prepend(str(case))
    torch.set_num_threads(2)
    module = load_case_module("scale_mechanism")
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
    cfg.update(dataset=str(path), device="cpu", sampling_steps=2, validation_snapshots=1)
    cfg["model"].update(base_channels=4, channel_multipliers=[1, 2], time_embed_dim=8)
    exp = load_case_module("scale_experiment").ScaleExperiment(cfg, data, tmp_path / "run")
    canonical = load_case_module("canonical_benchmark")
    (exp.output / "Base").mkdir()
    canonical.save_checkpoint(
        exp.output / "Base/best.pt", exp.make_model(), step=1, config_hash=exp.config_hash
    )
    canonical.write_json(exp.output / "Base/complete.json", {"fixture": True})
    parent_hash = canonical.file_sha256(exp.output / "Base/best.pt")
    settings = {"steps": 2, "validate_every": 1, "lr": 1e-5}
    factors = {"support": "restricted", "coherence": "magnitude", "power": True, "bands": True}
    resumed = module.MechanismExperiment(exp, settings, factors, 0.005, profile="resume")
    assert resumed.train_child("B_fourier", 0.1, max_updates=1)["complete"] is False
    resumed.train_child("B_fourier", 0.1)
    full = module.MechanismExperiment(exp, settings, factors, 0.005, profile="full")
    full.train_child("B_fourier", 0.1)
    a = torch.load(exp.output / "resume/B_fourier_w0.1/last.pt", weights_only=True)["model_state"]
    b = torch.load(exp.output / "full/B_fourier_w0.1/last.pt", weights_only=True)["model_state"]
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert canonical.file_sha256(exp.output / "Base/best.pt") == parent_hash

    # The anchor reproduces the historical optimizer path, not only its scalar loss.
    historical = load_case_module("scale_posttrain").ScalePostExperiment(
        exp,
        {
            **settings,
            "fourier_extension": True,
            "calibration_batches": 1,
            "coherence_grid": 8,
            "vorticity_scale": 1.0,
        },
        profile="historical",
    )
    scale = historical.calibration()["B_fourier"]
    historical.train_child("B_fourier", 0.1)
    anchor = module.MechanismExperiment(
        exp, settings, module.mechanism_matrix()["full_complex_p1_b0"], scale, profile="anchor"
    )
    anchor.train_child("B_fourier", 0.1)
    a = torch.load(exp.output / "historical/B_fourier_w0.1/last.pt", weights_only=True)[
        "model_state"
    ]
    b = torch.load(exp.output / "anchor/B_fourier_w0.1/last.pt", weights_only=True)["model_state"]
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_matrix_contains_each_prespecified_factor_setting_and_power_control(monkeypatch):
    from itertools import product

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "cases/kolmogorov"))
    module = load_case_module("scale_mechanism")
    matrix = module.mechanism_matrix()
    assert len(matrix) == 17
    actual = {
        (f["support"], f["coherence"], f["power"], f["bands"])
        for name, f in matrix.items()
        if name != "power_only"
    }
    assert actual == set(
        product(("restricted", "full"), ("magnitude", "complex"), (False, True), (False, True))
    )
    assert matrix["full_complex_p1_b0"] == {
        "support": "full",
        "coherence": "complex",
        "power": True,
        "bands": False,
    }
    assert matrix["power_only"]["coherence"] == "none"
