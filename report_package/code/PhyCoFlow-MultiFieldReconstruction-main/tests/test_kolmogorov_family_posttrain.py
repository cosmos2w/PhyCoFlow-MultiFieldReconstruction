"""Family/PDE comparisons preserve the endpoint trainer and information regimes."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from test_kolmogorov_physics import laminar_batch, load_case_module

from phycoflow_reconstruction.contracts import DataSpec
from phycoflow_reconstruction.data.normalization import FieldNormalizer


def test_pde_adapter_preserves_assisted_or_static_information_and_declared_balances(
    tmp_path, monkeypatch
):
    case = Path(__file__).resolve().parents[1] / "cases/kolmogorov"
    monkeypatch.syspath_prepend(str(case))
    module = load_case_module("scale_family")
    batch = laminar_batch()
    data = SimpleNamespace(
        n=32,
        spec=DataSpec(("u", "v", "p"), ("1",) * 3, 2, (32, 32)),
        normalizer=FieldNormalizer.identity(3),
    )
    generator = torch.Generator().manual_seed(123)
    prediction = torch.randn(1, 1024, 3, generator=generator, dtype=torch.float64)
    for regime, provider_name in (("assisted", "physics"), ("static", "static_physics")):
        for beta in (0.1, 1.0, 10.0):
            adapter = module.FamilyAuxiliary({}, data, tmp_path, regime=regime, beta=beta)
            if regime == "assisted":
                provider = load_case_module(provider_name).KolmogorovPhysics(
                    {"temporal_derivative_source": "DNS_instantaneous_vorticity_RHS"},
                    data.spec,
                    data.normalizer,
                )
            else:
                provider = load_case_module(provider_name).KolmogorovStaticPhysics(
                    {}, data.spec, data.normalizer
                )
            residuals = provider.residuals(prediction, batch)
            weighted = (
                ("momentum_u", "momentum_v") if regime == "assisted" else ("pressure_poisson",)
            )
            expected = sum(
                (beta if k in weighted else 1) * v.square().mean() for k, v in residuals.items()
            )
            torch.testing.assert_close(adapter.terms(prediction, batch, ("PDE",))["PDE"], expected)
    batch.metadata.pop("sample_context")
    batch.target_fields.fill_(float("nan"))
    static = module.FamilyAuxiliary({}, data, tmp_path, regime="static", beta=1)
    assert torch.isfinite(static.terms(prediction, batch, ("PDE",))["PDE"])
    assisted = module.FamilyAuxiliary({}, data, tmp_path, regime="assisted", beta=1)
    with pytest.raises(TypeError, match="temporal_derivative"):
        assisted.terms(prediction, batch, ("PDE",))
    with pytest.raises(ValueError, match="regime"):
        static.terms(prediction, batch, ("A",))


def test_coherence_adapter_keeps_A_C_and_replaces_only_declared_B_without_PDE_context(
    tmp_path, monkeypatch
):
    import yaml

    case = Path(__file__).resolve().parents[1] / "cases/kolmogorov"
    monkeypatch.syspath_prepend(str(case))
    torch.set_num_threads(2)
    batch = laminar_batch()
    torch.manual_seed(18)
    batch.target_fields = torch.randn(4, 1024, 3)
    batch.metadata.pop("sample_context")
    prediction = torch.randn_like(batch.target_fields, requires_grad=True)
    data = SimpleNamespace(
        n=32,
        device=torch.device("cpu"),
        spec=DataSpec(("u", "v", "p"), ("1",) * 3, 2, (32, 32)),
        normalizer=FieldNormalizer.identity(3),
    )
    cfg = yaml.safe_load((case / "configs/canonical/scale256.yaml").read_text())
    cfg["coherence_grid"] = 8
    cfg["coherence"]["C"]["geometry"]["grid_shape"] = [8, 8]
    cfg["coherence"]["B"]["graph"]["num_modes"] = 16
    factors = {"support": "full", "coherence": "complex", "power": False, "bands": False}
    adapter = load_case_module("scale_family").FamilyAuxiliary(
        cfg, data, tmp_path / "new", regime="coherence", factors=factors, vorticity_scale=1
    )
    actual = adapter.terms(prediction, batch, ("A", "B", "C"))
    expected = (
        load_case_module("scale_auxiliary")
        .ScaleAuxiliary(cfg, data, tmp_path / "old", vorticity_scale=1)
        .terms(prediction, batch, ("A", "C"))
    )
    expected["B"] = load_case_module("spectral_mechanism").spectral_loss(
        prediction.transpose(1, 2).reshape(4, 3, 32, 32),
        batch.target_fields.transpose(1, 2).reshape(4, 3, 32, 32),
        **factors,
    )
    for name in ("A", "B", "C"):
        torch.testing.assert_close(actual[name], expected[name], rtol=0, atol=0)
    sum(actual.values()).backward()
    assert torch.isfinite(prediction.grad).all() and prediction.grad.abs().sum() > 0
    with pytest.raises(ValueError, match="regime"):
        adapter.terms(prediction, batch, ("PDE",))


def tiny_experiment(tmp_path, monkeypatch):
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
        validation_snapshots=1,
        sensors=8,
        sensor_lattice=8,
        post_steps=2,
        post_validate_every=1,
        calibration_batches=1,
        coherence_grid=8,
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
    canonical.write_json(exp.output / "Base/complete.json", {"fixture": True})
    settings = {
        "steps": 2,
        "validate_every": 1,
        "lr": 1e-5,
        "calibration_batches": 1,
        "coherence_grid": 8,
        "vorticity_scale": 1.0,
    }
    return exp, canonical, settings


def test_static_child_calibrates_only_training_data_resumes_and_preserves_source(
    tmp_path, monkeypatch
):
    import json

    exp, canonical, settings = tiny_experiment(tmp_path, monkeypatch)
    module = load_case_module("scale_family")
    parent_hash = canonical.file_sha256(exp.output / "Base/best.pt")
    post = module.FamilyExperiment(exp, settings, regime="static", beta=1, profile="resume")
    scales = post.calibration()
    assert set(scales) == {"PDE"} and scales["PDE"] > 0
    assert post.calibration() == scales
    calibration = json.loads((exp.output / "resume/calibration.json").read_text())
    assert set(calibration["training_trajectory_ids"]).issubset(exp.data.splits["train"])
    assert post.train_child("PDE", 0.1, max_updates=1)["complete"] is False
    post.train_child("PDE", 0.1)
    full = module.FamilyExperiment(exp, settings, regime="static", beta=1, profile="full")
    full.train_child("PDE", 0.1)
    a = torch.load(exp.output / "resume/PDE_w0.1/last.pt", weights_only=True)["model_state"]
    b = torch.load(exp.output / "full/PDE_w0.1/last.pt", weights_only=True)["model_state"]
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert canonical.file_sha256(exp.output / "Base/best.pt") == parent_hash
    with pytest.raises(ValueError, match="regime"):
        post.train_child("ABC", 0.1)
    with pytest.raises(ValueError, match="protocol"):
        module.FamilyExperiment(exp, settings, regime="static", beta=10, profile="resume")


def test_frozen_PDE_component_weights_survive_calibration_training_and_reload(
    tmp_path, monkeypatch
):
    import json

    exp, _, settings = tiny_experiment(tmp_path, monkeypatch)
    module = load_case_module("scale_family")
    raw = module.FamilyExperiment(exp, settings, regime="static", profile="raw_components")
    raw.calibration()
    record = json.loads((raw.output / "calibration.json").read_text())
    weights = load_case_module("scale_pde_balance").component_weights(
        record, "static", "balanced_equal"
    )
    balanced = module.FamilyExperiment(
        exp, settings, regime="static", component_weights=weights, profile="balanced_components"
    )
    scales = balanced.calibration()
    audit = json.loads((balanced.output / "calibration.json").read_text())
    for name in ("divergence", "pressure_poisson"):
        component = audit["pde_component_diagnostics"][0][name]
        assert component["weight"] == weights[name]
        assert component["weighted_gradient_norm"] == pytest.approx(
            record["median_norms"]["Data"], rel=1e-6
        )
    balanced.train_child("PDE", 0.1, max_updates=1)
    reloaded = module.FamilyExperiment(
        exp, settings, regime="static", component_weights=weights, profile="balanced_components"
    )
    assert reloaded.calibration() == scales
    assert reloaded.aux().physics.weights == weights
    reloaded.train_child("PDE", 0.1)
    assert (reloaded.output / "PDE_w0.1/complete.json").exists()


def test_ABC_optimizer_uses_mean_of_calibrated_families_and_records_gradient_conflicts(
    tmp_path, monkeypatch
):
    import json

    exp, _, settings = tiny_experiment(tmp_path, monkeypatch)
    module = load_case_module("scale_family")
    settings["steps"] = 1
    factors = {"support": "full", "coherence": "complex", "power": False, "bands": False}
    post = module.FamilyExperiment(
        exp, settings, regime="coherence", factors=factors, profile="ABC_test"
    )
    scales = post.calibration()
    record = json.loads((post.output / "calibration.json").read_text())
    diagnostic = record["gradient_diagnostics"][0]
    assert set(diagnostic["data_family_cosines"]) == {"A", "B", "C"}
    assert all(-1 <= x <= 1 for x in diagnostic["data_family_cosines"].values())
    model = post.model()
    model.train()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=settings["lr"], weight_decay=exp.cfg["weight_decay"]
    )
    seed = exp.cfg["seed"] + 200000
    torch.manual_seed(seed)
    batch = exp.data.training_batch(exp.cfg["batch_size"], seed=seed)
    prediction = exp.reconstruct(model, batch, seed=1100000)
    mse = (prediction - batch.target_fields).square().mean()
    native = model.training_loss(batch).total
    raw = post.aux().terms(prediction, batch, ("A", "B", "C"))
    extra = sum(scales[k] * raw[k] for k in ("A", "B", "C")) / 3
    loss = mse + exp.cfg["native_retention"] * native + 0.1 * extra
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(
        model.parameters(), exp.cfg["grad_clip"], error_if_nonfinite=True
    )
    optimizer.step()
    post.train_child("ABC", 0.1)
    actual = torch.load(post.output / "ABC_w0.1/last.pt", weights_only=True)["model_state"]
    assert all(torch.equal(actual[k], value) for k, value in model.state_dict().items())


def test_assisted_beta_one_reproduces_historical_calibration_and_update_with_component_audit(
    tmp_path, monkeypatch
):
    import json

    exp, _, settings = tiny_experiment(tmp_path, monkeypatch)
    settings["steps"] = 1
    current = load_case_module("scale_family").FamilyExperiment(
        exp, settings, regime="assisted", beta=1, profile="current_PDE"
    )
    historical = load_case_module("scale_posttrain").ScalePostExperiment(
        exp, settings, profile="historical_PDE"
    )
    assert current.calibration()["PDE"] == historical.calibration()["PDE"]
    record = json.loads((current.output / "calibration.json").read_text())
    components = record["pde_component_diagnostics"][0]
    assert set(components) == {"momentum_u", "momentum_v", "divergence", "pressure_gauge"}
    assert all(v["gradient_norm"] >= 0 and v["weight"] == 1 for v in components.values())
    current.train_child("PDE", 0.1)
    historical.train_child("PDE", 0.1)
    a = torch.load(current.output / "PDE_w0.1/last.pt", weights_only=True)["model_state"]
    b = torch.load(historical.output / "PDE_w0.1/last.pt", weights_only=True)["model_state"]
    assert all(torch.equal(a[k], b[k]) for k in a)
