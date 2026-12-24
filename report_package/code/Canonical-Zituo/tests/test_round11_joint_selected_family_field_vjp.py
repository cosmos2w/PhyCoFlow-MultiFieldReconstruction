"""Joint selected reversals preserve fresh parameter rows and accepted policy actions."""

from copy import deepcopy

import pytest
import torch
from test_fidelity_budget_config_direction import _reference, _TwoParameterModel

from phycoflow_reconstruction.training.fidelity_budget import ExternalPolicy, FidelityBudget
from phycoflow_reconstruction.training.gradient_balance import _flat_gradient
from phycoflow_reconstruction.training.multitask import EndpointBoundary, OuterAggregator


def _families(values):
    members = torch.stack(values)
    return [members.square().sum(), members.sin().sum() * 1e-8, members.exp().sum()]


def _weighted_field(selected, complement):
    # Nonuniform support masses and masks are deliberately field-dependent.
    fields = selected[0].numel()
    weights = torch.linspace(0.13, 0.43, fields, dtype=selected[0].dtype)
    masks = torch.arange(fields) % 3 != 1
    selected_mass = torch.linspace(0.2, 0.7, fields, dtype=selected[0].dtype)
    complement_mass = 1.0 - selected_mass
    return sum(
        (weights * masks * selected_mass * (value - 0.15).square()).sum()
        for value in selected
    ) + sum(
        (weights * masks * complement_mass * (value + 0.25).square()).sum()
        for value in complement
    )


@pytest.mark.parametrize("fields", [1, 3, 7])
@pytest.mark.parametrize("members", [1, 2, 3])
@pytest.mark.parametrize("complex_parameters", [False, True])
def test_joint_rows_match_reference_and_direct_chain_rule(fields, members, complex_parameters):
    values = torch.linspace(0.1, 0.5, fields, dtype=torch.float64)
    if complex_parameters:
        values = values + 0.2j * values.flip(0)
    parameter = torch.nn.Parameter(values)
    unused = torch.nn.Parameter(torch.tensor([0.7, -0.4], dtype=torch.float64))
    parameters = [parameter, unused]
    selected = [(parameter * (1 + 0.1 * member)).abs().square() for member in range(members)]
    complement = [(parameter.conj() * (0.8 + 0.1 * member)).abs().square()
                  for member in range(members)]
    boundary = EndpointBoundary()
    selected_leaves = [boundary.leaf(value) for value in selected]
    complement_leaves = [boundary.leaf(value, complement=True) for value in complement]
    family_losses = _families(selected_leaves)
    field_loss = _weighted_field(selected_leaves, complement_leaves)

    expected_families = torch.stack([_flat_gradient(loss, parameters) for loss in _families(selected)])
    expected_field = _flat_gradient(_weighted_field(selected, complement), parameters)
    reference_families = boundary.rows(family_losses, parameters, chunk_size=2)
    reference_field = boundary.rows([field_loss], parameters, chunk_size=1, include_complement=True)[0]
    actual_families, actual_field = boundary.joint_selected_family_field_rows(
        family_losses, parameters, field_loss=field_loss,
    )

    for actual, expected in ((actual_families, expected_families),
                             (actual_families, reference_families),
                             (actual_field, expected_field), (actual_field, reference_field)):
        torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-14)
    assert torch.count_nonzero(actual_families[:, -unused.numel():]) == 0
    assert torch.count_nonzero(actual_field[-unused.numel():]) == 0


@pytest.mark.parametrize("field_support", ["none", "selected", "complement", "both"])
def test_cotangents_precede_two_selected_reversals_and_one_scalar_complement(monkeypatch, field_support):
    parameter = torch.nn.Parameter(torch.tensor([0.4, 0.7], dtype=torch.float64))
    selected = parameter.square()
    complement = (parameter + 0.1).sin()
    boundary = EndpointBoundary()
    selected_leaf = boundary.leaf(selected)
    complement_leaf = boundary.leaf(complement, complement=True)
    losses = _families([selected_leaf])
    field_loss = None
    if field_support != "none":
        field_loss = selected_leaf.new_zeros(())
        if field_support in ("selected", "both"):
            field_loss = field_loss + selected_leaf.square().sum()
        if field_support in ("complement", "both"):
            field_loss = field_loss + complement_leaf.square().sum()

    calls = []
    original_grad = torch.autograd.grad

    def record_grad(outputs, inputs, *args, **kwargs):
        if any(value is parameter for value in inputs):
            outputs = list(outputs)
            support = "selected" if any(value is selected for value in outputs) else "complement"
            assert all(value is (selected if support == "selected" else complement) for value in outputs)
            calls.append((support, kwargs.get("is_grads_batched", False)))
        else:
            calls.append(("cotangent", False))
        return original_grad(outputs, inputs, *args, **kwargs)

    monkeypatch.setattr(torch.autograd, "grad", record_grad)
    _, field_row = boundary.joint_selected_family_field_rows(losses, [parameter], field_loss=field_loss)
    descriptor_count = 3 if field_loss is None else 4
    expected = [("cotangent", False)] * descriptor_count
    expected += [("selected", True), ("selected", field_loss is not None)]
    if field_support in ("complement", "both"):
        expected.append(("complement", False))
    assert calls == expected
    assert (field_row is None) == (field_loss is None)


def _policy_inputs(model, boundary):
    selected = boundary.leaf(torch.stack((model.x, model.y)))
    complement = boundary.leaf(torch.stack((model.x + model.y, model.x - model.y)), complement=True)
    x, y = selected.unbind()
    families = {
        "state": x.square() + 0.1 * y,
        "scale": y.square() + 0.2 * x,
        "shape": (x - y).square() + 0.1 * x * y,
    }
    risks = torch.stack((x.square(), y.square(), 0.25 * complement[0].square() + 0.75 * (x-y).square()))
    return families, risks


def _assert_state_close(left, right, *, rtol=0, atol=0):
    if isinstance(left, torch.Tensor):
        torch.testing.assert_close(left, right, rtol=rtol, atol=atol)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for name in left:
            _assert_state_close(left[name], right[name], rtol=rtol, atol=atol)
    elif isinstance(left, (tuple, list)):
        assert len(left) == len(right)
        for first, second in zip(left, right):
            _assert_state_close(first, second, rtol=rtol, atol=atol)
    elif isinstance(left, float):
        assert left == pytest.approx(right, rel=rtol, abs=atol)
    else:
        assert left == right


@pytest.mark.parametrize("active", [False, True])
@pytest.mark.parametrize("use_pi", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_joint_adamw_clipping_fp64_config_and_feedback_match_incumbent(monkeypatch, active, use_pi, dtype):
    pytest.importorskip("torchjd")
    pytest.importorskip("cooper")
    models = [_TwoParameterModel().to(dtype) for _ in range(2)]
    models[1].load_state_dict(deepcopy(models[0].state_dict()))
    lagrangian = {"dual_lr": 0.01}
    if use_pi:
        lagrangian.update(
            epoch_calibrated_pi={"gamma": 3.0, "tau_epochs": 1.0, "horizon_epochs": 10.0,
                                 "steps_per_epoch": 4},
            control_schedule="epoch_smoothstep", control_release_epochs=2.0,
        )
    policies = [ExternalPolicy({"method": "lagrangian", "lagrangian": lagrangian}, _reference(), "cpu")
                for _ in models]
    for policy in policies:
        state = policy.state_dict()
        state["multipliers"] = [0.2, 0.3, 0.4] if active else [0.0, 0.0, 0.0]
        policy.load_state_dict(state)
    optimizers = [torch.optim.AdamW(model.parameters(), lr=0.001) for model in models]
    pinv_dtypes = []
    original_pinv = torch.linalg.pinv

    def checked_pinv(value, *args, **kwargs):
        pinv_dtypes.append(value.dtype)
        return original_pinv(value, *args, **kwargs)

    monkeypatch.setattr(torch.linalg, "pinv", checked_pinv)
    rtol, atol = (2e-5, 2e-7) if dtype == torch.float32 else (1e-11, 1e-12)
    for _ in range(3):
        reports = []
        for index, (model, policy, optimizer) in enumerate(zip(models, policies, optimizers)):
            boundary = EndpointBoundary()
            families, risks = _policy_inputs(model, boundary)
            reports.append(policy.update_with_coherence_aggregation(
                model, optimizer, families, risks, 0.1,
                OuterAggregator({"method": "torchjd_config", "family_vjp":
                                 "joint_selected_family_field" if index else "factored", "vjp_chunk_size": 2}),
                endpoint_boundary=boundary,
            ))
        _assert_state_close(models[0].state_dict(), models[1].state_dict(), rtol=rtol, atol=atol)
        _assert_state_close(optimizers[0].state_dict(), optimizers[1].state_dict(), rtol=rtol, atol=atol)
        _assert_state_close(policies[0].state_dict(), policies[1].state_dict(), rtol=rtol, atol=atol)
        for key in ("coherence_value", "field_risk", "field_violation", "family_order",
                    "coherence_direction_norm", "constraint_gradient_norm", "combined_direction_norm",
                    "gradient_clip_coefficient", "family_gradient_evaluations", "constraint_gradient_evaluations"):
            _assert_state_close(reports[0][key], reports[1][key], rtol=rtol, atol=atol)
        for model in models:
            assert all(torch.isfinite(parameter.grad).all() for parameter in model.parameters())
    assert pinv_dtypes == [torch.float64] * 6


@pytest.mark.parametrize("reason", ["zero_multiplier", "inactive_penalty"])
def test_inactive_field_omits_primal_scalar_and_field_cotangents(monkeypatch, reason):
    pytest.importorskip("torchjd")
    pytest.importorskip("cooper")
    model = _TwoParameterModel()
    settings = {"penalty_interval_updates": 2} if reason == "inactive_penalty" else {}
    policy = ExternalPolicy({"method": "lagrangian", "lagrangian": settings}, _reference(), "cpu")
    if reason == "inactive_penalty":
        state = policy.state_dict()
        state["multipliers"] = [0.2, 0.3, 0.4]
        policy.load_state_dict(state)
    boundary = EndpointBoundary()
    families, risks = _policy_inputs(model, boundary)
    original_cotangents = boundary.cotangents
    calls = []

    def record_cotangents(losses, *, include_complement=False):
        calls.append((len(losses), include_complement))
        return original_cotangents(losses, include_complement=include_complement)

    def forbidden_primal(*_args, **_kwargs):
        raise AssertionError("inactive field feedback must omit its primal contribution")

    monkeypatch.setattr(boundary, "cotangents", record_cotangents)
    monkeypatch.setattr(policy, "_lagrangian_objective", forbidden_primal)
    result = policy.update_with_coherence_aggregation(
        model, torch.optim.AdamW(model.parameters(), lr=0.001), families, risks, None,
        OuterAggregator({"method": "torchjd_config", "family_vjp": "joint_selected_family_field"}),
        endpoint_boundary=boundary,
    )
    assert calls == [(3, False)]
    assert result["constraint_gradient_evaluations"] == 0
    assert result["constraint_gradient_norm"] == 0.0


@pytest.mark.parametrize("failure", ["zero_family", "nonfinite_family", "nonfinite_field"])
def test_refusal_preserves_model_adam_pi_and_detached_multiplier_state(monkeypatch, failure):
    pytest.importorskip("torchjd")
    pytest.importorskip("cooper")
    model = _TwoParameterModel()
    policy = ExternalPolicy({"method": "lagrangian", "lagrangian": {
        "epoch_calibrated_pi": {"gamma": 3.0, "tau_epochs": 1.0, "horizon_epochs": 10.0,
                                "steps_per_epoch": 4},
        "control_schedule": "epoch_smoothstep", "control_release_epochs": 2.0,
    }}, _reference(), "cpu")
    state = policy.state_dict()
    state["multipliers"] = [0.2, 0.3, 0.4]
    policy.load_state_dict(state)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    aggregator = OuterAggregator({"method": "torchjd_config", "family_vjp": "joint_selected_family_field"})
    boundary = EndpointBoundary()
    families, risks = _policy_inputs(model, boundary)
    policy.update_with_coherence_aggregation(model, optimizer, families, risks, 0.1, aggregator,
                                            endpoint_boundary=boundary)
    before = deepcopy((model.state_dict(), optimizer.state_dict(), policy.state_dict()))
    boundary = EndpointBoundary()
    families, risks = _policy_inputs(model, boundary)
    endpoint = boundary.selected[0][1]
    if failure == "zero_family":
        families["shape"] = endpoint.sum() * 0.0
    elif failure == "nonfinite_family":
        families["shape"] = (endpoint[0] - endpoint[0].detach()).sqrt()
    else:
        risks = torch.stack((risks[0], risks[1], (endpoint[0] - endpoint[0].detach()).sqrt()))

    def forbidden_step(*_args, **_kwargs):
        raise AssertionError("refused action must not call the model optimizer")

    monkeypatch.setattr(optimizer, "step", forbidden_step)
    with pytest.raises(FloatingPointError, match="gradient|direction"):
        policy.update_with_coherence_aggregation(model, optimizer, families, risks, 0.1, aggregator,
                                                endpoint_boundary=boundary)
    _assert_state_close(before, (model.state_dict(), optimizer.state_dict(), policy.state_dict()))
    assert policy._multiplier.weight.grad is None


def test_real_deterministic_j1_adapter_selected_and_complement_rows():
    from phycoflow_reconstruction.contracts import ObservationBatch
    from phycoflow_reconstruction.models.deterministic.coordinate_mlp import CoordinateMLP
    from phycoflow_reconstruction.training.rollout import differentiable_reconstruction

    torch.manual_seed(72)
    model = CoordinateMLP(coordinate_dim=1, num_fields=2, hidden_dim=8, fourier_bands=2).double()
    batch = ObservationBatch(
        obs_coords=torch.zeros(1, 2, 1, dtype=torch.float64),
        obs_values=torch.tensor([[[0.2], [0.5]]], dtype=torch.float64),
        obs_field_ids=torch.tensor([[0, 1]]), obs_valid_mask=torch.ones(1, 2, dtype=torch.bool),
        query_coords=torch.linspace(0, 1, 7, dtype=torch.float64).reshape(1, 7, 1),
        query_valid_mask=torch.ones(1, 7, dtype=torch.bool), target_fields=None,
        sample_ids=("round11_deterministic_fixture",), obs_indices=torch.tensor([[0, 1]]),
        logical_shapes=((7,),), metadata={"query_indices": torch.arange(7).view(1, 7)},
    )
    endpoints = [differentiable_reconstruction(
        model, batch, steps=1, solver="euler", generator=torch.Generator().manual_seed(seed),
        observation_config={"mode": "none"},
    ) for seed in (3, 7)]
    boundary = EndpointBoundary()
    selected = boundary.leaf(endpoints[0])
    complement = boundary.leaf(endpoints[1], complement=True)
    parameters = list(model.parameters())
    family_losses = lambda value: [value.square().mean(), value.sin().mean(), value.exp().mean()]
    expected_rows = torch.stack([_flat_gradient(loss, parameters) for loss in family_losses(endpoints[0])])
    expected_field = _flat_gradient(0.2 * endpoints[0].square().mean() + 0.7 * endpoints[1].square().mean(), parameters)
    rows, field = boundary.joint_selected_family_field_rows(
        family_losses(selected), parameters,
        field_loss=0.2 * selected.square().mean() + 0.7 * complement.square().mean(),
    )
    torch.testing.assert_close(rows, expected_rows, rtol=1e-12, atol=1e-13)
    torch.testing.assert_close(field, expected_field, rtol=1e-12, atol=1e-13)


def test_joint_selector_keeps_incumbent_and_requires_explicit_size_two_config():
    assert OuterAggregator({"method": "torchjd_config", "family_vjp": "factored"}).vjp_chunk_size == 1
    assert OuterAggregator({"method": "torchjd_config", "family_vjp": "joint_selected_family_field"}).vjp_chunk_size == 2
    with pytest.raises(ValueError, match="requires vjp_chunk_size=2"):
        OuterAggregator({"method": "torchjd_config", "family_vjp": "joint_selected_family_field", "vjp_chunk_size": 1})
    with pytest.raises(ValueError, match="require torchjd_config"):
        OuterAggregator({"method": "sum", "family_vjp": "joint_selected_family_field"})


def _progressive_policy(allowance):
    reference = FidelityBudget.from_reference(("CH4", "CO", "T"), (0.6, 0.1, 1.0), 2.0,
                                               relative_increase=allowance)
    return ExternalPolicy({"method": "lagrangian", "lagrangian": {
        "epoch_calibrated_pi": {"gamma": 3.0, "tau_epochs": 1.0, "horizon_epochs": 10.0,
                                "steps_per_epoch": 4},
        "control_schedule": "epoch_smoothstep", "control_release_epochs": 100.0,
    }}, reference, "cpu")


@pytest.mark.parametrize("allowance", [0.03, 0.05])
@pytest.mark.parametrize("age", [0, 25, 50, 75, 100])
def test_round11_three_and_five_percent_smoothstep_bounds_and_risk_derivative(allowance, age):
    pytest.importorskip("cooper")
    policy = _progressive_policy(allowance)
    policy.completed_updates = age * 4
    risk = torch.tensor([0.7, 0.13, 1.4], dtype=torch.float64, requires_grad=True)
    control, drift, diagnostics = policy._control_values(risk, policy.reference.violations(risk))
    position = age / 100
    fraction = position * position * (3 - 2 * position)
    source = risk.new_tensor(policy.reference.reference_risks)
    expected_bound = source * (1 + allowance * fraction)
    torch.testing.assert_close(control, (risk - expected_bound) / source, rtol=1e-13, atol=1e-15)
    torch.testing.assert_close(drift, (risk.detach() - source) / source, rtol=1e-13, atol=1e-15)
    torch.testing.assert_close(torch.autograd.grad(control.sum(), risk)[0], source.reciprocal(), rtol=0, atol=0)
    assert diagnostics["fidelity_control_epoch"] == age
    assert diagnostics["fidelity_control_fraction"] == fraction
    assert list(diagnostics["field_control_upper_bound"].values()) == pytest.approx(expected_bound.tolist())


def test_allowance_changes_next_pi_but_not_immediate_action_at_fixed_multipliers():
    pytest.importorskip("torchjd")
    pytest.importorskip("cooper")
    models = [_TwoParameterModel(), _TwoParameterModel()]
    policies = [_progressive_policy(allowance) for allowance in (0.03, 0.05)]
    for policy in policies:
        state = policy.state_dict()
        state["multipliers"] = [0.2, 0.3, 0.4]
        state["completed_updates"] = 200
        state["epoch_calibrated_pi"]["epoch"] = 50.0
        state["epoch_calibrated_pi"]["z"] = [0.04, 0.03, 0.1]
        policy.load_state_dict(state)
    optimizers = [torch.optim.AdamW(model.parameters(), lr=0.001) for model in models]
    for model, optimizer, policy in zip(models, optimizers, policies):
        boundary = EndpointBoundary()
        families, risks = _policy_inputs(model, boundary)
        policy.update_with_coherence_aggregation(
            model, optimizer, families, risks, 0.1,
            OuterAggregator({"method": "torchjd_config", "family_vjp": "joint_selected_family_field"}),
            endpoint_boundary=boundary,
        )
    _assert_state_close(models[0].state_dict(), models[1].state_dict(), rtol=1e-12, atol=1e-13)
    _assert_state_close(optimizers[0].state_dict(), optimizers[1].state_dict(), rtol=1e-12, atol=1e-13)
    assert policies[0].state_dict()["epoch_calibrated_pi"]["z"] == policies[1].state_dict()["epoch_calibrated_pi"]["z"]
    delta = torch.tensor(policies[0]._multipliers()) - torch.tensor(policies[1]._multipliers())
    # At age 50 the release fraction is one half; only the integral error differs.
    torch.testing.assert_close(delta, torch.full_like(delta, 3 * 0.0012 / 4 * 0.02 * 0.5),
                               rtol=2e-3, atol=2e-8)


def test_real_senseiver_j1_three_family_and_rotating_field_action_matches_incumbent(tmp_path):
    pytest.importorskip("torchjd")
    pytest.importorskip("cooper")
    pytest.importorskip("gudhi")
    from helpers.coherence import _post_config, _write_fixture
    from helpers.multifamily import _cross_config, _global_config
    from helpers.persistence import config as persistence_config

    from phycoflow_reconstruction.coherence import build_enabled_families
    from phycoflow_reconstruction.data.factory import open_field_dataset
    from phycoflow_reconstruction.data.sensor_protocols import build_observation_batch
    from phycoflow_reconstruction.models import build_model
    from phycoflow_reconstruction.training.common import sensor_protocol_from_config
    from phycoflow_reconstruction.training.fidelity_quadrature import rotating_field_risks
    from phycoflow_reconstruction.training.post_training import _coherence_objective

    path = tmp_path / "fields.h5"
    _write_fixture(path)
    config = _post_config(path, tmp_path / "unused-source")
    config["dataset"].update(coordinate_dim=2, physical_measure="native_rectilinear_area")
    config["model"] = {"name": "senseiver", "width": 8, "num_latents": 4, "heads": 2, "depth": 1}
    topology = persistence_config()
    topology.update(fields=["u", "v"], persistence={"projections": 2})
    topology["geometry"].update(grid_shape=[4, 4], neighbors=1, periodic=False)
    topology["components"]["mutual"].update(groups=[["u", "v"]], lines=1)
    cross = _cross_config()
    cross["components"]["cross_frequency"]["enabled"] = False
    config["coherence"].update(
        compute_budget={"batch_size": 2, "point_count": 12},
        families={"global_distribution": _global_config(), "cross_spectrum": cross, "topology": topology},
    )
    config["optimization"]["multitask"] = {"fidelity_budget": {
        "metric": "physical_member_mse_model_units", "reference_law": "training_selected_complement_v1",
        "rotating_complement": {"points": 4, "seed": 17},
    }}
    dataset = open_field_dataset(config["dataset"], split="train")
    try:
        torch.manual_seed(72)
        models = [build_model(config["model"], dataset.data_spec) for _ in range(2)]
        models[1].load_state_dict(deepcopy(models[0].state_dict()))
        families = build_enabled_families(config["coherence"], dataset.data_spec, dataset.normalizer)
        batch = build_observation_batch([dataset[0], dataset[1]], sensor_protocol_from_config(config),
                                        query_indices=list(range(12)))
        reference = None
        policies, optimizers, reports, values = [], [], [], []
        for index, model in enumerate(models):
            model.eval()
            boundary = EndpointBoundary()
            losses, endpoint = {}, {}
            _coherence_objective(
                model, batch, families, {name: None for name in families}, config, step=0,
                generator=torch.Generator().manual_seed(71), family_losses=losses,
                endpoint_context=endpoint, endpoint_boundary=boundary,
            )
            risks, _ = rotating_field_risks(
                model, endpoint, dataset, config, absolute_step=0, rollout_seed=71,
                device=torch.device("cpu"), endpoint_boundary=boundary,
            )
            assert len(endpoint["members"]) == len(boundary.selected) == len(boundary.complement) == 1
            values.append((torch.stack(list(losses.values())).detach(), risks.detach()))
            if reference is None:
                reference = FidelityBudget.from_reference(dataset.data_spec.field_names,
                    risks.detach().mean(0).tolist(), sum(float(loss.detach()) for loss in losses.values()))
            policy = ExternalPolicy({"method": "lagrangian", "lagrangian": {
                "epoch_calibrated_pi": {"gamma": 3.0, "tau_epochs": 1.0,
                                        "horizon_epochs": 10.0, "steps_per_epoch": 4},
                "control_schedule": "epoch_smoothstep", "control_release_epochs": 100.0,
            }}, reference, "cpu")
            state = policy.state_dict()
            state["multipliers"] = [0.2, 0.3]
            policy.load_state_dict(state)
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
            reports.append(policy.update_with_coherence_aggregation(
                model, optimizer, losses, risks.mean(0), 0.1,
                OuterAggregator({"method": "torchjd_config", "family_vjp":
                                 "joint_selected_family_field" if index else "factored", "vjp_chunk_size": 2}),
                endpoint_boundary=boundary,
            ))
            policies.append(policy)
            optimizers.append(optimizer)
        _assert_state_close(values[0], values[1], rtol=0, atol=0)
        _assert_state_close(models[0].state_dict(), models[1].state_dict(), rtol=2e-5, atol=2e-7)
        _assert_state_close(optimizers[0].state_dict(), optimizers[1].state_dict(), rtol=2e-5, atol=2e-7)
        _assert_state_close(policies[0].state_dict(), policies[1].state_dict(), rtol=2e-5, atol=2e-7)
        for report in reports:
            assert report["update_accepted"]
            assert report["family_gradient_evaluations"] == 3
            assert report["constraint_gradient_evaluations"] == 1
            assert report["constraint_gradient_norm"] > 0
    finally:
        dataset.close()


def test_dispersion_floor_acts_on_adamw_without_changing_pi():
    from phycoflow_reconstruction.training.member_dispersion import member_dispersion_penalty

    models = [_TwoParameterModel(), _TwoParameterModel()]
    policies = [_progressive_policy(0.03), _progressive_policy(0.03)]
    reports = []
    for i, (model, policy) in enumerate(zip(models, policies, strict=True)):
        optim = torch.optim.AdamW(model.parameters(), lr=0.001)
        for p in model.parameters():
            p.grad = torch.full_like(p, 0.25)
        optim.step()
        before = [p.detach().clone() for p in model.parameters()]
        boundary = EndpointBoundary()
        families, risks = _policy_inputs(model, boundary)
        # Two selected endpoint leaves with one guaranteed floor deficit.
        selected = boundary.selected[0][1].reshape(1, -1, 1)
        penalty, ratio = member_dispersion_penalty(
            (selected, 0.9 * selected), torch.ones_like(selected[..., 0]),
            torch.ones(1, dtype=selected.dtype), fraction=0.9, weight=0.1,
        )
        assert float(ratio.detach()) < 0.9
        reports.append(policy.update_with_coherence_aggregation(
            model, optim, families, risks, None,
            OuterAggregator({"method": "torchjd_config", "family_vjp": "joint_selected_family_field"}),
            endpoint_boundary=boundary, member_dispersion_penalty=penalty if i else None,
        ))
        assert all(torch.isfinite(p).all() for p in model.parameters())
        assert any(not torch.equal(p, q) for p, q in zip(model.parameters(), before))

    assert policies[0].state_dict() == policies[1].state_dict()
    assert reports[0]["action_family_products"]["fresh_config"] == reports[1]["action_family_products"]["fresh_config"]
    assert reports[0]["action_family_products"]["composed"] != reports[1]["action_family_products"]["composed"]
    assert not all(torch.equal(a, b) for a, b in zip(models[0].parameters(), models[1].parameters()))
