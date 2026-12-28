"""A native rollout supplies both SSS and field sites without changing the action."""

from copy import deepcopy
from types import SimpleNamespace
from typing import ClassVar

import pytest
import torch
from test_diffusion_edm import make_model

from phycoflow_reconstruction.contracts import FamilyResult, FieldSample
from phycoflow_reconstruction.data.sensor_protocols import SensorProtocol, build_observation_batch
from phycoflow_reconstruction.training.fidelity_budget import ExternalPolicy, FidelityBudget
from phycoflow_reconstruction.training.fidelity_quadrature import rotating_field_risks
from phycoflow_reconstruction.training.multitask import EndpointBoundary, OuterAggregator
from phycoflow_reconstruction.training.post_training import _coherence_objective


class _NativeDataset:
    trajectory_ids: ClassVar = ["native_fixture"]
    _items: ClassVar = [(0, 0)]
    physical_weights = torch.linspace(0.5, 1.5, 35)

    def __init__(self):
        y, x = torch.meshgrid(torch.linspace(0, 1, 5), torch.linspace(0, 1, 7), indexing="ij")
        coordinates = torch.stack((x, y), -1).flatten(0, 1)
        self.sample = FieldSample(
            values=torch.stack((x + y, x - y), -1).flatten(0, 1),
            coordinates=coordinates,
            coordinates_raw=coordinates,
            time=torch.tensor(0.0),
            trajectory_id=self.trajectory_ids[0],
            time_index=0,
            conditions=torch.empty(0),
            field_names=("a", "b"),
            logical_shape=(5, 7),
        )

    def __getitem__(self, index):
        assert index == 0
        return self.sample


class _EndpointProbe:
    """Distinct descriptor derivatives exercise all three model reverse rows."""

    target_use = "paired_supervised"
    conditional_draws = 2
    family_weight = 1.0

    def __init__(self, name, operation):
        self.family_name = name
        self.operation = operation

    def __call__(self, generated, reference, *, coordinates, context):
        members = torch.stack((generated, *context["conditional_draws"]), dim=1)
        values = self.operation(members - reference[:, None])
        per_sample = values.flatten(1).mean(1)
        return FamilyResult({}, per_sample, per_sample.mean(), {})


class _NativeAffine(torch.nn.Module):
    """Float64 native graph isolates the shared-versus-duplicated VJP identity."""

    capabilities = SimpleNamespace(structured_grid_required=True, generative=True)

    def __init__(self):
        super().__init__()
        self.projection = torch.nn.Linear(2, 2).double()

    def differentiable_reconstruct(self, batch, *, steps, generator):
        assert batch.target_fields is None and batch.query_coords.shape[1] == 35
        noise = torch.rand((1, 35, 2), generator=generator, dtype=torch.float64)
        return self.projection(batch.query_coords.to(torch.float64)) + .1 * noise


def _fixture(dtype=torch.float32):
    dataset = _NativeDataset()
    for key in ("values", "coordinates", "coordinates_raw", "time", "conditions"):
        setattr(dataset.sample, key, getattr(dataset.sample, key).to(dtype))
    dataset.physical_weights = dataset.physical_weights.to(dtype)
    batch = build_observation_batch([dataset[0]], SensorProtocol(field_counts={"a": 3}, seed=17))
    config = {
        "observations": {"fields": {"a": {"count": 3}}, "seed": 17},
        "rollout": {"steps": 3, "solver": "heun"},
        "observation_consistency": {"mode": "native", "final_clamp": True},
        "coherence": {"compute_budget": {"batch_size": 1, "point_count": 17}},
        "optimization": {"multitask": {"fidelity_budget": {
            "metric": "physical_member_mse_model_units",
            "rotating_complement": {"points": 8, "seed": 20261125},
        }}},
    }
    families = {
        name: _EndpointProbe(name, operation) for name, operation in (
            ("state", torch.square), ("scale", torch.sin), ("shape", lambda x: (x + .3).pow(3))
        )
    }
    return dataset, batch, config, families


def _endpoints(model, fixture, *, reuse, boundary=None):
    dataset, batch, config, families = fixture
    endpoint, losses = {}, {}
    if reuse is not None:
        model.rollout_native_endpoint_reuse = reuse
    _coherence_objective(
        model, batch, families, None, config, step=9,
        generator=torch.Generator().manual_seed(111), family_losses=losses,
        endpoint_context=endpoint, endpoint_boundary=boundary,
    )
    if not reuse:
        endpoint.pop("native_members", None)
    risks, indices = rotating_field_risks(
        model, endpoint, dataset, config, absolute_step=9, rollout_seed=111,
        device=torch.device("cpu"), endpoint_boundary=boundary, capture_endpoints=True,
    )
    return endpoint, losses, risks.mean(0), indices


@pytest.mark.parametrize(("native_model", "vjp"), [
    ("affine_float64", "factored"),
    ("affine_float64", "joint_selected_family_field"),
    ("edm_float32", "joint_selected_family_field"),
])
def test_native_reuse_preserves_config_adamw_and_controller(vjp, native_model):
    pytest.importorskip("torchjd")
    pytest.importorskip("cooper")
    torch.manual_seed(19)
    baseline = _NativeAffine().eval() if native_model == "affine_float64" else make_model(attention_levels=[]).eval()
    if native_model == "edm_float32":
        torch.nn.init.normal_(baseline.denoiser.output_projection.weight, std=.01)
    models = [baseline, deepcopy(baseline)]
    fixture = _fixture(torch.float64 if native_model == "affine_float64" else torch.float32)
    rtol, atol = (1e-10, 1e-11) if native_model == "affine_float64" else (2e-5, 2e-7)
    reference = FidelityBudget.from_reference(("a", "b"), (.4, .7), 2., relative_increase=.03)
    policies = [ExternalPolicy({"method": "lagrangian", "lagrangian": {"dual_lr": .01}}, reference, "cpu") for _ in models]
    optimizers = [torch.optim.AdamW(model.parameters(), lr=1e-5) for model in models]
    for policy in policies:
        state = policy.state_dict()
        state["multipliers"] = [.2, .3]
        policy.load_state_dict(state)
    for _ in range(2):
        endpoints, calls = [], []
        for index, (model, policy, optimizer) in enumerate(zip(models, policies, optimizers, strict=True)):
            denoiser_calls = []
            operation = model.projection if native_model == "affine_float64" else model.denoiser
            hook = operation.register_forward_hook(lambda *args, calls=denoiser_calls: calls.append(1))
            boundary = EndpointBoundary()
            endpoint, families, risks, indices = _endpoints(model, fixture, reuse=bool(index), boundary=boundary)
            hook.remove()
            calls.append(len(denoiser_calls))
            endpoints.append((endpoint, risks.detach(), indices))
            policy.update_with_coherence_aggregation(
                model, optimizer, families, risks, 1.,
                OuterAggregator({"method": "torchjd_config", "family_vjp": vjp, "vjp_chunk_size": 2}),
                endpoint_boundary=boundary,
            )
        assert calls == ([4, 2] if native_model == "affine_float64" else [20, 10])
        for key in ("members", "complement_members"):
            for expected, actual in zip(endpoints[0][0][key], endpoints[1][0][key], strict=True):
                torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)
        torch.testing.assert_close(endpoints[0][1], endpoints[1][1], rtol=rtol, atol=atol)
        assert torch.equal(endpoints[0][2], endpoints[1][2])
        for expected, actual in zip(models[0].parameters(), models[1].parameters(), strict=True):
            torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)
        assert policies[0]._multipliers() == pytest.approx(policies[1]._multipliers(), rel=rtol, abs=atol)
        for expected, actual in zip(optimizers[0].state.values(), optimizers[1].state.values(), strict=True):
            for key in ("step", "exp_avg", "exp_avg_sq"):
                torch.testing.assert_close(actual[key], expected[key], rtol=rtol if native_model == "affine_float64" else 2e-4, atol=atol)


def test_training_mode_keeps_original_native_replay_contract():
    model = make_model(attention_levels=[]).train()
    endpoint, _, risks, _ = _endpoints(model, _fixture(), reuse=True)
    assert "native_members" not in endpoint
    assert torch.isfinite(risks).all()


def test_eval_gradient_replay_remains_default():
    endpoint, _, risks, _ = _endpoints(make_model(attention_levels=[]).eval(), _fixture(), reuse=None)
    assert "native_members" not in endpoint
    assert torch.isfinite(risks).all()


def test_forced_acceleration_applies_to_training_only():
    _, batch, config, families = _fixture(torch.float64)
    model = _NativeAffine().eval()
    config["optimization"]["rollout_execution"] = {"acceleration": "accelerated"}

    def objective(endpoint):
        return _coherence_objective(
            model, batch, families, None, config, step=0,
            generator=torch.Generator().manual_seed(111),
            endpoint_context=endpoint, scalable_probe=False,
        )

    # SOURCE calibration needs the endpoint but has no paired model or reverse pass.
    endpoint = {}
    with torch.no_grad():
        objective(endpoint)
    assert "prediction" in endpoint and "paired_rollout" not in endpoint
    with pytest.raises(ValueError, match="accelerated rollout requires"):
        objective({})
