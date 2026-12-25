"""Full-grid Spatial Scale must preserve the original three SSS gradient rows."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from helpers.pointcloud import _small_core_config

from phycoflow_reconstruction.coherence.query_runtime import _result
from phycoflow_reconstruction.coherence.spatial_scale import SpatialScale
from phycoflow_reconstruction.contracts import ObservationBatch
from phycoflow_reconstruction.models.flows.pointcloud.adapters.gl_rbf_cq_adapter import GLRbfCQ
from phycoflow_reconstruction.models.generative.latent_fm import LatentFlowModel
from phycoflow_reconstruction.training import post_training, spatial_scale
from phycoflow_reconstruction.training.coherence_sampling import _conditional_draw_seed
from phycoflow_reconstruction.training.multitask import EndpointBoundary
from phycoflow_reconstruction.training.rollout import (
    differentiable_reconstruction,
    subset_query_batch,
)
from phycoflow_reconstruction.training.source import set_trainable_scope


def _project(phi):
    k = torch.fft.fftfreq(256, dtype=torch.float64) * 256
    radius = torch.hypot(k[:, None], k)
    keep = (radius > 256 / 6) & (radius < 64)
    return torch.fft.ifft2(torch.fft.fft2(phi) * keep).real


def test_resolved_shell_and_multiplicities():
    x = torch.arange(256, dtype=torch.float64) * (2 * torch.pi / 256)
    modes = torch.tensor([42, 43, 63, 64, 65])
    maps = torch.cos(modes[:, None, None] * x).expand(-1, 256, -1)
    expected = torch.tensor([0, 0.5, 0.5, 0, 0], dtype=torch.float64)
    score = SpatialScale(1)
    assert int(score.weights.sum()) == 7128
    for phi in (maps, maps.transpose(-1, -2)):
        torch.testing.assert_close(score.power(phi), expected, atol=1e-13, rtol=1e-13)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_negative_score_and_clamped_gradient_vs_spatial_projection(dtype):
    rng = torch.Generator().manual_seed(488)
    y = torch.randn(2, 3, 256, 256, generator=rng, dtype=dtype)
    inputs = torch.stack([y * 0.6, y * 1.3], dim=1).requires_grad_()
    mask = torch.zeros(256, 256, dtype=torch.bool)
    mask[4::8, 4::8] = True
    x = torch.where(mask, y[:, None], inputs)
    score = SpatialScale(s=0.17)
    loss, attraction, separation = score.components(x, y)
    ea, eb = _project(x[:, :, 0] - y[:, None, 0]).unbind(1)
    expected = (ea * eb).mean((-2, -1)) / 0.17
    torch.testing.assert_close(attraction, (ea.square() + eb.square()).mean((-2, -1)) / 0.34)
    torch.testing.assert_close(separation, (ea - eb).square().mean((-2, -1)) / 0.34)
    assert (loss < 0).all()
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(loss, attraction - separation)
    torch.testing.assert_close(loss, score(x.flip(1), y))
    (actual,) = torch.autograd.grad(loss.sum(), inputs, retain_graph=True)
    (reference,) = torch.autograd.grad(expected.sum(), inputs)
    assert not actual[..., mask].count_nonzero()
    assert not actual[:, :, 1:].count_nonzero()
    assert (actual[:, :, 0].norm(dim=(-2, -1)) > 0).all()
    assert (actual - reference).norm() < (
        2e-6 if dtype == torch.float32 else 1e-12
    ) * reference.norm()


def test_residual_detects_phase_and_averages_out_independent_noise():
    rng = torch.Generator().manual_seed(504)
    y = torch.randn(1, 3, 256, 256, generator=rng, dtype=torch.float64)
    reversed_phase = -y[:, None].expand(-1, 2, -1, -1, -1)
    layer = SpatialScale(1)
    expected = 4 * _project(y[:, 0]).square().mean((-2, -1))
    torch.testing.assert_close(layer(reversed_phase, y), expected)
    # Average all four equally likely pairs of independent, symmetric draws.
    eps = torch.randn(y.shape, generator=rng, dtype=y.dtype)
    draws = torch.stack(
        [torch.stack([-y[0] + i * eps[0], -y[0] + j * eps[0]]) for i in (-1, 1) for j in (-1, 1)]
    )
    torch.testing.assert_close(layer(draws, y.expand(4, -1, -1, -1)).mean(), expected[0])


def test_input_contract_and_low_precision():
    layer = SpatialScale(0.03)
    x = torch.ones(1, 2, 3, 256, 256, dtype=torch.bfloat16, requires_grad=True)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        score = layer(x, x[:, 0])
    assert score.dtype == torch.float32 and score.item() == 0
    score.sum().backward()
    assert not x.grad.count_nonzero()
    for bad in (True, 0, -1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            SpatialScale(bad)
    with pytest.raises(ValueError):
        layer(x[:, :1], x[:, 0])
    with pytest.raises(ValueError):
        layer.power(x[..., ::2, ::2])


def _batch(target):
    b = len(target)
    axis = torch.linspace(0, 1, 256)
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    points = torch.stack((x, y), -1).reshape(1, -1, 2).expand(b, -1, -1)
    return ObservationBatch(
        obs_coords=points[:, :1],
        obs_values=target[:, :1, :1],
        obs_indices=torch.zeros(b, 1, dtype=torch.long),
        obs_field_ids=torch.zeros(b, 1, dtype=torch.long),
        obs_valid_mask=torch.ones(b, 1, dtype=torch.bool),
        query_coords=points,
        query_valid_mask=torch.ones(b, 256**2, dtype=torch.bool),
        target_fields=target,
        sample_ids=tuple(str(i) for i in range(b)),
        logical_shapes=((256, 256),) * b,
        metadata={"query_indices": torch.arange(256**2).expand(b, -1)},
    )


def test_reject_permuted_grid_and_mismatched_draws():
    batch = _batch(torch.zeros(1, 256**2, 3))
    batch.query_coords = batch.query_coords.roll(1, dims=1)
    with pytest.raises(ValueError, match="row-major"):
        spatial_scale._check_support(batch, step=0)
    batch.metadata["query_indices"] = batch.metadata["query_indices"].flip(1)
    with pytest.raises(ValueError, match="ordered"):
        spatial_scale._check_support(batch, step=1)
    batch.metadata["query_indices"] = torch.tensor([[2, 0]])
    check = torch.ones(1, 2, 3, 1)
    with pytest.raises(ValueError, match="rollout mismatch"):
        spatial_scale.compare_shared_sites(check, [torch.zeros(1, 2, 1)] * 2, batch)


def test_periods_follow_coordinate_order_on_a_rectangular_grid():
    batch = _batch(torch.zeros(1, 12, 3))
    y, x = torch.meshgrid(torch.linspace(1, 0, 3), torch.linspace(0, 1, 4), indexing="ij")
    batch.query_coords = torch.stack([x, torch.zeros_like(x), y], -1).reshape(1, 12, 3)
    batch.logical_shapes = ((3, 4),)
    batch.query_valid_mask = torch.ones(1, 12, dtype=torch.bool)
    batch.metadata["query_indices"] = torch.arange(12)[None]
    spatial_scale._check_support(batch, 0, (3, 4), [4 / 3, 3 / 2])
    spatial_scale._check_support(batch, 0, (3, 4), [4 / 3, 1, 3 / 2])
    with pytest.raises(ValueError, match="cell spacing"):
        spatial_scale._check_support(batch, 0, (3, 4), [3 / 2, 4 / 3])


class _Runtime:
    scale_objective = "spatial"
    spatial_scale = SpatialScale(0.07)

    def score_family(self, name, family, prediction, reference, *, coordinates, context):
        x = torch.stack([prediction, *context["conditional_draws"]], dim=1)
        costs = (x - reference[:, None]).square().mean((1, 2, 3))
        result = _result({"signed": costs}, {"signed": family.coefficient}, name)
        if name == "multiscale_spectrum":
            loss = result.scalar_loss.detach()
            result.diagnostics["score_breakdown"] = {
                "scale.signed": {"attraction": loss, "separation": loss * 0, "score": loss}
            }
        return result


def _objective(model, target, seed, *, c=0.94, weight=0.1):
    families = {
        name: SimpleNamespace(conditional_draws=2, target_use="paired_supervised", coefficient=coef)
        for name, coef in (
            ("global_distribution", 1.0),
            ("multiscale_spectrum", 1.5),
            ("topology", 2.0),
        )
    }
    cfg = {
        "dataset": {"field_names": ["phi", "vx", "vy"], "grid_shape": [256, 256]},
        "model": {"name": "latent_fm" if model.capabilities.structured_grid_required else "gl_rbf_cq"},
        "coherence": {
            "compute_budget": {
                "point_count": 29,
                "batch_size": len(target),
                "query_policy": "fixed_shared",
                "query_seed": 5,
            },
            "scalable_anchored_coherence": {
                "scale_objective": "spatial",
                "spatial_s": 0.07,
                "spatial_r": 0.35,
                "spatial_c": c,
                "spatial_weight": weight,
                "spatial_chunk_size": 2,
            },
        },
        "observations": {},
        "runtime": {},
        "rollout": {"steps": 2, "solver": "euler"},
        "observation_consistency": {"mode": "native", "final_clamp": True},
    }
    boundary, losses, context = EndpointBoundary(), {}, {}
    result, _ = post_training._coherence_objective(
        model,
        _batch(target),
        families,
        None,
        cfg,
        step=0,
        generator=torch.Generator().manual_seed(seed),
        family_losses=losses,
        endpoint_context=context,
        endpoint_boundary=boundary,
        scalable_runtime=_Runtime(),
        scalable_probe=False,
    )
    assert list(losses) == list(families)
    assert context["spatial_scale"]["groups"] == 2
    assert context["spatial_scale"]["shared_site_relative_l2"] < 1e-14
    return boundary, losses, result, context


def _direct(members, target, context):
    idx = context["query_indices"][0]
    sparse = (members[:, :, idx] - target[:, None, idx]).square().mean()
    dense = _Runtime.spatial_scale(
        members.transpose(-1, -2).reshape(len(target), 2, 3, 256, 256),
        target.transpose(-1, -2).reshape(len(target), 3, 256, 256),
    ).mean()
    return sparse, dense


@pytest.mark.parametrize("c,weight", [(1.0, 0.0), (0.94, 0.1)])
def test_three_family_rows_match_monolithic_replay(monkeypatch, c, weight):
    """Exercise shared sites, uneven chunks, control weights and signed logging."""
    rng = torch.Generator().manual_seed(53)
    target = torch.randn(3, 256**2, 3, dtype=torch.float64, generator=rng)
    model = torch.nn.Linear(3, 3, bias=False).double().eval()
    model.capabilities = SimpleNamespace(structured_grid_required=False, generative=True)
    with torch.no_grad():
        model.weight.copy_(torch.eye(3))
    seed = 3200
    # Mock aligned random features, retaining a real parameter VJP over all sites.
    views = {_conditional_draw_seed(seed, j): a * target for j, a in enumerate((0.6, 1.3))}

    def rollout(model, batch, *, generator, **kwargs):
        assert batch.target_fields is None and batch.metadata["_spatial_fast_clamp"]
        values = views[generator.initial_seed()]
        if "_rff_rows" in batch.metadata:
            n, rows = batch.metadata["_rff_rows"]
            assert n == len(target)
            values = values[rows]
        return model(values.gather(1, batch.metadata["query_indices"][..., None].expand(-1, -1, 3)))

    for module in (spatial_scale, post_training):
        monkeypatch.setattr(module, "differentiable_reconstruction", rollout)
    boundary, losses, result, context = _objective(model, target, seed, c=c, weight=weight)
    outputs = torch.stack([model(v) for v in views.values()], dim=1)
    sparse, dense = _direct(outputs, target, context)
    raw = result.component_results["multiscale_spectrum.spatial_scale"].scalar_loss
    assert raw.item() < 0
    torch.testing.assert_close(raw, dense)
    expected = (sparse, c * (1.5 * sparse + weight * 0.35 * dense), 2 * sparse)
    torch.testing.assert_close(torch.stack(list(losses.values())), torch.stack(expected))
    gradients = [
        torch.autograd.grad(v, model.weight, retain_graph=True)[0].flatten() for v in expected
    ]
    actual = boundary.rows(list(losses.values()), list(model.parameters()), chunk_size=1)
    torch.testing.assert_close(actual, torch.stack(gradients), rtol=1e-11, atol=1e-12)
    history = post_training._component_history_report(result)
    pieces = result.diagnostics["families"]["multiscale_spectrum"]["score_breakdown"]
    assert sum(part["score"].item() for part in pieces.values()) == pytest.approx(
        expected[1].item()
    )
    contribution = history[
        "coherence_component/multiscale_spectrum/spatial_scale/weighted_contribution"
    ]
    assert contribution == pytest.approx(c * weight * 0.35 * dense.item())


def test_latent_reuses_native_draws_and_preserves_stage1(tmp_path):
    """Check grid model gradients against an uncheckpointed two-member replay."""
    torch.manual_seed(4)
    path = tmp_path / "stage1.pt"
    options = {
        "num_fields": 3,
        "logical_shape": (256, 256),
        "latent_channels": 2,
        "autoencoder_channels": 3,
        "velocity_width": 4,
        "velocity_depth": 2,
    }
    stage1 = LatentFlowModel(**options)
    torch.save(
        {"model_name": "latent_fm", "model_config": {"stage": 1}, "model": stage1.state_dict()},
        path,
    )
    model = LatentFlowModel(**options, stage=2, stage1_checkpoint=str(path)).eval()
    set_trainable_scope(
        model, {"scope": "named_modules", "modules": ["condition_encoder", "velocity"]}
    )
    assert all(not p.requires_grad for p in model.autoencoder.parameters())
    model.rollout_checkpointing = model.rollout_native_endpoint_reuse = True
    seed = 42
    target = torch.randn(3, 256**2, 3)
    calls = []
    hook = model.condition_encoder.register_forward_hook(lambda *_: calls.append(1))
    boundary, losses, _, context = _objective(model, target, seed)
    hook.remove()
    assert len(calls) == 2
    params = [p for p in model.parameters() if p.requires_grad]
    actual = boundary.rows([losses["multiscale_spectrum"]], params, chunk_size=1)[0]
    model.rollout_checkpointing = False
    inputs = replace(_batch(target), target_fields=None)
    members = torch.stack(
        [
            model.differentiable_reconstruct(
                inputs,
                steps=2,
                generator=torch.Generator().manual_seed(_conditional_draw_seed(seed, i)),
            )
            for i in range(2)
        ],
        dim=1,
    )
    torch.testing.assert_close(torch.stack(context["native_members"], dim=1), members)
    sparse, dense = _direct(members, target, context)
    expected = 0.94 * (1.5 * sparse + 0.1 * 0.35 * dense)
    torch.testing.assert_close(losses["multiscale_spectrum"], expected)
    gradients = torch.cat([g.flatten() for g in torch.autograd.grad(expected, params)])
    torch.testing.assert_close(actual, gradients, rtol=1e-4, atol=5e-7)


def test_dense_and_sparse_gl_share_random_features_and_gradients():
    torch.manual_seed(77)
    config = _small_core_config(2)
    config.pop("model_name")
    config.pop("coord_dim")
    config.update(prior="rff", rff_features=16, rff_lengthscale=0.15)
    model = GLRbfCQ(
        coordinate_dim=2,
        num_fields=3,
        logical_shape=(8, 8),
        rollout_checkpointing=True,
        rollout_context_cache="static_features",
        **config,
    ).eval()
    x = torch.rand(4, 64, 2)
    batch = ObservationBatch(
        obs_coords=x[:, :12],
        obs_values=torch.randn(4, 12, 1),
        obs_field_ids=torch.arange(12).expand(4, -1) % 3,
        obs_valid_mask=torch.ones(4, 12, dtype=torch.bool),
        query_coords=x,
        query_valid_mask=torch.ones(4, 64, dtype=torch.bool),
        target_fields=torch.randn(4, 64, 3),
        sample_ids=("a", "b", "c", "d"),
        obs_indices=torch.arange(12).expand(4, -1),
        logical_shapes=((8, 8),) * 4,
        metadata={"query_indices": torch.arange(64).expand(4, -1)},
    )
    idx = torch.arange(0, 64, 2)
    dense = spatial_scale._chunk_inputs(batch, 1, 3)
    assert dense.target_fields is None and dense.sample_ids == ("b", "c")
    sparse = subset_query_batch(batch, len(idx), indices=idx, generator=torch.Generator())

    def evaluate(inputs):
        return differentiable_reconstruction(
            model,
            replace(inputs, target_fields=None),
            steps=2,
            solver="euler",
            generator=torch.Generator().manual_seed(123),
            observation_config={"mode": "endpoint_smooth", "final_clamp": True},
        )

    a, b = evaluate(dense)[:, idx], evaluate(sparse)[1:3]
    torch.testing.assert_close(a, b, rtol=2e-5, atol=2e-6)
    da, db = [
        torch.autograd.grad(y.square().mean(), model.parameters(), allow_unused=True)
        for y in (a, b)
    ]
    torch.testing.assert_close(da, db, rtol=1e-4, atol=2e-6)
