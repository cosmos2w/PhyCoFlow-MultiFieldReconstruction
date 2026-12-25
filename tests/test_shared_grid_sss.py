"""Shared coordinate and grouped Scale paths preserve values and VJPs."""

"""Check the shared coordinate trunk and the retained State projection contract."""
from dataclasses import replace
import torch

from phycoflow_reconstruction.contracts import ObservationBatch
from phycoflow_reconstruction.models.deterministic.deeponet import SparseDeepONet
from phycoflow_reconstruction.models.operators.mimonet import MIMONetOperator
from phycoflow_reconstruction.coherence.increment_scale import (
    fit_increment_scales,
    rectangular_increment_geometry,
    sampled_increment_scale,
)
from phycoflow_reconstruction.coherence.query_runtime import score
from phycoflow_reconstruction.coherence.query_sampling import (
    ConditionQueryGroups,
    SharedQuerySampler,
)


def test_expanded_coordinate_trunks():
    torch.manual_seed(47)
    fields = ["T", "p"]
    batch = ObservationBatch(
        obs_coords=torch.rand(4, 3, 2),
        obs_values=torch.rand(4, 3, 1),
        obs_field_ids=torch.zeros(4, 3, dtype=torch.long),
        obs_valid_mask=torch.ones(4, 3, dtype=torch.bool),
        query_coords=torch.rand(1, 17, 2).expand(4, -1, -1),
        query_valid_mask=torch.ones(4, 17, dtype=torch.bool),
        target_fields=None,
        sample_ids=("one", "two", "three", "four"),
    )
    assert batch.to("cpu").query_coords.stride(0) == 0
    for model in (
        SparseDeepONet(2, 2, width=12, basis_dim=6),
        MIMONetOperator(
            2, 2, fields, ["T"], [3], basis_dim=6, branch_hidden_dim=12, trunk_hidden_dim=12
        ),
    ):
        native = model.forward_batch(batch)
        reference = model.forward_batch(
            replace(batch, query_coords=batch.query_coords.contiguous())
        )
        torch.testing.assert_close(native, reference, atol=2e-7, rtol=1e-5)
        cotangent = torch.randn_like(native)
        native_grad = torch.autograd.grad(native, tuple(model.parameters()), cotangent)
        ref_grad = torch.autograd.grad(reference, tuple(model.parameters()), cotangent)
        for actual, expected in zip(native_grad, ref_grad, strict=True):
            torch.testing.assert_close(actual, expected, atol=2e-6, rtol=3e-5)


def test_balanced_increment_query_groups():
    torch.manual_seed(47)
    coordinates = torch.cartesian_prod(torch.arange(4), torch.arange(4)).double()
    geometry = rectangular_increment_geometry(coordinates, ((1.0, 0.0), (0.0, 1.0)))
    reference = torch.randn(67, len(coordinates), 5)
    scales = fit_increment_scales((reference,), geometry)
    prediction = torch.randn_like(reference, requires_grad=True)
    groups = ConditionQueryGroups(
        tuple(
            SharedQuerySampler(("CH4", "CO", "T", "U_1", "p"), seed=47 + i, epsilon=1.0).draw()
            for i in range(8)
        )
    )
    context = {
        "_increment_observer": (geometry, scales, "synthetic"),
        "scoring_mode": "deterministic",
        "_capture_score_components": True,
    }
    actual, _, _ = score(
        "multiscale_spectrum", None, prediction, reference, None, context, groups, {}
    )
    expected = torch.cat(
        [
            sampled_increment_scale(
                prediction[None, index], reference[index], query, geometry, scales, mode="paired"
            )["score"]
            for index, query in groups.slices(len(reference))
        ]
    )
    torch.testing.assert_close(actual.per_sample_cost, expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual.scalar_loss, prediction, retain_graph=True)[0],
        torch.autograd.grad(expected.mean(), prediction)[0],
    )
