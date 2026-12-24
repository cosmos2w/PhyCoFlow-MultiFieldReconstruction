"""Acceleration must preserve the repository's exact forward values and gradients."""

import pytest
import torch
from test_kolmogorov_physics import load_case_module

from phycoflow_reconstruction.coherence.families.topology.betti_curves import betti_curves


@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize("kind", ["random", "ties", "constant"])
def test_compiled_betti_pairing_matches_reference_forward_and_straight_through_gradient(
    periodic, kind
):
    module = load_case_module("fast_topology")
    torch.manual_seed(190)
    x = torch.randn(16, 16, dtype=torch.float64)
    if kind == "ties":
        x = x.round()
    if kind == "constant":
        x = x * 0 + 1
    a = x.clone().requires_grad_()
    b = x.clone().requires_grad_()
    levels = torch.tensor([-0.8, 0.0, 0.2, 0.5, 1.0, 1.5], dtype=x.dtype)
    slow = betti_curves(a, levels, (0, 1), sharpness=12, periodic=periodic)
    fast = module.fast_betti_curves(b, levels, (0, 1), sharpness=12, periodic=periodic)
    for d in (0, 1):
        torch.testing.assert_close(slow[d], fast[d], atol=1e-12, rtol=1e-12)
    sum(v.square().sum() for v in slow.values()).backward()
    sum(v.square().sum() for v in fast.values()).backward()
    torch.testing.assert_close(a.grad, b.grad, atol=1e-11, rtol=1e-11)


def test_accelerated_family_preserves_self_mutual_losses_and_gradients():
    from phycoflow_reconstruction.coherence.families.topology.family import TopologyFamily
    from phycoflow_reconstruction.contracts import DataSpec
    from phycoflow_reconstruction.data.normalization import FieldNormalizer

    module = load_case_module("fast_topology")
    config = {
        "geometry": {"grid_shape": [16, 16], "periodic": True, "neighbors": 1},
        "filtration": {"dimensions": [0, 1], "smoothing_sigma": 0.8},
        "components": {"self": {"enabled": True}, "mutual": {"enabled": True, "lines": 1}},
    }
    spec = DataSpec(("u", "v", "p"), ("1", "1", "1"), 2, (16, 16))
    normalizer = FieldNormalizer.identity(3)
    slow = TopologyFamily(config, spec, normalizer)
    fast = module.FastTopologyFamily(config, spec, normalizer)
    axis = torch.arange(16, dtype=torch.float32)
    coordinates = torch.stack(torch.meshgrid(axis, axis, indexing="ij"), -1).reshape(1, -1, 2)
    torch.manual_seed(28)
    reference = torch.randn(2, 256, 3)
    a = torch.randn_like(reference).requires_grad_()
    b = a.detach().clone().requires_grad_()
    kwargs = {"coordinates": coordinates.expand(2, -1, -1)}
    left, right = slow(a, reference, **kwargs), fast(b, reference, **kwargs)
    torch.testing.assert_close(left.scalar_loss, right.scalar_loss)
    left.scalar_loss.backward()
    right.scalar_loss.backward()
    torch.testing.assert_close(a.grad, b.grad)
