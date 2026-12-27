"""Physical invariants independent of the synthetic trainer fixture."""

import h5py
import numpy as np
import pytest
import torch
from helpers.coherence import _base_config, _write_fixture

from phycoflow_reconstruction.coherence.families.topology.persistence import cubical_diagrams
from phycoflow_reconstruction.coherence.increment_position import IncrementPosition
from phycoflow_reconstruction.coherence.increment_scale import (
    increment_differences,
    increment_products,
    rectangular_increment_geometry,
)
from phycoflow_reconstruction.coherence.measures import rectilinear_nodal_weights
from phycoflow_reconstruction.coherence.structured_domain import StructuredDomain
from phycoflow_reconstruction.data.factory import open_field_dataset
from phycoflow_reconstruction.data.sensor_protocols import SensorProtocol, build_observation_batch
from phycoflow_reconstruction.training.increment_observer import prepare_increment_observer


def grid(shape):
    y, x = np.indices(shape, dtype=float)
    return np.stack((x, y), axis=-1)


PLANAR = {"units": "m", "crs": "local", "metric": "euclidean", "placement": "node"}


@pytest.mark.parametrize("stretch", [False, True])
def test_rectilinear_quadrature_and_aligned_increment_parity(stretch):
    valid = np.ones((6, 9), bool)
    xy = grid(valid.shape)
    if stretch:
        xy[..., 1] **= 2
    domain = StructuredDomain.build(xy, valid, **PLANAR)
    mass = rectilinear_nodal_weights(domain.xy, valid.shape)
    torch.testing.assert_close(domain.mass, mass)
    assert mass.sum() == 8 * (25 if stretch else 5)
    old = rectangular_increment_geometry(domain.xy, [[1, 0]], origin_masses=mass)
    new = domain.increments([[1, 0]])
    z = torch.randn(3, len(mass), 2, dtype=torch.double)
    for a, b in zip(old.stencils, new.stencils, strict=True):
        torch.testing.assert_close(a.origin_indices, b.origin_indices)
        torch.testing.assert_close(a.edge_weights, b.edge_weights)
        torch.testing.assert_close(increment_differences(z, a), increment_differences(z, b))


@pytest.mark.parametrize("hole", [True, False])
def test_regional_affine_and_gradient(hole):
    valid = np.ones((7, 9), bool)
    if hole:
        valid[2:5, 3:6] = False
    xy = grid(valid.shape)
    x, y = xy.copy().transpose(2, 0, 1)
    xy[..., 0] += 0.01 * y * y
    xy[..., 1] += 0.01 * x * y
    d = StructuredDomain.build(xy, valid, **PLANAR)
    q = d.xy[d.quads]
    area = (q[..., 0] * q[..., 1].roll(-1, 1) - q[..., 1] * q[..., 0].roll(-1, 1)).sum() / 2
    torch.testing.assert_close(d.mass.sum(), area)
    g = d.increments([[0.3, 0.4], [-0.1, 0.25]])
    design = d.design(g)
    plan = design.plan(1, 2)
    assert plan is design.full()
    assert plan.state_mass.sum().item() == pytest.approx(1)
    z = torch.cat((d.xy, torch.ones(len(d.xy), 1)), 1)
    z[~d.mask.flatten()] = torch.nan
    z.requires_grad_()
    pos = IncrementPosition.build(
        d.xy, plan.edges, {"bins": [7, 8], "locality": 1}, sites=plan.sites, full_geometry=g
    )
    values = increment_products(z[plan.sites], plan.edges, [(0, 0), (0, 1), (2, 2)], position=pos)
    for i, (dx, dy) in enumerate(((0.3, 0.4), (-0.1, 0.25))):
        edge = plan.edges.stencils[i]
        assert (edge.endpoint_weights >= 0).all()
        torch.testing.assert_close(edge.endpoint_weights.sum(1), torch.ones_like(edge.edge_weights))
        ids, _, root = pos.regions[i]
        assert (root == 0).any()
        torch.testing.assert_close(
            root.square(), torch.zeros_like(root).index_add_(0, ids, edge.edge_weights)
        )
        expected = z.new_tensor([dx**2, dx * dy, 0])[:, None] * root
        torch.testing.assert_close(values[:, i], expected, atol=1e-12, rtol=1e-12)
    values.sum().backward()
    assert torch.isfinite(z.grad).all() and not z.grad[~d.mask.flatten()].any()
    assert torch.autograd.gradcheck(
        lambda x: increment_products(x, plan.edges, [(0, 1)], position=pos),
        (z[plan.sites],),
        fast_mode=True,
    )
    a, b, c = (design.plan(0.25, epoch, seed=11) for epoch in (1, 1, 2))
    assert torch.equal(a.state_ids, b.state_ids) and not torch.equal(a.state_ids, c.state_ids)
    assert torch.equal(a.sites, plan.sites) and torch.equal(a.cell_ids, plan.cell_ids)
    sampled = IncrementPosition.build(
        d.xy, a.edges, {"bins": [7, 8], "locality": 1}, sites=a.sites, full_geometry=g
    )
    for first, second in zip(pos.regions, sampled.regions, strict=True):
        torch.testing.assert_close(first[2], second[2])


def test_visible_segments_holes_and_single_row_channel():
    valid = np.ones((9, 13), bool)
    valid[:, 6] = False
    valid[4, 6] = True
    valid[2, 2] = False
    valid[:, 10] = False
    xy = grid(valid.shape)
    d = StructuredDomain.build(xy, valid, weights=valid.astype(float), **PLANAR)
    assert d.describe()["components"] == 2
    edge = d.increments([[3, 0]]).stencils[0]
    points = d.xy[edge.origin_indices]
    assert (points[:, 0] < 7).all()
    assert ((points[:, 0] < 4) | (points[:, 1] == 4)).all()
    assert not ((points[:, 0] < 2) & (points[:, 1] == 2)).any()
    assert ((points[:, 0] == 5) & (points[:, 1] == 4)).any()
    with pytest.raises(ValueError, match="no admissible"):
        d.increments([[11, 0]])
    pytest.importorskip("gudhi")
    image = torch.ones((1, *valid.shape), requires_grad=True)
    diagrams = cubical_diagrams(image, periodic=False, valid_mask=d.mask)[0]
    assert len(diagrams[0].essential) == 2 and len(diagrams[1].essential) == 1
    assert not diagrams[1].finite.numel()
    image = image.detach()
    image[0, 5, 2] = 3
    image.requires_grad_()
    diagram = cubical_diagrams(image, periodic=False, valid_mask=d.mask)[0][1]
    assert len(diagram.essential) == 1 and len(diagram.finite) == 1
    diagram.finite.sum().backward()
    assert image.grad[0, 5, 2] == 1 and not image.grad[0, ~d.mask].any()


def test_reject_unusable_domains():
    valid = np.ones((3, 4), bool)
    xy = grid(valid.shape)
    for opts in (
        {"metric": "geographic"},
        {"units": "degree"},
        {"placement": "cell"},
        {"crs": "EPSG:4326"},
    ):
        with pytest.raises(ValueError):
            StructuredDomain.build(xy, valid, **(PLANAR | opts))
    for bad in (valid.T, valid[None], ~valid, valid.astype(int)):
        with pytest.raises(ValueError):
            StructuredDomain.build(xy, bad, **PLANAR)
    with pytest.raises(ValueError, match="Jacobian"):
        StructuredDomain.build(xy[::-1], valid, **PLANAR)
    valid[:, 1:3] = False
    with pytest.raises(ValueError, match="positive physical"):
        StructuredDomain.build(xy, valid, **PLANAR)


def test_invalid_storage_and_frozen_operator(tmp_path):
    path = tmp_path / "data.h5"
    _write_fixture(path)
    config = _base_config(path)
    config["dataset"].update(
        coordinate_dim=2,
        physical_measure=dict(PLANAR, provider="structured_domain", colocated=True),
    )
    config["coherence"] = {
        "scalable_anchored_coherence": {"increment_displacements": [[0.2, 0.1]]},
        "families": {"multiscale_spectrum": {}},
    }
    valid = np.ones((4, 4), bool)
    valid[1, 1] = False
    with h5py.File(path, "r+") as h:
        h["sss_geometry/valid"] = valid
        h["sss_geometry/area"] = valid.astype(float)
    for sentinel in (np.nan, 1e35):
        with h5py.File(path, "r+") as h:
            h["fields"][:, :, 5] = sentinel
        ds = open_field_dataset(config["dataset"])
        try:
            item = ds[0]
            batch = build_observation_batch(
                [item], SensorProtocol(name="random_uniform", field_counts={"u": 15})
            )
            assert not (batch.obs_indices == 5).any()
            assert torch.isfinite(item.values).all() and not item.values[5].any()
            if np.isnan(sentinel):
                clean = item.values
            else:
                assert torch.equal(item.values, clean)
                prepare_increment_observer(ds, config, "cpu", tmp_path / "fit.pt")
        finally:
            ds.close()
    config["dataset"]["physical_measure"]["crs"] = "another frame"
    ds = open_field_dataset(config["dataset"])
    try:
        with pytest.raises(ValueError, match="identity mismatch"):
            prepare_increment_observer(ds, config, "cpu", tmp_path / "fit.pt")
    finally:
        ds.close()


def test_projected_geometry_keeps_model_coordinates_and_checks_masks(tmp_path):
    path = tmp_path / "data.h5"
    _write_fixture(path)
    cfg = _base_config(path)["dataset"]
    cfg.update(
        coordinate_dim=2,
        physical_measure=dict(PLANAR, provider="structured_domain", colocated=True),
    )
    with h5py.File(path, "r+") as f:
        f["coordinates"].attrs["units"] = "degrees"
        f["sss_geometry/valid"] = np.ones((4, 4), bool)
    with pytest.raises(ValueError, match="angular"):
        open_field_dataset(cfg)
    with h5py.File(path, "r+") as f:
        f["sss_geometry/xy"] = grid((4, 4)) * 100
        f["fields"][0, 0, 0] = np.nan
    ds = open_field_dataset(cfg)
    try:
        assert ds.domain.xy[1, 0] == 100 and ds.raw_spatial_coords[1, 0] == 1
        with pytest.raises(ValueError, match="missing measurement"):
            ds[0]
    finally:
        ds.close()
    with h5py.File(path, "r+") as f:
        del f["sss_geometry/valid"]
        f["sss_geometry/valid"] = np.ones((2, 4, 4), bool)
    with pytest.raises(ValueError, match="changing masks"):
        open_field_dataset(cfg)


def test_long_lag_and_operator_cache_integrity(tmp_path):
    valid = np.ones((4, 51), bool)
    valid[:, 25] = False
    domain = StructuredDomain.build(grid(valid.shape), valid, **PLANAR)
    edge = domain.increments([[20, 0]]).stencils[0]
    assert len(edge.origin_indices) == 40
    assert ((edge.origin_indices % 51 < 5) | (edge.origin_indices % 51 >= 26)).all()

    path = tmp_path / "data.h5"
    _write_fixture(path)
    config = _base_config(path)
    config["dataset"].update(
        coordinate_dim=2,
        physical_measure=dict(PLANAR, provider="structured_domain", colocated=True),
    )
    config["coherence"] = {
        "scalable_anchored_coherence": {
            "increment_displacements": [[0.5, 0]],
            "increment_position": {"bins": [2, 2], "locality": 1},
        },
        "families": {"multiscale_spectrum": {}},
    }
    mask = np.ones((4, 4), bool)
    mask[1, 1] = False
    with h5py.File(path, "r+") as f:
        f["sss_geometry/valid"] = mask
        f["sss_geometry/area"] = mask.astype(float)
    fit = tmp_path / "frozen.pt"
    ds = open_field_dataset(config["dataset"])
    try:
        prepare_increment_observer(ds, config, "cpu", fit)
        saved = torch.load(fit, weights_only=True)
        saved["operator"]["regions"][0][2][0] += 1
        torch.save(saved, tmp_path / "corrupt.pt")
        with pytest.raises(ValueError, match="identity mismatch"):
            prepare_increment_observer(ds, config, "cpu", tmp_path / "corrupt.pt")
    finally:
        ds.close()
    with h5py.File(path, "r+") as f:
        mask[1, 1] = True
        mask[2, 2] = False
        f["sss_geometry/valid"][:] = mask
        f["sss_geometry/area"][:] = mask.astype(float)
    ds = open_field_dataset(config["dataset"])
    try:
        with pytest.raises(ValueError, match="operator identity mismatch"):
            prepare_increment_observer(ds, config, "cpu", fit)
    finally:
        ds.close()
