"""Applicable coherence only; no physics context in data-driven losses."""

import pytest
import torch
from test_canonical_extension_numerics import case_module
from test_canonical_extension_training import engineering_dataset


def test_ks_auxiliary_uses_single_field_variants_and_detached_training_reference(tmp_path):
    Aux = case_module("canonical_extension", "auxiliary").CanonicalAuxiliary
    Data = case_module("canonical_extension", "training_data").CanonicalData
    data = Data(engineering_dataset(tmp_path, "ks"), case="ks", engineering_only=True)
    settings = {
        "ks_lag_steps": [1, 3],
        "ks_band_edges": [0.05, 0.5, 1.0, 2.0],
        "ks_floor": 1e-15,
        "ks_support_fraction": 1e-10,
        "ks_spatial_grid": 32,
        "ks_topology_slices": 3,
        "brusselator_grid": 32,
    }
    aux = Aux(data, settings)
    batch = data.training_batch(3, seed=11)
    batch.target_fields.requires_grad_(True)
    prediction = (
        batch.target_fields.detach() + 0.1 * torch.randn_like(batch.target_fields)
    ).requires_grad_(True)
    names = ("A", "B_SF", "B_SF_lag", "B_SF_band", "C")
    parts = aux.terms(prediction, batch, names, split="train")
    assert set(parts) == set(names)
    torch.testing.assert_close(parts["B_SF"], 0.5 * (parts["B_SF_lag"] + parts["B_SF_band"]))
    sum(parts.values()).backward()
    assert (
        prediction.grad is not None
        and torch.isfinite(prediction.grad).all()
        and prediction.grad.norm() > 0
    )
    assert batch.target_fields.grad is None
    batch.metadata["sample_context"]["physics"] = {
        "temporal_derivative": torch.full_like(prediction, float("nan"))
    }
    again = aux.terms(prediction, batch, names, split="train")
    for key in parts:
        torch.testing.assert_close(parts[key], again[key])
    with pytest.raises(ValueError, match="not applicable"):
        aux.terms(prediction, batch, ("B",), split="train")
    with pytest.raises(ValueError, match="training"):
        aux.terms(prediction, batch, names, split="test")
    data.close()


def test_brusselator_true_cross_field_terms_and_pde_context_are_separated(tmp_path):
    Aux = case_module("canonical_extension", "auxiliary").CanonicalAuxiliary
    Data = case_module("canonical_extension", "training_data").CanonicalData
    data = Data(
        engineering_dataset(tmp_path, "brusselator"),
        case="brusselator",
        engineering_only=True,
        sensors=8,
    )
    aux = Aux(data, {"brusselator_grid": 32})
    batch = data.training_batch(3, seed=11)
    batch.target_fields.requires_grad_(True)
    pred = (
        batch.target_fields.detach() + 0.1 * torch.randn_like(batch.target_fields)
    ).requires_grad_(True)
    parts = aux.terms(pred, batch, ("A", "B", "C", "PDE"), split="train")
    assert set(parts) == {"A", "B", "C", "PDE"}
    sum(parts.values()).backward()
    assert torch.isfinite(pred.grad).all() and pred.grad.norm() > 0
    assert batch.target_fields.grad is None
    batch.metadata["sample_context"]["physics"]["temporal_derivative"].fill_(float("nan"))
    again = aux.terms(pred, batch, ("A", "B", "C"), split="train")
    for key in again:
        torch.testing.assert_close(parts[key], again[key])
    with pytest.raises(ValueError, match="not applicable"):
        aux.terms(pred, batch, ("B_SF",), split="train")
    data.close()
