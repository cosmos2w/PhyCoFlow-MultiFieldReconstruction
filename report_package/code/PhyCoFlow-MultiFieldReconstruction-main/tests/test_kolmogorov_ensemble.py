"""Ensemble-size sensitivity changes coherence grouping, not optimizer exposure."""

from dataclasses import replace

import pytest
import torch
from test_kolmogorov_family_posttrain import tiny_experiment
from test_kolmogorov_physics import load_case_module


def test_grouped_coherence_matches_manual_losses_and_full_prediction_gradients(
    tmp_path, monkeypatch
):
    exp, _, settings = tiny_experiment(tmp_path, monkeypatch)
    family = load_case_module("scale_family").FamilyExperiment(
        exp,
        settings,
        regime="coherence",
        factors={"support": "full", "coherence": "complex", "power": False, "bands": True},
        profile="group_fixture",
    )
    grouped = load_case_module("scale_ensemble").grouped_terms
    batch = exp.data.training_batch(8, seed=78123)
    batch.metadata.pop("sample_context")  # No PDE labels needed by any grouping.
    prediction = (
        0.8 * batch.target_fields + 0.03 * torch.randn_like(batch.target_fields)
    ).requires_grad_()
    for size in (4, 8):
        actual = grouped(family.aux(), prediction, batch, ("A", "B", "C"), ensemble_size=size)
        parts = [
            family.aux().terms(
                prediction[i : i + size],
                replace(batch, target_fields=batch.target_fields[i : i + size]),
                ("A", "B", "C"),
            )
            for i in range(0, 8, size)
        ]
        expected = {
            name: torch.stack([part[name] for part in parts]).mean() for name in ("A", "B", "C")
        }
        for name, value in expected.items():
            torch.testing.assert_close(actual[name], value, rtol=0, atol=0)
        (actual_gradient,) = torch.autograd.grad(
            sum(actual.values()), prediction, retain_graph=True
        )
        (expected_gradient,) = torch.autograd.grad(
            sum(expected.values()), prediction, retain_graph=True
        )
        torch.testing.assert_close(actual_gradient, expected_gradient, rtol=0, atol=0)
        assert torch.isfinite(actual_gradient).all()
    with pytest.raises(ValueError, match="ensemble"):
        grouped(family.aux(), prediction, batch, ("B",), ensemble_size=3)
    with pytest.raises(ValueError, match="A/B/C"):
        grouped(family.aux(), prediction, batch, ("PDE",), ensemble_size=4)


def test_checkpointed_forward_preserves_joint_ensemble_gradients_and_randomness(
    tmp_path, monkeypatch
):
    exp, _, settings = tiny_experiment(tmp_path, monkeypatch)
    family = load_case_module("scale_family").FamilyExperiment(
        exp,
        settings,
        regime="coherence",
        factors={"support": "full", "coherence": "complex", "power": False, "bands": True},
        profile="checkpoint_fixture",
    )
    module = load_case_module("scale_ensemble")
    batch = exp.data.training_batch(8, seed=90324)
    outcomes = []
    for recompute in (False, True):
        model = family.model().train()
        prediction, native = module.ensemble_forward(
            exp, model, batch, step=7, checkpoint_microbatches=recompute
        )
        raw = module.grouped_terms(
            family.aux(), prediction, batch, ("A", "B", "C"), ensemble_size=8
        )
        mse = (prediction - batch.target_fields).square().mean()
        objective = mse + 0.1 * native + sum(raw.values()) / 3
        objective.backward()
        outcomes.append(
            (
                prediction.detach(),
                native.detach(),
                objective.detach(),
                [parameter.grad.clone() for parameter in model.parameters()],
                torch.get_rng_state().clone(),
            )
        )
    for left, right in zip(outcomes[0][:3], outcomes[1][:3]):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    for left, right in zip(outcomes[0][3], outcomes[1][3]):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    assert torch.equal(outcomes[0][4], outcomes[1][4])
    assert torch.isfinite(outcomes[1][2])
    for size in (4, 8):
        raw = module.grouped_terms(
            family.aux(), outcomes[0][0], batch, ("A", "C"), ensemble_size=size
        )
        if size == 4:
            smaller = raw
        else:
            for name in ("A", "C"):
                torch.testing.assert_close(raw[name], smaller[name], rtol=2e-6, atol=1e-7)


def test_ensemble_child_matches_manual_updates_and_resumes_with_equal_exposure(
    tmp_path, monkeypatch
):
    import json

    exp, canonical, settings = tiny_experiment(tmp_path, monkeypatch)
    family = load_case_module("scale_family").FamilyExperiment(
        exp,
        settings,
        regime="coherence",
        factors={"support": "full", "coherence": "complex", "power": False, "bands": True},
        profile="donor",
    )
    scales = family.calibration()
    module = load_case_module("scale_ensemble")
    parent_hash = canonical.file_sha256(exp.output / "Base/best.pt")
    child = module.EnsembleExperiment(
        exp,
        family_profile="donor",
        ensemble_size=8,
        optimizer_batch_size=8,
        weights={"Data": 0, "B": 0.1},
        profile="ensemble_resume",
    )
    assert child.calibration() == scales
    partial = child.train_child("B", max_updates=1)
    assert partial["step"] == 1 and partial["examples_seen"] == 8
    result = child.train_child("B")
    assert result["steps"] == 2 and result["examples_seen"] == 16
    model = family.model().train()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=settings["lr"], weight_decay=exp.cfg["weight_decay"]
    )
    for step in range(2):
        batch = exp.data.training_batch(8, seed=exp.cfg["seed"] + 200000 + step)
        prediction, native = module.ensemble_forward(
            exp, model, batch, step=step, checkpoint_microbatches=False
        )
        raw = family.aux().terms(prediction, batch, ("B",))["B"]
        loss = (
            (prediction - batch.target_fields).square().mean()
            + exp.cfg["native_retention"] * native
            + 0.1 * (scales["B"] * raw)
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), exp.cfg["grad_clip"], error_if_nonfinite=True
        )
        optimizer.step()
    actual = torch.load(child.output / "B_w0.1/last.pt", weights_only=True)["model_state"]
    assert all(torch.equal(actual[key], value) for key, value in model.state_dict().items())
    history = json.loads((child.output / "B_w0.1/history.json").read_text())
    assert all(len(row["sample_ids"]) == len(set(row["sample_ids"])) == 8 for row in history)
    assert canonical.file_sha256(exp.output / "Base/best.pt") == parent_hash
    with pytest.raises(ValueError, match="protocol"):
        module.EnsembleExperiment(
            exp,
            family_profile="donor",
            ensemble_size=4,
            optimizer_batch_size=8,
            weights={"Data": 0, "B": 0.1},
            profile="ensemble_resume",
        )


def test_matched_data_control_is_identical_across_statistical_group_sizes(tmp_path, monkeypatch):
    import json

    exp, _, settings = tiny_experiment(tmp_path, monkeypatch)
    family = load_case_module("scale_family").FamilyExperiment(
        exp,
        settings,
        regime="coherence",
        factors={"support": "full", "coherence": "complex", "power": False, "bands": True},
        profile="donor_data",
    )
    family.calibration()
    module = load_case_module("scale_ensemble")
    results = []
    for size in (4, 8):
        child = module.EnsembleExperiment(
            exp,
            family_profile="donor_data",
            ensemble_size=size,
            optimizer_batch_size=8,
            weights={"Data": 0},
            profile=f"data_ensemble{size}",
        )
        child.train_child("Data")
        checkpoint = torch.load(child.output / "Data/last.pt", weights_only=True)["model_state"]
        history = json.loads((child.output / "Data/history.json").read_text())
        results.append((checkpoint, history))
    assert all(torch.equal(value, results[1][0][key]) for key, value in results[0][0].items())
    for left, right in zip(results[0][1], results[1][1]):
        assert left["sample_ids"] == right["sample_ids"]
        assert left["examples_seen"] == right["examples_seen"]
        assert left["mse"] == right["mse"] and left["native"] == right["native"]
        assert left["auxiliary"] == right["auxiliary"] == {}
