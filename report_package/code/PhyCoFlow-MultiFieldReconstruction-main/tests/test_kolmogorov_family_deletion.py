"""Fixed-coefficient deletion controls use the original source and calibration."""

import json

import pytest
import torch
from test_kolmogorov_family_posttrain import tiny_experiment
from test_kolmogorov_physics import load_case_module


def test_deletion_reuses_calibration_and_matches_original_adjusted_weight_updates(
    tmp_path, monkeypatch
):
    exp, canonical, settings = tiny_experiment(tmp_path, monkeypatch)
    family = load_case_module("scale_family")
    factors = {"support": "full", "coherence": "complex", "power": False, "bands": True}
    donor = family.FamilyExperiment(
        exp, settings, regime="coherence", factors=factors, profile="donor"
    )
    scales = donor.calibration()
    before = {
        p: canonical.file_sha256(p)
        for p in (donor.source, donor.output / "calibration.json", donor.output / "protocol.json")
    }
    deletion = load_case_module("scale_family_deletion").DeletionExperiment(
        exp, family_profile="donor", abc_weight=0.1, profile="deletions"
    )
    assert deletion.calibration() == scales
    assert deletion.train_child("AB", max_updates=1)["complete"] is False
    result = deletion.train_child("AB")
    expected_weight = 0.1 * 2 / 3
    assert result["weight"] == expected_weight and result["steps"] == 2
    donor.train_child("AB", expected_weight)
    actual = torch.load(deletion.output / f"AB_w{expected_weight:g}/last.pt", weights_only=True)[
        "model_state"
    ]
    expected = torch.load(donor.output / f"AB_w{expected_weight:g}/last.pt", weights_only=True)[
        "model_state"
    ]
    assert all(torch.equal(actual[k], expected[k]) for k in actual)
    assert any(
        not torch.equal(actual[k], torch.load(donor.source, weights_only=True)["model_state"][k])
        for k in actual
    )
    copied = json.loads((deletion.output / "calibration.json").read_text())
    assert copied["donor_calibration_sha256"] == before[donor.output / "calibration.json"]
    assert copied["post_hash"] == deletion.post_hash
    assert all(canonical.file_sha256(p) == digest for p, digest in before.items())


def test_every_subset_uses_lambda_over_three_without_changing_ABC_anchor(tmp_path, monkeypatch):
    exp, _, settings = tiny_experiment(tmp_path, monkeypatch)
    settings["steps"] = 1
    donor = load_case_module("scale_family").FamilyExperiment(
        exp,
        settings,
        regime="coherence",
        profile="donor",
        factors={"support": "full", "coherence": "complex", "power": False, "bands": True},
    )
    scales = donor.calibration()
    post = load_case_module("scale_family_deletion").DeletionExperiment(
        exp, family_profile="donor", abc_weight=0.1, profile="deletions"
    )
    for arm in ("ABC", "Data", "A", "B", "C", "AB", "AC", "BC"):
        model = donor.model()
        model.train()
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=settings["lr"], weight_decay=exp.cfg["weight_decay"]
        )
        seed = exp.cfg["seed"] + 200000
        torch.manual_seed(seed)
        batch = exp.data.training_batch(exp.cfg["batch_size"], seed=seed)
        prediction = exp.reconstruct(model, batch, seed=1100000)
        loss = (prediction - batch.target_fields).square().mean()
        loss = loss + exp.cfg["native_retention"] * model.training_loss(batch).total
        if arm != "Data":
            raw = donor.aux().terms(prediction, batch, tuple(arm))
            loss = loss + (0.1 / 3) * sum(scales[name] * raw[name] for name in arm)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), exp.cfg["grad_clip"], error_if_nonfinite=True
        )
        optimizer.step()
        result = post.train_child(arm)
        weight = 0 if arm == "Data" else 0.1 if arm == "ABC" else 0.1 * len(arm) / 3
        assert result["weight"] == weight
        name = "Data" if arm == "Data" else f"{arm}_w{weight:g}"
        actual = torch.load(post.output / name / "last.pt", weights_only=True)["model_state"]
        for key, value in model.state_dict().items():
            torch.testing.assert_close(actual[key], value, rtol=1e-5, atol=1e-8)


def test_deletion_refuses_changed_donor_and_unbound_implementation_before_updates(
    tmp_path, monkeypatch
):
    import hashlib

    exp, _, settings = tiny_experiment(tmp_path, monkeypatch)
    donor = load_case_module("scale_family").FamilyExperiment(
        exp,
        settings,
        regime="coherence",
        profile="donor",
        factors={"support": "full", "coherence": "complex", "power": False, "bands": True},
    )
    donor.calibration()
    module = load_case_module("scale_family_deletion")
    post = module.DeletionExperiment(exp, family_profile="donor", abc_weight=0.1, profile="control")
    with pytest.raises(ValueError, match="coefficients"):
        post.train_child("AB", 0.1)
    assert not list(post.output.glob("*/resume.pt"))
    calibration_path = donor.output / "calibration.json"
    calibration = json.loads(calibration_path.read_text())
    calibration["scales"]["A"] *= 2
    calibration_path.write_text(json.dumps(calibration))
    with pytest.raises(ValueError, match="donor"):
        post.train_child("A")
    assert not list(post.output.glob("*/resume.pt"))
    protocol_path = donor.output / "protocol.json"
    protocol = json.loads(protocol_path.read_text())
    protocol["settings"]["implementation_hashes"] = {}
    protocol_path.write_text(json.dumps(protocol))
    calibration["post_hash"] = hashlib.sha256(
        json.dumps(protocol, sort_keys=True).encode()
    ).hexdigest()
    calibration_path.write_text(json.dumps(calibration))
    with pytest.raises(ValueError, match="implementation"):
        module.DeletionExperiment(exp, family_profile="donor", abc_weight=0.1, profile="unbound")
    assert not (exp.output / "unbound").exists()
