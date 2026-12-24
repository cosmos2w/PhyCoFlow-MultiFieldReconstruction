"""A filtered source binds imported weights and the endpoint used by training."""

import json

import pytest
import torch
from test_canonical_extension_numerics import case_module
from test_canonical_sampler import source_experiment


def aligned_source(tmp_path):
    source = source_experiment(tmp_path)
    Post = case_module("canonical_extension", "post").CanonicalPost
    Post(
        source,
        {"steps": 2, "lr": 0.0001, "validate_every": 1, "checkpoint_every": 1},
        profile="alignment_v1",
    ).train_child("Data", 0)
    return source


def test_import_binds_filter_and_preserves_completed_alignment_weights(tmp_path):
    module = case_module("canonical_filtered", "experiment")
    endpoint = case_module("canonical_filtered", "endpoint").filtered_endpoint
    source = aligned_source(tmp_path)
    checkpoint = source.output / "alignment_v1/Data/best.pt"
    original = checkpoint.read_bytes()
    try:
        imported = module.import_filtered_alignment(source, tmp_path / "filtered", grid=8)
        parent = source.load_model(checkpoint)
        model = imported.load_model(imported.output / "Base/best.pt")
        for name, value in parent.state_dict().items():
            torch.testing.assert_close(model.state_dict()[name], value, atol=0, rtol=0)
        batch = source.data.training_batch(4, seed=321)
        expected = endpoint(parent, batch, source.reconstruct(parent, batch, seed=444), grid=8)
        torch.testing.assert_close(
            imported.reconstruct(model, batch, seed=444), expected, atol=0, rtol=0
        )
        record = json.loads((imported.output / "Base/complete.json").read_text())
        assert record["steps"] == 0 and record["origin"]["spent_alignment_updates"] == 2
        assert record["origin_kind"] == "authenticated_filtered_alignment_import"
        assert imported.config_hash != source.config_hash
        assert (
            module.import_filtered_alignment(source, tmp_path / "filtered", grid=8).config_hash
            == imported.config_hash
        )
        assert checkpoint.read_bytes() == original
    finally:
        source.data.close()


def test_import_rejects_relabelled_import_receipt(tmp_path):
    module = case_module("canonical_filtered", "experiment")
    source = aligned_source(tmp_path)
    try:
        imported = module.import_filtered_alignment(source, tmp_path / "filtered", grid=8)
        path = imported.output / "Base/complete.json"
        record = json.loads(path.read_text())
        record["origin_kind"] = "newly_trained_source"
        path.write_text(json.dumps(record))
        with pytest.raises(ValueError, match="identity"):
            module.import_filtered_alignment(source, tmp_path / "filtered", grid=8)
    finally:
        source.data.close()


def test_incomplete_alignment_and_changed_filter_are_rejected(tmp_path):
    module = case_module("canonical_filtered", "experiment")
    source = aligned_source(tmp_path)
    try:
        path = source.output / "alignment_v1/Data/complete.json"
        original = path.read_bytes()
        record = json.loads(original)
        record["complete"] = False
        path.write_text(json.dumps(record))
        with pytest.raises(ValueError, match="identity"):
            module.import_filtered_alignment(source, tmp_path / "rejected", grid=8)
        assert not (tmp_path / "rejected").exists()
        path.write_bytes(original)
        imported = module.import_filtered_alignment(source, tmp_path / "filtered", grid=8)
        saved = (imported.output / "Base/best.pt").read_bytes()
        with pytest.raises(ValueError, match="identity"):
            module.import_filtered_alignment(source, tmp_path / "filtered", grid=4)
        assert (imported.output / "Base/best.pt").read_bytes() == saved
    finally:
        source.data.close()


def test_filtered_post_training_resumes_exactly_and_evaluates_native_physics(tmp_path):
    module = case_module("canonical_filtered", "experiment")
    Post = case_module("canonical_extension", "post").CanonicalPost
    evaluate = case_module("canonical_extension", "evaluation").evaluate_checkpoint
    source = aligned_source(tmp_path)
    original = (source.output / "alignment_v1/Data/best.pt").read_bytes()
    settings = {"steps": 2, "lr": 0.0001, "validate_every": 1, "checkpoint_every": 1}
    try:
        resumed = module.import_filtered_alignment(source, tmp_path / "resumed", grid=8)
        assert not Post(resumed, settings).train_child("Data", 0, max_updates=1)["complete"]
        resumed = module.import_filtered_alignment(source, tmp_path / "resumed", grid=8)
        assert Post(resumed, settings).train_child("Data", 0)["complete"]
        continuous = module.import_filtered_alignment(source, tmp_path / "continuous", grid=8)
        assert Post(continuous, settings).train_child("Data", 0)["complete"]
        states = [
            torch.load(exp.output / "post_v1/Data/resume.pt", weights_only=False)
            for exp in (resumed, continuous)
        ]
        for name, value in states[0]["model_state"].items():
            torch.testing.assert_close(value, states[1]["model_state"][name], atol=0, rtol=0)
        report = evaluate(
            resumed,
            "post_v1/Data/best.pt",
            tmp_path / "evaluation.json",
            split="validation",
            draws=1,
            frames=[1],
        )
        assert report["complete"] and len(report["rows"]) == 1
        assert "v_gradient_error" in report["rows"][0]["metrics"]
        assert (source.output / "alignment_v1/Data/best.pt").read_bytes() == original
    finally:
        source.data.close()
