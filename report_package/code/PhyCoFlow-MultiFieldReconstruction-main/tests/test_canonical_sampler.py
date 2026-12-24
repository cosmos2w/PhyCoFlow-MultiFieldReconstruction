"""Explicit frozen-weight imports for separately versioned sampler alignment."""

import json

import torch
from test_canonical_extension_numerics import case_module
from test_canonical_extension_training import engineering_dataset


def source_experiment(tmp_path):
    data = case_module("canonical_extension", "training_data").CanonicalData(
        engineering_dataset(tmp_path, "brusselator"),
        case="brusselator",
        device="cpu",
        engineering_only=True,
        sensors=8,
    )
    cfg = {
        "seed": 142,
        "model": {
            "base_channels": 4,
            "channel_multipliers": [1, 2],
            "num_res_blocks": 1,
            "time_embed_dim": 16,
            "attention_levels": [],
            "training_timesteps": 16,
        },
        "sampling_steps": 2,
        "batch_size": 2,
        "validation_limit": 1,
        "native_steps": 1,
        "alignment_steps": 1,
        "native_lr": 0.001,
        "alignment_lr": 0.0001,
        "validate_every": 1,
        "checkpoint_every": 1,
        "warmup_steps": 1,
        "weight_decay": 0.0,
        "grad_clip": 1.0,
        "ema_decay": 0.9,
        "native_retention": 0.1,
    }
    exp = case_module("canonical_extension", "training").CanonicalExperiment(
        cfg, data, tmp_path / "source"
    )
    exp.train_phase("Native")
    exp.train_phase("Base")
    return exp


def test_import_preserves_weights_and_sensors_but_binds_the_new_sampler(tmp_path):
    module = case_module("canonical_sampler", "experiment")
    source = source_experiment(tmp_path)
    original = (source.output / "Base/best.pt").read_bytes()
    imported = module.import_base(source, tmp_path / "sampler4", sampling_steps=4)
    assert imported.config_hash != source.config_hash
    assert imported.cfg["sampling_steps"] == 4 and source.cfg["sampling_steps"] == 2
    model = imported.load_model(imported.output / "Base/best.pt")
    parent = source.load_model(source.output / "Base/best.pt")
    for n, v in parent.state_dict().items():
        torch.testing.assert_close(model.state_dict()[n], v, atol=0, rtol=0)
    batch = source.data.training_batch(2, seed=333)
    model_inputs = case_module("canonical_extension", "model").model_inputs
    expected = parent.differentiable_reconstruct(
        model_inputs(batch), steps=4, generator=torch.Generator(device="cpu").manual_seed(444)
    )
    actual = imported.reconstruct(model, batch, seed=444)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    observed = actual.gather(1, batch.obs_indices[..., None].expand(-1, -1, 2))[:, :, 0:1]
    torch.testing.assert_close(observed, batch.obs_values, atol=0, rtol=0)
    receipt = json.loads((imported.output / "Base/complete.json").read_text())
    assert receipt["origin_kind"] == "authenticated_weight_import"
    assert receipt["steps"] == 0 and receipt["selected_step"] == 0
    assert not (imported.output / "Native").exists()
    assert (source.output / "Base/best.pt").read_bytes() == original
    assert (
        module.import_base(source, tmp_path / "sampler4", sampling_steps=4).config_hash
        == imported.config_hash
    )
    source.data.close()


def test_import_rejects_a_mismatched_source_completion_before_writing(tmp_path):
    import pytest

    module = case_module("canonical_sampler", "experiment")
    source = source_experiment(tmp_path)
    completion = source.output / "Base/complete.json"
    record = json.loads(completion.read_text())
    record["config_hash"] = "incorrect-source-identity"
    completion.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="source.*identity"):
        module.import_base(source, tmp_path / "imported", sampling_steps=4)
    assert not (tmp_path / "imported").exists()
    source.data.close()


def test_import_validates_sampler_and_keeps_output_outside_the_source(tmp_path):
    import pytest

    module = case_module("canonical_sampler", "experiment")
    source = source_experiment(tmp_path)
    for steps in [0, 1, True, 3.5, 17]:
        with pytest.raises(ValueError, match="sampler"):
            module.import_base(source, tmp_path / "invalid", sampling_steps=steps)
        assert not (tmp_path / "invalid").exists()
    for output in [source.output, source.output / "nested", tmp_path]:
        with pytest.raises(ValueError, match="separate"):
            module.import_base(source, output, sampling_steps=4)
    source.data.close()


def test_existing_import_rejects_incomplete_receipt_and_changed_weights(tmp_path):
    import pytest

    module = case_module("canonical_sampler", "experiment")
    source = source_experiment(tmp_path)
    imported = module.import_base(source, tmp_path / "sampler4", sampling_steps=4)
    p = imported.output / "Base/complete.json"
    original = p.read_bytes()
    r = json.loads(original)
    r["complete"] = False
    p.write_text(json.dumps(r))
    with pytest.raises(ValueError, match="imported.*identity"):
        module.import_base(source, tmp_path / "sampler4", sampling_steps=4)
    p.write_bytes(original)
    model_path = imported.output / "Base/best.pt"
    state = torch.load(model_path, weights_only=False)
    state["model_state"][next(iter(state["model_state"]))].add_(1)
    torch.save(state, model_path)
    with pytest.raises(ValueError, match="imported.*identity"):
        module.import_base(source, tmp_path / "sampler4", sampling_steps=4)
    source.data.close()


def test_imported_source_alignment_resumes_exactly_and_evaluates_full_fields(tmp_path):
    module = case_module("canonical_sampler", "experiment")
    Post = case_module("canonical_extension", "post").CanonicalPost
    evaluate = case_module("canonical_extension", "evaluation").evaluate_checkpoint
    source = source_experiment(tmp_path)
    original = (source.output / "Base/best.pt").read_bytes()
    settings = {"steps": 2, "lr": 0.0001, "validate_every": 1, "checkpoint_every": 1}
    first = module.import_base(source, tmp_path / "resumed", sampling_steps=4)
    assert (
        Post(first, settings, profile="alignment").train_child("Data", 0, max_updates=1)["complete"]
        is False
    )
    resumed = module.import_base(source, tmp_path / "resumed", sampling_steps=4)
    assert Post(resumed, settings, profile="alignment").train_child("Data", 0)["complete"]
    uninterrupted = module.import_base(source, tmp_path / "uninterrupted", sampling_steps=4)
    Post(uninterrupted, settings, profile="alignment").train_child("Data", 0)
    a, b = [
        torch.load(e.output / "alignment/Data/resume.pt", weights_only=False)
        for e in [resumed, uninterrupted]
    ]
    for n in a["model_state"]:
        torch.testing.assert_close(a["model_state"][n], b["model_state"][n], atol=0, rtol=0)
    record = evaluate(
        resumed,
        "alignment/Data/best.pt",
        tmp_path / "validation.json",
        split="validation",
        draws=2,
        frames=[1],
    )
    assert record["identity"]["sampling_steps"] == 4 and len(record["rows"]) == 2
    assert "v_gradient_error" in record["rows"][0]["metrics"]
    assert (source.output / "Base/best.pt").read_bytes() == original
    source.data.close()
