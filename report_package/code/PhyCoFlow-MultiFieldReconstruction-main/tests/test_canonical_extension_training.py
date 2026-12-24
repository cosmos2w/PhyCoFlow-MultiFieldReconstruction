"""Small real-data pipeline checks before any production training release."""

import json

import h5py
import pytest
import torch
from test_canonical_extension_numerics import case_module


def engineering_dataset(tmp_path, case):
    settings = {"ks": (64, 0.4, 0.05, 0.025), "brusselator": (32, 0.04, 0.02, 0.01)}
    n, duration, save_dt, dt = settings[case]
    path = tmp_path / f"{case}.h5"
    case_module("canonical_extension", "data").generate_dataset(
        path,
        case=case,
        n=n,
        seeds=list(range(910, 916)),
        splits={"train": [0, 1, 2, 3], "validation": [4], "test": [5]},
        batch_size=2,
        burn_in=0,
        duration=duration,
        save_dt=save_dt,
        dt=dt,
        device="cpu",
    )
    return path


@pytest.mark.parametrize("case", ["ks", "brusselator"])
def test_training_adapter_preserves_case_observations_and_split_isolation(tmp_path, case):
    Data = case_module("canonical_extension", "training_data").CanonicalData
    path = engineering_dataset(tmp_path, case)
    data = Data(path, case=case, device="cpu", engineering_only=True, sensors=8)
    batch = data.training_batch(3, seed=4)
    assert batch.target_fields.shape[0] == 3
    assert set(batch.obs_field_ids[batch.obs_valid_mask].tolist()) == {0}
    actual = batch.target_fields.gather(
        1, batch.obs_indices[..., None].expand(-1, -1, batch.target_fields.shape[-1])
    )[..., 0:1]
    torch.testing.assert_close(actual, batch.obs_values, atol=0, rtol=0)
    duplicate = data.training_batch(3, seed=4)
    torch.testing.assert_close(batch.target_fields, duplicate.target_fields)
    assert batch.sample_ids == duplicate.sample_ids
    assert len(set(batch.sample_ids)) == 3
    with pytest.raises(ValueError, match="split"):
        data.batch("train", [4], frames=None if case == "ks" else [1], seed=4)
    if case == "ks":
        assert batch.logical_shapes == ((9, 64),) * 3
    else:
        assert "temporal_derivative" in batch.metadata["sample_context"]["physics"]
    data.close()


def test_native_and_endpoint_alignment_are_resumable_and_keep_frozen_identity(tmp_path):
    Runner = case_module("canonical_extension", "training").CanonicalExperiment
    Data = case_module("canonical_extension", "training_data").CanonicalData
    data = Data(engineering_dataset(tmp_path, "ks"), case="ks", engineering_only=True)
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
        "native_steps": 2,
        "alignment_steps": 2,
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
    output = tmp_path / "run"
    first = Runner(cfg, data, output)
    assert first.train_phase("Native", max_updates=1)["complete"] is False
    resumed = Runner(cfg, data, output)
    assert resumed.train_phase("Native")["complete"] is True
    assert resumed.train_phase("Base")["complete"] is True
    selected = (output / "Native/best.pt").read_bytes()
    assert resumed.train_phase("Base")["complete"] is True
    assert (output / "Native/best.pt").read_bytes() == selected
    uninterrupted = Runner(cfg, data, tmp_path / "uninterrupted")
    uninterrupted.train_phase("Native")
    a, b = [
        torch.load(p / "Native/resume.pt", weights_only=False, map_location="cpu")
        for p in (output, tmp_path / "uninterrupted")
    ]
    for key in a["model_state"]:
        torch.testing.assert_close(a["model_state"][key], b["model_state"][key], atol=0, rtol=0)
    with pytest.raises(ValueError, match="identity"):
        Runner({**cfg, "seed": 143}, data, output)
    changed = Data(data.path, case="ks", engineering_only=True, spatial_ratio=8)
    with pytest.raises(ValueError, match="identity"):
        Runner(cfg, changed, output)
    changed.close()
    data.close()


def test_training_refuses_failed_or_unpinned_audit_and_changed_dataset(tmp_path):
    module = case_module("canonical_extension", "training_data")
    path = engineering_dataset(tmp_path, "ks")
    with pytest.raises(ValueError, match="audit"):
        module.CanonicalData(path, case="ks")
    audit = tmp_path / "failed.json"
    audit.write_text(json.dumps({"passed": False, "engineering_only": False}))
    with pytest.raises(ValueError, match="audit"):
        module.CanonicalData(
            path, case="ks", audit_path=audit, audit_sha256=module.file_sha256(audit)
        )
    with h5py.File(path, "r+") as h:
        h["fields"][0, 0, 0, 0, 0, 0] += 1
    with pytest.raises(ValueError, match="checksum"):
        module.CanonicalData(path, case="ks", engineering_only=True)


def test_training_accepts_matched_audit_and_preserves_source_normalizer(tmp_path):
    from phycoflow_reconstruction.data.normalization import FieldNormalizer

    module = case_module("canonical_extension", "training_data")
    path = engineering_dataset(tmp_path, "ks")
    audit = tmp_path / "audit.json"
    case_module("canonical_extension", "audit").audit_case(
        audit, case="ks", n=64, dt=0.025, burn_in=0, duration=0.4, save_dt=0.05, seeds=[20, 21]
    )
    normalizer = FieldNormalizer(torch.tensor([3.0]), torch.tensor([2.0]))
    with pytest.raises(ValueError, match="normalization"):
        module.CanonicalData(path, case="ks", engineering_only=True, normalizer=normalizer)
    data = module.CanonicalData(
        path,
        case="ks",
        engineering_only=True,
        audit_path=audit,
        audit_sha256=module.file_sha256(audit),
        normalizer=normalizer,
        normalization_source_sha256="a" * 64,
    )
    assert data.normalizer.digest() == normalizer.digest()
    sample = data.batch("train", [0], seed=1)
    with h5py.File(path) as h:
        physical = torch.tensor(h["fields"][0]).reshape(1, -1, 1)
    torch.testing.assert_close(normalizer.decode(sample.target_fields), physical)
    data.close()
