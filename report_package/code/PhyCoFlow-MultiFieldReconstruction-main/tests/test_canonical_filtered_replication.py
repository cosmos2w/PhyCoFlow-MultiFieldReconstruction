"""Replicated source acquisition must preserve raw/filter controls and provenance."""

import json
from pathlib import Path

import torch
from test_canonical_extension_numerics import case_module
from test_canonical_sampler import source_experiment


def test_replication_completes_budget_and_retains_paired_filter_controls(tmp_path):
    module = case_module("canonical_filtered", "replication")
    source = source_experiment(tmp_path)
    original = (source.output / "Base/best.pt").read_bytes()
    result = module.run_source(
        source,
        tmp_path / "replication",
        post_settings={"steps": 2, "lr": 0.0001, "validate_every": 1, "checkpoint_every": 1},
        grid=4,
        common_grids=[4],
        frames=[1],
        sampling_steps=2,
    )
    assert result["complete"] and result["training"]["steps"] == 2
    assert set(result["evaluations"]) == {"Frozen8", "Frozen8+Filter", "Aligned8", "Filtered8"}
    assert result["source_seed"] == 142
    raw = json.loads((tmp_path / "replication/raw/alignment_v1/Data/complete.json").read_text())
    imported = json.loads((tmp_path / "replication/filtered/Base/complete.json").read_text())
    assert imported["steps"] == 0
    assert imported["origin"]["spent_alignment_updates"] == 2
    assert imported["origin"]["selected_alignment_step"] == raw["selected_step"]
    exp = case_module("canonical_filtered", "experiment").FilteredExperiment
    cfg = json.loads((tmp_path / "replication/filtered/resolved_config.json").read_text())
    filtered = exp(cfg["config"], source.data, tmp_path / "replication/filtered")
    model = filtered.load_model(filtered.output / "Base/best.pt")
    batch = next(source.data.evaluation_batches("validation", batch_size=4, seed=2027, frames=[1]))
    actual = filtered.reconstruct(model, batch, seed=2027)
    observed = actual.gather(1, batch.obs_indices[..., None].expand(-1, -1, 2))[:, :, :1]
    torch.testing.assert_close(observed, batch.obs_values, atol=0, rtol=0)
    assert (source.output / "Base/best.pt").read_bytes() == original
    assert not (tmp_path / "replication/raw/Native").exists()
    source.data.close()


def test_replication_includes_archived_data_and_rejects_corrupt_control_before_training(tmp_path):
    import pytest

    module = case_module("canonical_filtered", "replication")
    source = source_experiment(tmp_path)
    settings = {"steps": 1, "lr": 0.0001, "validate_every": 1, "checkpoint_every": 1}
    case_module("canonical_extension", "post").CanonicalPost(source, settings).train_child(
        "Data", 0
    )
    completion = source.output / "post_v1/Data/complete.json"
    original = completion.read_bytes()
    record = json.loads(original)
    record["complete"] = False
    completion.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="archived control"):
        module.run_source(
            source,
            tmp_path / "blocked",
            post_settings=settings,
            grid=4,
            common_grids=[4],
            frames=[1],
            sampling_steps=2,
            archived_checkpoint="post_v1/Data/best.pt",
        )
    assert not (tmp_path / "blocked").exists()
    completion.write_bytes(original)
    result = module.run_source(
        source,
        tmp_path / "replication",
        post_settings=settings,
        grid=4,
        common_grids=[4],
        frames=[1],
        sampling_steps=2,
        archived_checkpoint="post_v1/Data/best.pt",
    )
    assert len(result["evaluations"]) == 6
    for name in ("ArchivedData", "ArchivedData+Filter"):
        evaluation = json.loads(Path(result["evaluations"][name]["path"]).read_text())
        assert evaluation["identity"]["checkpoint"] == "post_v1/Data/best.pt"
        assert evaluation["complete"] and len(evaluation["rows"]) == 2
    assert completion.read_bytes() == original
    source.data.close()
