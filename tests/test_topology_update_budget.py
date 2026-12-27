"""Reporting boundaries preserve full-pass sampling and exact recovery."""

import math
from pathlib import Path

import pytest

from phycoflow_reconstruction.config import load_config, validate_config
from phycoflow_reconstruction.data.topology_subset import (
    iter_full_pass_indices,
    iter_shuffled_epoch_indices,
)
from phycoflow_reconstruction.training.update_budget import (
    post_training_steps_per_epoch,
    random_epoch_batch_sizes,
    sample_exposure,
)


@pytest.mark.parametrize("size,batch_size,report_steps", [(11, 3, 2), (19, 4, 3), (12, 4, 1)])
def test_reporting_epochs_preserve_coverage_and_recovery(size, batch_size, report_steps):
    per_pass = math.ceil(size / batch_size)
    config = {
        "optimization": {
            "sampling": "full_pass",
            "batch_size": batch_size,
            "steps_per_epoch": report_steps,
        }
    }
    assert post_training_steps_per_epoch(config, size) == report_steps
    stream = list(iter_full_pass_indices(size, 2 * per_pass, batch_size, seed=59))
    for offset in (0, per_pass):
        assert sorted(i for batch in stream[offset : offset + per_pass] for i in batch) == list(
            range(size)
        )
        assert len(stream[offset + per_pass - 1]) == size - batch_size * (per_pass - 1)
    assert stream[report_steps:] == list(
        iter_full_pass_indices(
            size, 2 * per_pass - report_steps, batch_size, seed=59, start_step=report_steps
        )
    )
    assert sample_exposure(per_pass, size, batch_size) == {
        "samples_seen": size,
        "dataset_passes": 1.0,
        "batches_per_dataset_pass": per_pass,
    }
    assert sample_exposure(per_pass + 1, size, batch_size)["samples_seen"] == size + batch_size
    del config["optimization"]["steps_per_epoch"]
    assert post_training_steps_per_epoch(config, size) == per_pass


@pytest.mark.parametrize("value", [0, -1, True, 1.5, "9"])
def test_invalid_budgets_are_rejected(value):
    with pytest.raises(ValueError, match="positive integer"):
        post_training_steps_per_epoch({"optimization": {"steps_per_epoch": value}}, 11)


def test_small_grid_declares_a_feasible_field_risk_complement(tmp_path):
    root = Path(__file__).resolve().parents[1]
    config = load_config(root / "cases/turbulent_combustion/configs/posttrain/field_constrained_sss.yaml")
    config["source_run"] = str(tmp_path / "source")
    config["dataset"]["grid_shape"] = [64, 64]
    validate_config(config)
    config["optimization"]["multitask"]["fidelity_budget"].update(
        reference_law="training_selected_complement_v1",
        rotating_complement={"points": 512, "seed": 21},
    )
    with pytest.raises(ValueError, match="rotating_complement.points exceeds the native grid"):
        validate_config(config)
    config["optimization"]["multitask"]["fidelity_budget"]["selected_point_count"] = 3584
    assert config["coherence"]["prefit"]["point_count"] == "native"
    validate_config(config)
    assert config["coherence"]["scalable_anchored_coherence"]["spatial_fraction"] == 1.0


def test_combustion_epoch_subset_matches_budget_and_mid_epoch_resume(tmp_path):
    root = Path(__file__).resolve().parents[1]
    config = load_config(root / "cases/turbulent_combustion/configs/posttrain/field_constrained_sss.yaml")
    config["source_run"] = str(tmp_path / "source")
    validate_config(config)
    settings = config["coherence"]["scalable_anchored_coherence"]
    assert settings["scale_objective"] == "increment" and settings["spatial_fraction"] == 1.0
    assert len(settings["increment_displacements"]) == 6
    assert config["evaluation"]["query_points"] is None
    size = 8000
    assert config["optimization"]["batch_size"] == config["coherence"]["compute_budget"]["batch_size"] == 67
    steps = post_training_steps_per_epoch(config, size)
    assert steps == 12
    batches = random_epoch_batch_sizes(config, size)
    assert batches == (67,) * 8 + (66,) * 4
    stream = list(iter_shuffled_epoch_indices(size, 2 * steps, batches, seed=59))
    first, second = [
        {frame for batch in stream[start:start + steps] for frame in batch}
        for start in (0, steps)
    ]
    assert len(first) == len(second) == 800
    assert first & second and first != second
    assert list(iter_shuffled_epoch_indices(size, 7, batches, seed=59, start_step=9)) == stream[9:16]
    assert sample_exposure(steps + 9, size, 67, epoch_batch_sizes=batches) == {
        "samples_seen": 1402,
        "dataset_passes": 1402 / 8000,
        "samples_per_reporting_epoch": 800,
    }
    config["optimization"]["batch_size"] = 66
    with pytest.raises(ValueError, match="cannot distribute 800 TRAIN frames"):
        random_epoch_batch_sizes(config, size)
    config["optimization"]["batch_size"] = 67
    del config["optimization"]["steps_per_epoch"]
    with pytest.raises(ValueError, match="requires explicit"):
        validate_config(config)
