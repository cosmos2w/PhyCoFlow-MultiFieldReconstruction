import json
from copy import deepcopy

import numpy as np
import pytest
import torch

pytest.importorskip("gudhi")
from test_frozen_coherence_observer import make_observer

from phycoflow_reconstruction.coherence.adaptive_fitting import spectral_filter
from scripts.posttraining.assess_car_round12 import (
    _source_figure_ids,
    aggregate,
    compare_observations,
    components,
    initialize_generation_runtime,
    physical_fields,
    validate_training_reference,
)


def test_generation_sets_workspace_before_cuda_checks(monkeypatch):
    import os

    cfg = {"runtime": {"strict_algorithms": True, "deterministic": True, "seed": 47}}
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)

    def cuda_available():
        assert os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
        return False

    monkeypatch.setattr(torch.cuda, "is_available", cuda_available)
    previous = torch.are_deterministic_algorithms_enabled()
    try:
        actual = initialize_generation_runtime(cfg)
        assert actual["strict_algorithms"] is True
        assert actual["cublas_workspace"] == ":4096:8"
        assert torch.are_deterministic_algorithms_enabled()
        monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", "invalid")
        with pytest.raises(ValueError, match="deterministic CUDA"):
            initialize_generation_runtime(cfg)
    finally:
        torch.use_deterministic_algorithms(previous)


@pytest.mark.parametrize("members", [1, 4])
def test_selected_components_match_frozen_observer(members):
    observer, draws, _, _ = make_observer("deterministic" if members == 1 else "conditional")
    if members == 4:
        generator = torch.Generator().manual_seed(421)
        draws = torch.randn(4, *draws.shape[1:], generator=generator, dtype=draws.dtype)
    family = observer.families["multiscale_spectrum"]
    # No expanded triple leaves in this 2-field fixture. The core remains complete.
    target = spectral_filter(family, observer.reference)
    bank = {
        "triples": [],
        "region_masses": [[1.0] * 16],
        "triple_scales": torch.ones(1, target.shape[1], 2).tolist(),
        "target_weights": {"scale.third_order": []},
    }
    prefit = {
        f"scale.{k}": 1.0 for k in ("signed", "joint", "log_power_self", "rho", "third_order")
    }
    draws = draws[:members]
    scores, state, scale, expanded, leaves = components(observer, draws, bank, prefit, target)
    values = observer.score(draws, include_components=True)["means"]
    for k in ("state", "scale", "shape"):
        assert scores[k] == pytest.approx(values[k], abs=1e-8)
    assert state["attraction"] - state["separation"] == pytest.approx(state["score"])
    for values in scale.values():
        assert values["attraction"] - values["separation"] == pytest.approx(values["score"])
    assert expanded["attraction"] - expanded["separation"] == pytest.approx(expanded["score"])
    assert sum(
        x["core_contribution"] for group in ("self", "pair_signed") for x in leaves[group]
    ) == pytest.approx(scale["signed"]["score"])
    assert sum(x["core_contribution"] for x in leaves["pair_rho"]) == pytest.approx(
        family.relation_extension["rho_weight"] * scale["rho"]["score"]
    )
    if members == 1:
        assert state["separation"] == 0 and expanded["separation"] == 0
        for values in scale.values():
            assert values["separation"] == 0
        for k, v in scores.items():
            if k.startswith("shape.") and k.endswith(".separation"):
                assert v == 0


def test_j1_native_risk_and_source_figure_rule():
    row = {
        "members_model": torch.tensor([[[[1.0, 0.0], [3.0, 4.0]]]]),
        "truth_model": torch.zeros(1, 2, 2),
        "native_masses": torch.tensor([1.0, 3.0]),
        "normalizer_scale": torch.tensor([2.0, 1.0]),
        "normalizer_offset": torch.tensor([0.0, 0.0]),
        "obs_indices": torch.tensor([[0]]),
        "obs_fields": torch.tensor([[1]]),
        "obs_values": torch.tensor([[[0.0]]]),
    }
    result = physical_fields(row, "senseiver")
    assert result["member_mse"] == pytest.approx([28.0, 12.0])
    assert result["member_mse"] == result["ensemble_mean_mse"]
    assert result["signed_mean_risk"] is None and result["unbiased_member_variance"] is None
    fields = [{"member_mse": [x, x]} for x in (1.0, 2.0, 2.0, 5.0)]
    selection = _source_figure_ids(["x:0", "x:1", "x:2", "x:3"], fields)
    assert selection["typical"]["sample_id"] == "x:1"
    assert selection["hard"]["sample_id"] == "x:3"


def test_observation_mismatch_and_calibration_source_identity(tmp_path):
    tensor = torch.tensor([[1.0]])
    row = {
        k: tensor.clone()
        for k in (
            "obs_indices",
            "obs_values",
            "obs_fields",
            "normalizer_offset",
            "normalizer_scale",
            "truth_model",
            "coordinates_model",
            "coordinates_raw",
            "native_masses",
        )
    }
    row.update(sample_id="x:1", sample_index=1)
    compare_observations(row, deepcopy(row))
    changed = deepcopy(row)
    changed["obs_values"] += 1
    with pytest.raises(ValueError, match="observation"):
        compare_observations(row, changed)
    ref_path = tmp_path / "ref.json"
    ref_path.write_text(
        json.dumps(
            {
                "binding": {
                    "source_checkpoint_sha256": "own",
                    "normalizer_sha256": "norm",
                    "observation_consistency": {"x": 1},
                    "rollout": {"steps": 4},
                }
            }
        )
    )
    from scripts.posttraining.assess_car_round7 import ref

    cfg = {
        "optimization": {"multitask": {"fidelity_budget": {"reference_artifact": ref(ref_path)}}},
        "observation_consistency": {"x": 1},
        "rollout": {"steps": 4},
    }
    validate_training_reference(cfg, "own", "norm")
    with pytest.raises(ValueError, match="SOURCE or normalizer"):
        validate_training_reference(cfg, "donor", "norm")
    with pytest.raises(ValueError, match="SOURCE or normalizer"):
        validate_training_reference(cfg, "own", "wrong")
    with pytest.raises(ValueError, match="operator"):
        validate_training_reference({**cfg, "rollout": {"steps": 2}}, "own", "norm")


def test_pooled_rmse_not_average_ratios_and_j1_unavailable():
    def row(mse):
        fields = {
            "member_mse": [mse],
            "ensemble_mean_mse": [mse],
            "sensor_mse": [0.0],
            "sensor_counts": [0],
            "signed_mean_risk": None,
            "unbiased_member_variance": None,
        }
        parts = {x: 0.0 for x in ("attraction", "separation", "score")}
        blocks = {
            k: deepcopy(parts) for k in ("signed", "joint", "log_power_self", "rho", "third_order")
        }
        return {
            "fields": fields,
            "scores": {"state": 1.0, "scale": 2.0, "shape": 3.0},
            "state_components": deepcopy(parts),
            "scale_blocks": blocks,
            "expanded_scale": deepcopy(parts),
            "tasks": {"event_score": 1.0, "regional_score": 1.0},
        }

    ids = [f"x:{i}" for i in range(10)]
    source = [row(1.0 if i % 2 == 0 else 100.0) for i in range(10)]
    child = [row(4.0 if i % 2 == 0 else 100.0) for i in range(10)]
    result = aggregate(
        source,
        child,
        {"sample_ids": ids},
        "senseiver",
        {"state": 1.0, "scale": 1.0, "shape": 1.0, "event": 1.0, "regional": 1.0},
    )
    assert result["fields"]["member_mse_ratio"]["point"] == pytest.approx([104 / 101])
    assert result["fields"]["pooled_member_rmse_ratio"]["point"] == pytest.approx(
        [np.sqrt(104 / 101)]
    )
    assert result["fields"]["pooled_member_rmse_ratio"]["all_fields_pass"]
    assert (
        np.mean([2.0, 1.0]) > 1.05
    )  # averaging per-case RMSE ratios would reach the wrong decision
    assert result["fields"]["signed_mean_risk"] is None
    assert result["fields"]["unbiased_member_variance"] is None
    assert result["fields"]["sensor_mse"]["source"] == [None]
    assert len(result["ten_blocks"]) == 10


def test_validation_block_sensitivity_and_complete_scale_are_primary():
    def record(block, candidate):
        parts = {k: 0.0 for k in ("attraction", "separation", "score")}
        blocks = {
            k: deepcopy(parts) for k in ("signed", "joint", "log_power_self", "rho", "third_order")
        }
        shift = (block - 4.5) if candidate else 0.0
        return {
            "fields": {
                "member_mse": [1.0],
                "ensemble_mean_mse": [1.0],
                "sensor_mse": [0.0],
                "sensor_counts": [1],
                "signed_mean_risk": None,
                "unbiased_member_variance": None,
            },
            "scores": {"state": 10.0 + shift, "scale": 3.0, "shape": 5.0},
            "state_components": deepcopy(parts),
            "scale_blocks": blocks,
            "expanded_scale": {"attraction": 4.0 + shift, "separation": 0.0, "score": 4.0 + shift},
            "tasks": {"event_score": 1.0 + shift, "regional_score": 2.0 + shift},
        }

    ids = [f"trajectory_000000:{i}" for i in range(8000, 8100)]
    source = [record(i // 10, False) for i in range(100)]
    child = [record(i // 10, True) for i in range(100)]
    result = aggregate(
        source,
        child,
        {"sample_ids": ids},
        "senseiver",
        {"state": 1.0, "scale": 1.0, "shape": 1.0, "event": 1.0, "regional": 1.0},
    )
    primary = result["coherence"]["scale_complete_expanded"]
    assert primary["source"] == pytest.approx(4.0)
    assert result["coherence"]["scale_core_diagnostic"]["source"] == pytest.approx(3.0)
    sensitivity = primary["paired_delta_frozen_unit"]
    iid_width = np.diff(sensitivity["interval_95"])[0]
    block_width = np.diff(sensitivity["ten_block_interval_95"])[0]
    assert block_width > 2 * iid_width
    assert len(result["ten_blocks"]) == 10
