"""R12 resource and endpoint boundaries protect the authorized dual-model study."""
from copy import deepcopy
from pathlib import Path

import pytest
import yaml

from scripts.posttraining.lease_car_round12 import acquire
from scripts.posttraining.run_car_round12 import validate_segment


def test_preparation_cap_charges_failures_and_active_reservations():
    state = {"closed": [{"phase": "preparation", "seconds": 10000,
                         "status": "failed", "gpu_uuid": "previous"}],
             "active": {"other": {"phase": "preparation", "max_seconds": 10000,
                                    "gpu_uuid": "other"}}}
    with pytest.raises(ValueError, match="six-hour"):
        acquire(state, token="new", device={"uuid": "available"}, phase="preparation",
                duration=2000, now=0)
    assert set(state["active"]) == {"other"}
    acquire(state, token="new", device={"uuid": "available"}, phase="preparation",
            duration=1000, now=0)
    assert state["active"]["new"]["max_seconds"] == 1000


def test_total_cap_and_same_device_reservation():
    state = {"closed": [{"phase": "learning", "seconds": 47 * 3600}], "active": {}}
    with pytest.raises(ValueError, match="48-hour"):
        acquire(state, token="new", device={"uuid": "device"}, phase="learning",
                duration=3601, now=0)
    acquire(state, token="new", device={"uuid": "device"}, phase="learning",
            duration=1800, now=0)
    with pytest.raises(ValueError, match="already"):
        acquire(state, token="duplicate", device={"uuid": "device"}, phase="learning",
                duration=60, now=0)


@pytest.fixture
def recipe():
    path = Path("cases/turbulent_combustion/runs/coherence_adaptive_repair/round_11/configs/Progressive100_MemberMSE03_BaseShape.yaml")
    if not path.exists():
        pytest.skip("local historical recipe is unavailable")
    return yaml.safe_load(path.read_text())


def test_saved_continuation_retains_clock_and_runtime_portability(recipe):
    validate_segment(recipe, "ffm", 18000, 2000)
    moved = deepcopy(recipe)
    moved["runtime"]["device"] = "cuda:1"
    validate_segment(moved, "ffm", 18000, 2000)
    with pytest.raises(ValueError, match="accepted cumulative-1500"):
        validate_segment(recipe, "ffm", 12000, 2000)
    with pytest.raises(ValueError, match="declared R12 epoch"):
        validate_segment(recipe, "ffm", 18000, 2500)


def test_heldout_rmse_allowance_cannot_replace_training_allowance(recipe):
    recipe["optimization"]["multitask"]["fidelity_budget"]["relative_increase"] = .1025
    with pytest.raises(ValueError, match="3% member-MSE"):
        validate_segment(recipe, "ffm", 18000, 2000)


def test_no_test_access_and_no_fake_deterministic_members(recipe):
    recipe["evaluation"]["split"] = "test"
    with pytest.raises(ValueError, match="TEST"):
        validate_segment(recipe, "ffm", 18000, 2000)
    recipe["evaluation"]["split"] = "validation"
    with pytest.raises(ValueError, match="J1/J2"):
        validate_segment(recipe, "senseiver", 0, 500)


def test_deterministic_dispatch_retains_saved_inactive_family_metadata(recipe):
    recipe["model"]["name"] = "senseiver"
    recipe["coherence"]["scalable_anchored_coherence"]["source_members"] = 1
    recipe["evaluation"]["members"] = 1
    validate_segment(recipe, "senseiver", 0, 500)
    recipe["evaluation"]["members"] = 4
    with pytest.raises(ValueError, match="J1/J2"):
        validate_segment(recipe, "senseiver", 0, 500)
