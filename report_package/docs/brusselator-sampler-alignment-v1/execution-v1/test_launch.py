"""Resource gate tests use synthetic records, without CUDA or scheduler actions."""

import pytest
from launch import check_pilot


def test_pilot_requires_owned_saved_update_and_memory_headroom():
    status = {
        "state": "paused_at_requested_update",
        "complete": False,
        "allocation": "test-job",
        "release_sha256": "release",
        "training": {"complete": False, "step": 1},
        "peak_allocated_bytes": 10 * 1024**3,
    }
    checkpoint = {
        "step": 1,
        "arm": "Data",
        "weight": 0,
        "post_hash": "post",
        "optimizer_state": {"state": {1: {}}},
    }
    result = check_pilot(
        status,
        checkpoint,
        job="test-job",
        release="release",
        post_hash="post",
        total_bytes=80 * 1024**3,
    )
    assert result["passed"] is True
    status["peak_allocated_bytes"] = 70 * 1024**3
    with pytest.raises(ValueError, match="headroom"):
        check_pilot(
            status,
            checkpoint,
            job="test-job",
            release="release",
            post_hash="post",
            total_bytes=80 * 1024**3,
        )


@pytest.mark.parametrize(
    "fault", ["allocation", "release", "step", "post_hash", "optimizer"]
)
def test_pilot_rejects_wrong_ownership_or_unsaved_work(fault):
    status = {
        "state": "paused_at_requested_update",
        "complete": False,
        "allocation": "test-job",
        "release_sha256": "release",
        "training": {"complete": False, "step": 1},
        "peak_allocated_bytes": 10 * 1024**3,
    }
    checkpoint = {
        "step": 1,
        "arm": "Data",
        "weight": 0,
        "post_hash": "post",
        "optimizer_state": {"state": {1: {}}},
    }
    if fault == "allocation":
        status["allocation"] = "different-job"
    elif fault == "release":
        status["release_sha256"] = "different-release"
    elif fault == "step":
        checkpoint["step"] = 0
    elif fault == "post_hash":
        checkpoint["post_hash"] = "different-post"
    else:
        checkpoint["optimizer_state"]["state"] = {}
    with pytest.raises(ValueError, match="owned first optimizer update"):
        check_pilot(
            status,
            checkpoint,
            job="test-job",
            release="release",
            post_hash="post",
            total_bytes=80 * 1024**3,
        )
