"""The runner accepts only the bounded allocation and preserves its first update."""

import pytest

from cases.filtered_matched.run import check_allocation, check_first_update, next_chunk


def allocation_text():
    return (
        "JobId=12345 JobName=phycoflow-br-post-v1 Account=cnteef JobState=RUNNING "
        "Partition=gpu-h100 NumNodes=1 NumCPUs=12 Requeue=0 TimeLimit=04:00:00 "
        "UserId=user(123) AllocTRES=cpu=12,mem=125G,node=1,gres/gpu=1"
    )


def test_bounded_allocation_and_first_optimizer_update():
    assert check_allocation(allocation_text(), job="12345", uid=123)["TimeLimit"] == "04:00:00"
    state = {
        "step": 1,
        "post_hash": "hash",
        "arm": "A+B+C",
        "weight": 1.0,
        "optimizer_state": {"state": {0: {"step": 1.0}}},
    }
    assert check_first_update(
        state, post_hash="hash", arm="A+B+C", weight=1.0, peak=14 * 1024**3, total=80 * 1024**3
    )["passed"]
    assert next_chunk(1) == 49 and next_chunk(250) == 50 and next_chunk(300) == 0
    state["optimizer_state"]["state"][0]["step"] = 0
    with pytest.raises(ValueError, match="optimizer"):
        check_first_update(
            state, post_hash="hash", arm="A+B+C", weight=1.0, peak=1, total=80 * 1024**3
        )


@pytest.mark.parametrize(
    "old,new",
    [
        ("04:00:00", "08:00:00"),
        ("Requeue=0", "Requeue=1"),
        ("gpu-h100", "cpu"),
        ("gres/gpu=1", "gres/gpu=2"),
        ("user(123)", "user(124)"),
        ("phycoflow-br-post-v1", "other"),
    ],
)
def test_unrelated_or_larger_allocation_is_rejected(old, new):
    with pytest.raises(ValueError):
        check_allocation(allocation_text().replace(old, new), job="12345", uid=123)
