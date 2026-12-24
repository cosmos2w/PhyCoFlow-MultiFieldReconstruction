"""The replication allocation must match the declared job and resource cap."""

import pytest
from launch import check_allocation


def test_requires_owned_named_single_h100_allocation():
    text = "JobId=123 JobName=phycoflow-br-filtered-v1 Account=cnteef JobState=RUNNING Partition=gpu-h100 NumNodes=1 NumCPUs=12 NumTasks=1 TimeLimit=04:00:00 Requeue=0 Restarts=0 AllocTRES=cpu=12,mem=125G,node=1,gres/gpu=1,gres/gpu:h100=1"
    assert check_allocation(text, "123")["JobId"] == "123"
    for old, new in [
        ("JobId=123", "JobId=456"),
        ("JobName=phycoflow-br-filtered-v1", "JobName=bash"),
        ("Account=cnteef", "Account=other"),
        ("JobState=RUNNING", "JobState=COMPLETED"),
        ("04:00:00", "08:00:00"),
        ("gres/gpu:h100=1", "gres/gpu:h100=2"),
        ("Requeue=0", "Requeue=1"),
        ("Restarts=0", "Restarts=1"),
    ]:
        with pytest.raises(ValueError):
            check_allocation(text.replace(old, new), "123")
