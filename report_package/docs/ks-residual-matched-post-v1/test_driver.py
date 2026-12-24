"""Bounded allocation and first-update memory gates, without submitting jobs."""

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest


def module():
    path = Path(__file__).with_name("driver.py")
    spec = importlib.util.spec_from_file_location("ks_matched_driver", path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def allocation():
    return (
        "JobId=123456 JobName=phycoflow-ks-post-v1 UserId=fixture(1000) "
        "Account=cnteef JobState=RUNNING Partition=gpu-h100 NumNodes=1 NumCPUs=12 "
        "Requeue=0 TimeLimit=08:00:00 AllocTRES=cpu=12,mem=125G,node=1,gres/gpu=1"
    )


def test_allocation_must_match_the_exact_bounded_job():
    check = module().check_allocation
    assert check(allocation(), job="123456", uid=1000)["JobId"] == "123456"
    for old, new in [
        ("JobName=phycoflow-ks-post-v1", "JobName=bash"),
        ("JobState=RUNNING", "JobState=PENDING"),
        ("NumCPUs=12", "NumCPUs=24"),
        ("TimeLimit=08:00:00", "TimeLimit=12:00:00"),
        ("gres/gpu=1", "gres/gpu=2"),
        ("UserId=fixture(1000)", "UserId=fixture(999)"),
        ("Requeue=0", "Requeue=1"),
    ]:
        with pytest.raises(ValueError):
            check(allocation().replace(old, new), job="123456", uid=1000)
    with pytest.raises(ValueError):
        check(allocation(), job="18109192", uid=1000)


def test_first_update_gate_preserves_real_optimizer_state_and_memory_reserve():
    check = module().check_first_update
    state = {
        "step": 1,
        "post_hash": "post",
        "arm": "Data",
        "weight": 0.0,
        "optimizer_state": {"state": {0: {"step": 1}}},
    }
    result = check(
        state,
        post_hash="post",
        arm="Data",
        weight=0.0,
        peak=24 * 1024**3,
        total=80 * 1024**3,
    )
    assert result["passed"] and result["optimizer_step"] == 1
    for bad in (
        {**state, "step": 2},
        {**state, "post_hash": "changed"},
        {**state, "optimizer_state": {"state": {}}},
        {**state, "weight": 1.0},
    ):
        with pytest.raises(ValueError):
            check(
                bad,
                post_hash="post",
                arm="Data",
                weight=0.0,
                peak=24 * 1024**3,
                total=80 * 1024**3,
            )
    with pytest.raises(ValueError):
        check(
            state,
            post_hash="post",
            arm="Data",
            weight=0.0,
            peak=70 * 1024**3,
            total=80 * 1024**3,
        )


@pytest.mark.parametrize("step,expected", [(1, 49), (50, 50), (299, 1), (300, 0)])
def test_resume_stops_on_original_checkpoint_boundaries(step, expected):
    assert module().next_chunk(step) == expected


def test_resume_rejects_out_of_budget_optimizer_steps():
    for step in (-1, 301, 1.5):
        with pytest.raises(ValueError):
            module().next_chunk(step)


def test_release_authentication_rejects_changed_inputs(tmp_path):
    driver = module()
    source = tmp_path / "source.json"
    source.write_text("{}")
    path = tmp_path / "release.json"
    record = {"files": {str(source): driver.sha(source)}}
    path.write_text(json.dumps(record))
    digest = driver.sha(path)
    assert driver.validate_release(path, digest) == record
    source.write_text('{"changed": true}')
    with pytest.raises(ValueError, match="input"):
        driver.validate_release(path, digest)
    with pytest.raises(ValueError, match="release"):
        driver.validate_release(path, "wrong")


@pytest.mark.parametrize("validate_only", [True, False])
def test_cli_validates_without_launching_and_rejects_the_workspace_allocation(
    tmp_path, validate_only
):
    driver = module()
    inputs = {
        "config.json": {
            "output": str(tmp_path / "source"),
            "training": {"sampling_steps": 8, "seed": 142},
        },
        "lock.json": {
            "source_sha256": "source",
            "source_root": str(tmp_path / "source"),
            "plan": {"candidates": [{"steps": 300}]},
        },
        "review.json": {
            "batches": 8,
            "cpu_supported_variant": "inactive_none",
            "source_sha256": "source",
        },
    }
    files = {}
    for name, value in inputs.items():
        path = tmp_path / name
        path.write_text(json.dumps(value))
        files[str(path)] = driver.sha(path)
    release = {
        "type": "ks_residual_matched_post_execution_v1",
        "files": files,
        "source_config": str(tmp_path / "config.json"),
        "collection_lock": str(tmp_path / "lock.json"),
        "cpu_review": str(tmp_path / "review.json"),
        "variant": "inactive_none",
        "maximum_updates": 300,
    }
    path = tmp_path / "release.json"
    path.write_text(json.dumps(release))
    command = [
        sys.executable,
        str(Path(__file__).with_name("driver.py")),
        "--release",
        str(path),
        "--release-sha256",
        driver.sha(path),
    ]
    if validate_only:
        command.append("--validate-only")
    result = subprocess.run(
        command,
        text=True,
        capture_output=True,
        env={**os.environ, "SLURM_JOB_ID": "18109192"},
    )
    assert not (tmp_path / "source").exists()
    if validate_only:
        assert result.returncode == 0, result.stderr
        assert json.loads(result.stdout)["workers_launched"] == 0
    else:
        assert result.returncode != 0
        assert "separately authorized KS allocation" in result.stderr
