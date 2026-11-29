"""Qualify a runtime horizon beyond an already completed frozen configuration."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from phycoflow_reconstruction.training.post_training import run_post_training
from phycoflow_reconstruction.training.run_store import load_project_checkpoint
from scripts.posttraining.qualify_car_round2_resume import (
    differences,
    rows,
    scientific_checkpoint_view,
    scientific_history_view,
)


@pytest.mark.parametrize("epoch", [True, False, 0, -1, 1.5, "2"])
def test_runtime_horizon_requires_positive_integer(epoch):
    config = {"stage": "post_training", "optimization": {"epochs": 1}}
    with pytest.raises(ValueError, match="execution_end_epoch must be a positive integer"):
        run_post_training(config, case_dir="unused", execution_end_epoch=epoch)


def test_runtime_horizon_cannot_shorten_saved_horizon():
    config = {"stage": "post_training", "optimization": {"epochs": 2}}
    with pytest.raises(ValueError, match="cannot shorten"):
        run_post_training(config, case_dir="unused", execution_end_epoch=1)


def test_fresh_process_extension_preserves_state_and_appends(tmp_path):
    pytest.importorskip("cooper")
    pytest.importorskip("torchjd")
    pytest.importorskip("gudhi")
    worker = Path(__file__).parent / "helpers/posttraining_horizon_resume_worker.py"
    env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(Path(__file__).parent),
                                                       os.environ.get("PYTHONPATH", ""))))

    def call(mode):
        subprocess.run([sys.executable, str(worker), str(tmp_path), mode], env=env, check=True,
                       capture_output=True, text=True)

    for mode in ("prepare", "continuous", "original"):
        call(mode)
    continuous = Path((tmp_path / "continuous.path").read_text())
    resumed = Path((tmp_path / "original.path").read_text())
    prefix_paths = ["resolved_config.yaml", "logs/history.jsonl",
                    "logs/epoch_calibrated_pi_updates.jsonl"]
    prefix = {name: (resumed / name).read_bytes() for name in prefix_paths}
    manifest = json.loads((resumed / "run_manifest.json").read_text())
    initial = load_project_checkpoint(resumed / "checkpoints/last.pt")
    status = json.loads((resumed / "status.json").read_text())
    assert status["status"] == "completed" and status["configured_steps"] == 2
    assert initial["global_step"] == initial["external_policy"]["completed_updates"] == 2
    assert initial["external_policy"]["epoch_calibrated_pi"]["epoch"] == 1
    call("resume")

    after_manifest = json.loads((resumed / "run_manifest.json").read_text())
    assert after_manifest["config_sha256"] == manifest["config_sha256"]
    assert (resumed / "resolved_config.yaml").read_bytes() == prefix["resolved_config.yaml"]
    for name in prefix_paths[1:]:
        assert (resumed / name).read_bytes().startswith(prefix[name]), name

    status = json.loads((resumed / "status.json").read_text())
    assert status["status"] == "completed"
    assert (status["configured_steps"], status["execution_steps"], status["execution_end_epoch"]) == (2, 4, 2)
    checkpoints = [load_project_checkpoint(path / "checkpoints/last.pt") for path in (continuous, resumed)]
    assert all(checkpoint["global_step"] == 4 for checkpoint in checkpoints)
    assert all(checkpoint["external_policy"]["completed_updates"] == 4 for checkpoint in checkpoints)
    assert all(checkpoint["external_policy"]["epoch_calibrated_pi"]["epoch"] == 2 for checkpoint in checkpoints)
    assert not differences(*(scientific_checkpoint_view(checkpoint) for checkpoint in checkpoints),
                           path="checkpoint", atol=0, rtol=0)

    # This small real-trainer fixture uses the non-scalable history format; the
    # age-500 scheduled fixture separately exercises saved typed ordered columns
    # and partial-epoch accumulators used by the Round 10 scalable recorder.
    histories = [rows(path / "logs/history.jsonl") for path in (continuous, resumed)]
    histories = [scientific_history_view(history, {"columns": [
        {"name": key, "units": "seconds"} for key in history[0] if key.endswith("_seconds")
    ]}) for history in histories]
    assert len(histories[0]) == len(histories[1]) == 2
    assert not differences(*histories, path="history", atol=0, rtol=0)
    journal = [rows(path / "logs/epoch_calibrated_pi_updates.jsonl") for path in (continuous, resumed)]
    assert len(journal[0]) == len(journal[1]) == 4
    assert not differences(*journal, path="PI journal", atol=0, rtol=0)
    for path in (continuous, resumed):
        assert (path / "logs/loss_history.png").is_file()
        assert (path / "logs/loss_history.pdf").is_file()
