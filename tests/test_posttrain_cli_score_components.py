"""The shared case CLI exposes optional coherence score recording."""

import sys
from pathlib import Path

import pytest

from phycoflow_reconstruction import cli
from phycoflow_reconstruction.training import physics_post_training, post_training


@pytest.mark.parametrize("enabled", [False, True])
def test_posttrain_forwards_optional_capture(tmp_path, monkeypatch, enabled):
    config = {"stage": "post_training", "coherence": {"families": {}}}
    monkeypatch.setattr(cli, "_load_case_config", lambda *args, **kwargs: config)
    calls = []
    monkeypatch.setattr(post_training, "run_post_training", lambda cfg, **kwargs: calls.append((cfg, kwargs)) or tmp_path)
    arguments = ["run.py", "post-train", "--config", "post.yaml", "--max-steps", "24", "--resume", "saved-run"]
    if enabled:
        arguments.append("--capture-score-components")
    monkeypatch.setattr(sys, "argv", arguments)

    assert cli.run_case_cli("case", tmp_path) == 0
    assert calls == [(config, {"case_dir": tmp_path.resolve(), "max_steps": 24,
                                "resume": Path("saved-run"), "capture_score_components": enabled})]
    assert config == {"stage": "post_training", "coherence": {"families": {}}}


def test_posttrain_can_resume_its_saved_config_to_a_reporting_epoch(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    case_dir = tmp_path / "case"
    resume = Path("case/runs/attempt")
    config = {"stage": "post_training", "coherence": {"families": {}}}

    def load(path, *_args, **_kwargs):
        assert path == tmp_path / resume / "resolved_config.yaml"
        return config

    def train(cfg, **kwargs):
        assert cfg == config
        assert kwargs["stop_at_epoch"] == 200
        assert kwargs["resume"] == resume
        return tmp_path / resume

    monkeypatch.setattr(cli, "_load_case_config", load)
    monkeypatch.setattr(post_training, "run_post_training", train)
    monkeypatch.setattr(sys, "argv", ["run.py", "post-train", "--resume", str(resume), "--stop-at-epoch", "200"])
    assert cli.run_case_cli("case", case_dir) == 0


@pytest.mark.parametrize("enabled", [False, True])
def test_physics_only_rejects_explicit_capture(tmp_path, monkeypatch, capsys, enabled):
    config = {"stage": "post_training", "physics": {}}
    monkeypatch.setattr(cli, "_load_case_config", lambda *args, **kwargs: config)
    calls = []
    monkeypatch.setattr(physics_post_training, "run_physics_post_training",
                        lambda cfg, **kwargs: calls.append((cfg, kwargs)) or tmp_path)
    arguments = ["run.py", "post-train", "--config", "physics.yaml"]
    if enabled:
        arguments.append("--capture-score-components")
    monkeypatch.setattr(sys, "argv", arguments)

    if enabled:
        with pytest.raises(SystemExit) as exc:
            cli.run_case_cli("case", tmp_path)
        assert exc.value.code == 2
        assert "--capture-score-components is unsupported for physics-only post-training" in capsys.readouterr().err
        assert not calls
    else:
        assert cli.run_case_cli("case", tmp_path) == 0
        assert calls == [(config, {"case_dir": tmp_path.resolve(), "max_steps": None, "resume": None})]


def test_capture_option_is_scoped_to_posttrain(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["run.py", "train-base", "--config", "base.yaml", "--capture-score-components"])
    with pytest.raises(SystemExit) as exc:
        cli.run_case_cli("case", tmp_path)
    assert exc.value.code == 2
    assert "unrecognized arguments: --capture-score-components" in capsys.readouterr().err
