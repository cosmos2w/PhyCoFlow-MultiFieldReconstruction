"""Ensemble production orchestration requires a complete, unchanged development selection."""

import json
from pathlib import Path

import pytest
from test_kolmogorov_physics import load_case_module


def test_ensemble_runner_rejects_unverified_selection_before_accessing_source(
    tmp_path, monkeypatch
):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "cases/kolmogorov"))
    selection = tmp_path / "selection.json"
    selection.write_text(
        json.dumps({"selection": {"status": "incomplete"}, "fresh_confirmation_evaluated": False})
    )
    runner = load_case_module("scale_ensemble_run")
    with pytest.raises(ValueError, match="development"):
        runner.run_ensemble_suite(tmp_path / "missing_source", selection)
    assert not (tmp_path / "missing_source").exists()
