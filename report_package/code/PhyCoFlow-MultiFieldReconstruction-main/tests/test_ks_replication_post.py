"""Frozen recipes retain failed activity without opening another search."""

import hashlib
import json
from pathlib import Path

import pytest
import torch
from test_canonical_matched_execution import residual_fixture


def test_fixed_recipes_match_selection_and_cannot_train_before_calibration(tmp_path):
    from cases.canonical_replication.ks_post import FixedRecipes, fixed_recipes

    workspace = Path(__file__).resolve().parents[3]
    frozen = json.loads(
        (workspace / "docs/ks-residual-replication-v1/preparation-v1/recipes.json").read_text()
    )
    assert fixed_recipes() == frozen
    source, settings = residual_fixture(tmp_path)
    try:
        runner = FixedRecipes(source, settings)
        assert len(runner.candidates) == 10
        assert set(runner.posts) == {2e-5, 1.6e-4}
        with pytest.raises(RuntimeError, match="activity gate"):
            runner.train_candidate("Data_lr2e-05_w0", max_updates=1)
        assert not list(runner.output.rglob("resume.pt"))
    finally:
        source.data.close()


def test_real_activity_retains_unavailable_recipes_and_selected_data_budget(tmp_path):
    from cases.canonical_replication.ks_post import FixedRecipes

    source, settings = residual_fixture(tmp_path)
    torch.set_num_threads(1)
    try:
        runner = FixedRecipes(source, settings)
        original = (source.output / "Base/best.pt").read_bytes()
        gate = runner.prepare()
        assert gate["complete"] and gate["proceed"]
        assert len(gate["calibrations"]) == 2
        assert len(gate["availability"]) == 10
        assert gate["engineering_only"] is True
        calibration = runner.posts[2e-5].output / "calibration.json"
        sidecar = calibration.with_suffix(".sha256.json")
        originals = {p: p.read_bytes() for p in (calibration, sidecar)}
        changed = json.loads(calibration.read_text())
        changed["records"][0]["sample_ids"][0] = "held-out-IC:all"
        calibration.write_text(json.dumps(changed))
        sidecar.write_text(
            json.dumps({"sha256": hashlib.sha256(calibration.read_bytes()).hexdigest()})
        )
        with pytest.raises(ValueError, match="training batches"):
            runner.verify_ready()
        for path, content in originals.items():
            path.write_bytes(content)
        for recipe in runner.candidates.values():
            available = not set(recipe["arm"].split("+")) & set(gate["inactive_families"])
            assert gate["availability"][recipe["id"]]["available"] == available
            if not available:
                with pytest.raises(ValueError, match="unavailable"):
                    runner.train_candidate(recipe["id"], max_updates=1)
        first = runner.train_candidate("Data_lr2e-05_w0", max_updates=1)
        assert first == {"complete": False, "step": 1}
        with pytest.raises(ValueError, match="completed"):
            runner.evaluate_candidate("Data_lr2e-05_w0")
        complete = runner.train_candidate("Data_lr2e-05_w0")
        assert complete["steps"] == 300
        history = json.loads((runner.posts[2e-5].output / "Data/history.json").read_text())
        assert [r["step"] for r in history] == list(range(0, 301, 50))
        assert complete["selected_step"] == min(history, key=lambda r: r["validation_mse"])["step"]
        evaluation = runner.evaluate_candidate("Data_lr2e-05_w0")
        assert len(evaluation["rows"]) == 2 and evaluation["identity"]["draws"] == 2
        assert (source.output / "Base/best.pt").read_bytes() == original
        assert len(runner.candidates) == 10
    finally:
        source.data.close()
