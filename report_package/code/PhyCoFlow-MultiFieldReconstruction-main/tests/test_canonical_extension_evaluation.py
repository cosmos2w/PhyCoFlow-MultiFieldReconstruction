"""Complete draw/frame coverage and trajectory-level evidence caches."""

import json

import pytest
from test_canonical_extension_numerics import case_module
from test_canonical_extension_post import source_experiment


def test_evaluation_preserves_draws_and_rejects_changed_cached_metrics(tmp_path):
    evaluate = case_module("canonical_extension", "evaluation").evaluate_checkpoint
    exp = source_experiment(tmp_path)
    path = tmp_path / "evaluation.json"
    result = evaluate(exp, "Base/best.pt", path, split="test", draws=2, batch_size=2)
    assert result["complete"] is True
    assert len(result["rows"]) == 2
    assert {r["draw"] for r in result["rows"]} == {0, 1}
    assert len({r["trajectory_id"] for r in result["rows"]}) == 1
    assert all("derivative_composite_error" in r["metrics"] for r in result["rows"])
    assert evaluate(exp, "Base/best.pt", path, split="test", draws=2, batch_size=2) == result
    altered = json.loads(path.read_text())
    altered["rows"][0]["metrics"]["normalized_mse"] = -1
    path.write_text(json.dumps(altered))
    with pytest.raises(ValueError, match="checksum"):
        evaluate(exp, "Base/best.pt", path, split="test", draws=2, batch_size=2)
    exp.data.close()
