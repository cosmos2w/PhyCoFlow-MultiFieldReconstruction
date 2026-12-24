"""Uncertainty uses matched trajectory/seed clusters, never individual frames."""

from test_kolmogorov_physics import load_case_module


def test_paired_interval_is_invariant_to_repeating_correlated_frames():
    analysis = load_case_module("analyze_canonical")
    rows = []
    for seed in [42, 43, 44]:
        for trajectory in range(6):
            for arm, multiplier in [("PDE", 1.0), ("ABC", 0.95)]:
                rows.append(
                    {
                        "seed": seed,
                        "trajectory": trajectory,
                        "arm": arm,
                        "error": multiplier * (trajectory + 1),
                    }
                )
    result = analysis.paired_ratio_interval(rows, "ABC", "PDE", "error", draws=500)
    duplicated = analysis.paired_ratio_interval(rows * 4, "ABC", "PDE", "error", draws=500)
    assert result == duplicated
    assert abs(result["relative_change"] + 0.05) < 1e-12
    assert result["seeds"] == 3
    assert result["trajectories"] == 6


def test_frozen_validation_selection_cannot_be_replaced(tmp_path):
    import json

    import pytest

    analysis = load_case_module("analyze_canonical")
    path = tmp_path / "selection.json"
    selected = {
        "status": "selected on validation only",
        "candidate": "B_w0.1",
        "reference": "PDE_w0.1",
    }
    analysis.freeze_selection(path, selected)
    analysis.freeze_selection(path, selected)
    with pytest.raises(ValueError, match="frozen"):
        analysis.freeze_selection(path, {**selected, "candidate": "A_w1"})
    assert json.loads(path.read_text()) == selected
