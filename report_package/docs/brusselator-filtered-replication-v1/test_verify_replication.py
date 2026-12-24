"""Independent verifier must detect altered means, intervals and decisions."""

import copy

import pytest
from frozen_analysis import analyze
from test_frozen_analysis import fixture
from verify_replication import verify_records


def test_independent_multiplicity_replay_matches_complete_analysis():
    records, expected = fixture()
    result = verify_records(records, expected, analyze(records, expected))
    assert result["means"] == 1650
    assert result["contrasts_with_intervals"] == 385
    assert result["screens"] == 1


@pytest.mark.parametrize(
    "fault",
    ["mean", "per_source", "interval", "worst", "leave_one_out", "screen", "scope"],
)
def test_independent_replay_rejects_changed_numbers_and_scope(fault):
    records, expected = fixture()
    original = analyze(records, expected)
    changed = copy.deepcopy(original)
    effect = changed["contrasts"]["Filtered8 versus Frozen8+Filter"]["normalized_mse"]
    if fault == "mean":
        changed["means"]["Filtered8"]["normalized_mse"] += 0.01
    elif fault == "per_source":
        changed["per_source_means"]["146"]["Filtered8"]["normalized_mse"] += 0.01
    elif fault == "interval":
        effect["relative_ci95_percent"][1] += 0.01
    elif fault == "worst":
        effect["worst_source_difference"] += 0.01
    elif fault == "leave_one_out":
        effect["leave_one_source_out_difference"]["146"] += 0.01
    elif fault == "screen":
        changed["screen"]["decision"] = "fail_development_ordering"
    else:
        changed["confirmation_claim"] = True
    with pytest.raises(ValueError):
        verify_records(records, expected, changed)
