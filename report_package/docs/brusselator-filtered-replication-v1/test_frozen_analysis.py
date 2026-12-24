"""Hand-checkable replication effects; source 142 cannot rescue new-source failure."""

import numpy as np
import pytest
from frozen_analysis import ARMS, METRICS, analyze


def fixture():
    expected = {
        "seeds": [143, 144, 145, 146],
        "trajectory_ids": ["a", "b"],
        "frames": [1, 120, 239],
        "draws": 2,
    }
    records = {}
    for seed in expected["seeds"]:
        records[seed] = {}
        for arm in ARMS:
            factor = 0.5 if arm == "Filtered8" else 1.0
            records[seed][arm] = {
                "complete": True,
                "identity": {
                    "source_seed": seed,
                    "case": "brusselator",
                    "split": "validation",
                    "trajectory_ids": expected["trajectory_ids"],
                    "frames": expected["frames"],
                    "draws": 2,
                },
                "rows": [
                    {
                        "source_seed": seed,
                        "trajectory_id": ic,
                        "frame": frame,
                        "draw": draw,
                        "metrics": {
                            m: factor * (seed - 142) * (i + 1) for m in METRICS
                        },
                    }
                    for i, ic in enumerate(expected["trajectory_ids"])
                    for frame in expected["frames"]
                    for draw in range(2)
                ],
            }
    return records, expected


def test_crossed_replicates_preserve_exact_half_error_effect_and_all_sources():
    records, expected = fixture()
    result = analyze(records, expected)
    assert result["means"]["Frozen8"]["normalized_mse"] == 3.75
    assert result["means"]["Filtered8"]["normalized_mse"] == 1.875
    effect = result["contrasts"]["Filtered8 versus Frozen8+Filter"]["normalized_mse"]
    assert effect["relative_change_percent"] == -50
    np.testing.assert_allclose(effect["relative_ci95_percent"], [-50, -50])
    assert effect["difference"] == -1.875
    assert result["screen"]["decision"] == "pass_development_ordering"
    assert result["confirmation_claim"] is False
    assert len(result["per_source_means"]) == 4
    rng = np.random.default_rng(20260908)
    sampled_sources = rng.integers(4, size=(10000, 4))
    sampled_ics = rng.integers(2, size=(10000, 2))
    explicit = [
        np.mean([-0.5 * (s + 1) * (i + 1) for s in ss for i in ii])
        for ss, ii in zip(sampled_sources, sampled_ics, strict=True)
    ]
    np.testing.assert_allclose(
        effect["difference_ci95"], np.quantile(explicit, [0.025, 0.975])
    )


@pytest.mark.parametrize(
    "fault",
    [
        "missing_source",
        "design_source",
        "missing_arm",
        "duplicate",
        "partial",
        "test_split",
        "wrong_seed",
        "nonfinite",
        "missing_metric",
    ],
)
def test_rejects_incomplete_or_changed_cohort(fault):
    records, expected = fixture()
    record = records[143]["Filtered8"]
    if fault == "missing_source":
        del records[146]
    elif fault == "design_source":
        records[142] = records[143]
    elif fault == "missing_arm":
        del records[143]["Frozen8"]
    elif fault == "duplicate":
        record["rows"][-1] = record["rows"][0]
    elif fault == "partial":
        record["complete"] = False
    elif fault == "test_split":
        record["identity"]["split"] = "test"
    elif fault == "wrong_seed":
        record["rows"][0]["source_seed"] = 142
    elif fault == "nonfinite":
        record["rows"][0]["metrics"]["normalized_mse"] = np.nan
    else:
        del record["rows"][0]["metrics"]["v_gradient_error"]
    with pytest.raises(ValueError):
        analyze(records, expected)


@pytest.mark.parametrize(
    "adverse,decision",
    [(2, "uncertain_development_ordering"), (4, "fail_development_ordering")],
)
def test_adverse_source_is_retained_in_uncertain_and_failed_screens(adverse, decision):
    records, expected = fixture()
    for seed, arms in records.items():
        for arm, record in arms.items():
            difference = (adverse if seed == 146 else -1) if arm == "Filtered8" else 0
            for row in record["rows"]:
                row["metrics"] = {m: 10 + difference for m in METRICS}
    result = analyze(records, expected)
    assert result["screen"]["decision"] == decision
    effect = result["contrasts"]["Filtered8 versus Frozen8+Filter"]["v_gradient_error"]
    assert effect["worst_source_difference"] == adverse
    assert effect["leave_one_source_out_difference"]["146"] == -1


def test_zero_error_reference_has_unavailable_relative_effect_not_nan():
    import json

    records, expected = fixture()
    for arms in records.values():
        for record in arms.values():
            for row in record["rows"]:
                row["metrics"]["positivity_violation_mse"] = 0
    result = analyze(records, expected)
    effect = result["contrasts"]["Filtered8 versus Frozen8+Filter"][
        "positivity_violation_mse"
    ]
    assert (
        effect["relative_change_percent"] is None
        and effect["relative_ci95_percent"] is None
    )
    assert effect["difference_ci95"] == [0, 0]
    json.dumps(result, allow_nan=False)
