"""New allowance decisions retain the saved J4 risk and interval definitions."""

import numpy as np
import pytest

from scripts.analysis import car_round11_learning_readout as readout


def _endpoint(ratios=(1.03, 1.05), *, source_level=(1.0, 2.0), allowance=0.03):
    source = np.broadcast_to(source_level, (100, 2)).copy()
    child = source * np.asarray(ratios)

    def records(member):
        variance = member * 0.2
        mean = member - 0.75 * variance
        signed = mean - 0.25 * variance
        return [{"member_mse": member[index].tolist(), "ensemble_mean_mse": mean[index].tolist(),
                 "signed_mean_risk": signed[index].tolist(), "unbiased_member_variance": variance[index].tolist()}
                for index in range(100)]

    return {"declared_allowance": allowance, "assessment": {
        "field_order": ["velocity", "tracer"], "field_units": ["unknown", "unknown"],
        "sample_ids": readout.VALIDATION_IDS, "members": 4, "split": "validation",
        "per_condition_fields": {"SOURCE": records(source), "candidate": records(child)},
    }}


def _sample():
    return np.asarray([np.arange(100), np.zeros(100, dtype=int), np.full(100, 99, dtype=int)])


def test_three_and_five_percent_limits_are_inclusive_point_decisions():
    assert readout.point_limits([1.03, 1.030001], allowance=0.03)["field_pass"] == [True, False]
    assert readout.point_limits([1.05, 1.050001], allowance=0.05)["field_pass"] == [True, False]
    assert readout.point_limits([1.03, 1.05], allowance=0.05)["all_fields_pass"] is True
    assert readout.point_limits([None, 1.05], allowance=0.03)["all_fields_pass"] is False
    assert readout.point_limits([None, 1.02], allowance=0.03)["all_fields_pass"] is None


def test_absolute_field_mse_rmse_spread_and_declared_allowance_remain_separate():
    result = readout.field_statistics(_endpoint(), _sample(), _sample())
    first, second = result["fields"]
    assert first["candidate"]["member_mse"] == pytest.approx(1.03)
    assert first["candidate"]["member_rmse"] == pytest.approx(np.sqrt(1.03))
    assert first["candidate"]["population_spread"] == pytest.approx(0.75 * 0.2 * 1.03)
    assert first["candidate"]["population_spread_rms"] == pytest.approx(np.sqrt(0.75 * 0.2 * 1.03))
    assert second["unit"] == "unknown"
    assert result["point_decisions"]["1.03"]["field_pass"] == [True, False]
    assert result["point_decisions"]["1.05"]["field_pass"] == [True, True]
    assert result["point_decisions"]["declared"]["point_limit"] == 1.03
    assert result["point_decisions"]["declared"]["all_fields_pass"] is False


def test_near_zero_source_uses_raw_differences_without_a_ratio_gate():
    result = readout.field_statistics(_endpoint(source_level=(1e-20, 2.0)), _sample(), _sample())
    row = result["fields"][0]
    assert row["member_ratio"] is None and row["member_ratio_interval_95"] is None
    assert row["candidate_minus_source"]["member_mse"] == pytest.approx(0.03e-20, rel=1e-10, abs=0)
    assert result["point_decisions"]["declared"]["all_fields_pass"] is False
    assert row["point_pass"] == {"1.03": None, "1.05": None}


def test_rmse_difference_pools_before_the_square_root_and_preserves_paired_resamples():
    source = np.asarray([[1.0], [9.0]])
    child = np.asarray([[4.0], [16.0]])
    indices = np.asarray([[0, 1], [0, 0], [1, 1]])
    result = readout.pooled_root_difference(child, source, indices)
    expected = np.sqrt(child.mean()) - np.sqrt(source.mean())
    assert result["mean"] == pytest.approx([expected])
    assert expected != pytest.approx((np.sqrt(child) - np.sqrt(source)).mean())
    samples = np.asarray([np.sqrt(child[row].mean()) - np.sqrt(source[row].mean()) for row in indices])
    np.testing.assert_allclose(result["interval_95"], np.quantile(samples, [.025, .975])[:, None])


def test_frame_and_temporal_bootstrap_keep_existing_seed_and_contiguous_groups():
    paired, blocks = readout.sample_indices()
    assert paired.shape == blocks.shape == (2000, 100)
    rng = np.random.default_rng(6042026)
    np.testing.assert_array_equal(paired, rng.integers(0, 100, size=(2000, 100)))
    for group in blocks.reshape(2000, 10, 10)[0]:
        np.testing.assert_array_equal(group, np.arange(group[0], group[0] + 10))
        assert group[0] % 10 == 0


def test_planned_pairs_keep_literal_ages_and_do_not_create_an_all_pairs_sweep():
    items = {name: {"kind": "historical", "endpoint": {"epoch": int(name[-3:]), "arm": "historical"}}
             for name in readout.HISTORICAL}
    lower, higher = "three_percent_300", "five_percent_300"
    items[lower] = {"kind": "round11", "endpoint": {"epoch": 300, "arm": "Progressive100_MemberMSE03_BaseShape"}}
    items[higher] = {"kind": "round11", "endpoint": {"epoch": 300, "arm": "Progressive100_MemberMSE05_BaseShape"}}
    final = "three_percent_1000"
    items[final] = {"kind": "round11", "endpoint": {"epoch": 1000, "arm": "Progressive100_MemberMSE03_BaseShape"}}
    pairs = readout.comparison_pairs(items)
    assert (lower, higher) in pairs
    assert (lower, "R10_Base300") in pairs
    assert (final, "R10_Base1000") in pairs
    assert (final, "R9_StaticBase300") in pairs
    assert (final, lower) in pairs
    assert (higher, "R10_Base1000") not in pairs
