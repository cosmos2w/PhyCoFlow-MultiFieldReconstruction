"""Round 10 sampled-action exposure is distinct from epoch-mean trapezoids."""

import numpy as np
import pytest

from scripts.analysis.car_round10_learning_readout import _action_exposure_summary


def records(drifts, reference, bound, floor, steps):
    reference = np.asarray(reference, dtype=float)
    denominator = np.maximum(reference, floor)
    values = np.asarray(drifts, dtype=float)
    rows = []
    for index, drift in enumerate(values):
        risk = reference + drift * denominator
        rows.append({
            "step": index + 1,
            "fidelity_control_epoch": index / steps,
            "field_measured_risk_drift": {"field": float(drift[0])},
            "field_violation": {"field": float(((risk - bound) / denominator)[0])},
        })
    means = ((reference + values * denominator) / reference).reshape(-1, steps, 1).mean(axis=1)
    return rows, means


def test_floor_and_allowance_reconstruct_source_relative_action_risk():
    # The floor doubles q's contribution to M/M0-1; the final bound is not M0.
    reference, bound, floor, steps = np.array([0.5]), np.array([0.7]), np.array([1.0]), 2
    actions, means = records([[0.25], [-0.125]], reference, bound, floor, steps)
    summary = _action_exposure_summary(actions, fields=["field"], reference=reference, bound=bound,
        floor=floor, steps_per_epoch=steps, epoch_ratios=means)
    assert summary["complete_0_to_endpoint"] == {
        "epochs": [0, 1], "actions": 2, "positive_drift_area": pytest.approx([0.25])}
    assert summary["early_0_100"] is None
    assert summary["max_epoch_mean_absolute_difference"] == 0


def test_action_clipping_precedes_epoch_aggregation():
    reference, bound, floor, steps = np.array([1.0]), np.array([1.1]), np.array([1e-8]), 2
    actions, means = records([[0.4], [-0.4]], reference, bound, floor, steps)
    summary = _action_exposure_summary(actions, fields=["field"], reference=reference, bound=bound,
        floor=floor, steps_per_epoch=steps, epoch_ratios=means)
    assert means[0, 0] == pytest.approx(1.0)
    assert summary["complete_0_to_endpoint"]["positive_drift_area"] == pytest.approx([0.2])
    actions, means = records([[0.4], [-0.4]] * 102, reference, bound, floor, steps)
    extended = _action_exposure_summary(actions, fields=["field"], reference=reference, bound=bound,
        floor=floor, steps_per_epoch=steps, epoch_ratios=means)
    assert extended["early_0_100"]["positive_drift_area"] == pytest.approx([20.0])
    assert extended["complete_0_to_endpoint"]["positive_drift_area"] == pytest.approx([20.4])


def test_incomplete_prefix_incompatible_violation_or_epoch_mean_is_rejected():
    reference, bound, floor, steps = np.array([1.0]), np.array([1.1]), np.array([1e-8]), 2
    actions, means = records([[0.4], [-0.4], [0.2], [-0.1]], reference, bound, floor, steps)
    kwargs = {"fields": ["field"], "reference": reference, "bound": bound, "floor": floor,
                  "steps_per_epoch": steps, "epoch_ratios": means}
    with pytest.raises(ValueError, match="contiguous action prefix"):
        _action_exposure_summary(actions[:-1], **kwargs)
    changed = [dict(row, field_violation=dict(row["field_violation"])) for row in actions]
    changed[0]["field_violation"]["field"] += 0.1
    with pytest.raises(ValueError, match="allowance-adjusted"):
        _action_exposure_summary(changed, **kwargs)
    with pytest.raises(ValueError, match="epoch means"):
        _action_exposure_summary(actions, **dict(kwargs, epoch_ratios=means + 0.01))
