"""Report accumulation and the explicitly authorized coherence-first scope."""

import json
from copy import deepcopy

import pytest

from scripts.analysis import report_car_round11 as report


def test_state_curve_includes_group_projection_and_shape_remains_ph_only():
    components = {}
    for term, core, group in (("attraction", 5., 2.), ("separation", 2., .5), ("score", 3., 1.5)):
        components[f"state.total/{term}/weighted_contribution"] = core
        components[f"state.group_projection/{term}/weighted_contribution"] = group
    components["shape.self.ph.finite/score/weighted_contribution"] = .7
    components["shape.mutual.ph.essential/score/weighted_contribution"] = .2
    components["shape.self.location/score/weighted_contribution"] = 9.
    history = {"trailing_50_epochs": {"sampled_components": dict(components)},
               "raw_epochs": [{"sampled_components": components}]}

    attraction, separation, score = [report.sampled_component_values(history, "state.", term)[0]
                                     for term in ("attraction", "separation", "score")]
    assert (attraction, separation, score) == pytest.approx((7., 2.5, 4.5))
    assert attraction - separation == pytest.approx(score)
    assert report.sampled_component_values(history, "shape.", "score") == pytest.approx([.9])


def _coherence_inputs(tmp_path):
    def saved(name, value):
        path = tmp_path / name
        path.write_text(json.dumps(value))
        return report.ref(path)
    checkpoint = saved("checkpoint.json", {"literal_terminal": 1500})
    ids = [f"trajectory_000000:{i}" for i in range(9000, 9100)]
    panel = saved("panel.json", {"split": "test", "population": 1000, "sample_indices": list(range(100)),
        "sample_ids": ids, "sensor_count": 256, "members": {"ffm": 4, "senseiver": 1}})
    amendment = saved("authorization.json", {"schema": "car_round11_test100_authorization_v1", "status": "authorized",
        "member_rmse_ratio_limit": 1.05, "checkpoint": checkpoint,
        "scope": {"split": "test", "count": 100, "members": 4, "sensor_count": 256, "supports": ["native", "selected"],
                   "use_for_checkpoint_selection": False, "learning_authorized": False}})
    test = {"schema": "car_round11_fixed_test_readout_v1", "status": "completed", "split": "test", "members": 4,
        "authorization": amendment, "test_locked": False, "checkpoint_selection": False, "learning_authorized": False,
        "fixed_endpoint": {"arm": report.learning.extension.ARM, "epoch": 1500, "checkpoint": checkpoint},
        "sample_ids": ids, "panel": panel, "member_rmse_point_limit": 1.05}
    inputs = {"coherence_authorization": amendment, "test": saved("test.json", test),
        "decisions": {"terminal": {"arm": report.learning.extension.ARM, "epoch": 1500},
                       "preferred": {"arm": report.learning.extension.ARM, "epoch": 1500, "checkpoint": checkpoint}}}
    return inputs, test, saved


def test_report_test_scope_is_explicit_and_does_not_change_historical_default(tmp_path):
    assert report.coherence_scope({}) is None
    inputs, test, _ = _coherence_inputs(tmp_path)
    with pytest.raises(ValueError, match="explicit authorization and completed TEST"):
        report.coherence_scope({"test": inputs["test"]})
    result = report.coherence_scope(inputs)
    assert result["test"] == test
    assert result["authorization"] == inputs["coherence_authorization"]


def test_report_test_cannot_select_an_earlier_age_or_claim_a_locked_test(tmp_path):
    inputs, test, saved = _coherence_inputs(tmp_path)
    earlier = deepcopy(inputs)
    earlier["decisions"]["preferred"]["epoch"] = 1250
    with pytest.raises(ValueError, match="does not select an earlier checkpoint"):
        report.coherence_scope(earlier)
    test["test_locked"] = True
    inputs["test"] = saved("test_locked.json", test)
    with pytest.raises(ValueError, match="truthful fixed-terminal TEST"):
        report.coherence_scope(inputs)


def test_report_rmse_guard_uses_member_risk_and_exposes_mean_cost_separately():
    field = {"SOURCE": {"member_mse": 1., "ensemble_mean_mse": .5},
                 "candidate": {"member_mse": 1.1025, "ensemble_mean_mse": .72}}
    result = report.field_costs(field)
    assert result["member_rmse_ratio"] == pytest.approx(1.05)
    assert result["member_rmse_guard_pass"] is True
    assert result["ensemble_mean_rmse_ratio"] == pytest.approx(1.2)
    # Old 1.03/1.05 MSE flags must not replace the accepted 5% RMSE guard.
    assert result["member_mse_ratio"] > 1.05
    field["candidate"]["member_mse"] += 1e-8
    assert report.field_costs(field)["member_rmse_guard_pass"] is False


def test_only_explicit_coherence_proposal_supports_the_bounded_1700_question():
    proposal = {"recommendation": "propose_continuation", "requested_endpoint_epoch": 1700}
    report.proposal_horizon(proposal, coherence_first=True)
    with pytest.raises(ValueError, match="may request 2000"):
        report.proposal_horizon(proposal)
    proposal["requested_endpoint_epoch"] = 2000
    report.proposal_horizon(proposal)
    with pytest.raises(ValueError, match="may request 1700"):
        report.proposal_horizon(proposal, coherence_first=True)
