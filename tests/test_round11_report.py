"""Report curves retain the actual sampled family aggregation."""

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
