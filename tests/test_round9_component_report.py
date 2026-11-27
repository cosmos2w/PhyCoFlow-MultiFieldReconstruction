"""Saved component summaries preserve the original scientific definitions."""
from copy import deepcopy

import numpy as np
import pytest

from scripts.analysis import car_round8_learning_summary as round8
from scripts.analysis import car_round9_learning_readout as round9


def _state_endpoint(arm, change):
    ids = ["condition_1", "condition_2", "condition_3"]
    records = []
    for index, sample_id in enumerate(ids):
        models = {}
        for side in ("SOURCE", "candidate"):
            shift = change * (index + 1) if side == "candidate" else 0.
            models[side] = {"state_groups": {
                "marginal": [2. + shift, .5, 1.5 + shift],
                "mixed": [1. + shift / 2., .2, .8 + shift / 2.]},
                "piece_mean": {"signed_error_mean_member": [[.1]],
                               "absolute_error_mean_member": [[.2]]}}
        records.append({"sample_id": sample_id, "models": models})
    return {"arm": arm, "assessment": {"sample_ids": ids, "field_order": ["field"]},
            "relation": {"records": records, "state_group_weights": {"marginal": 2., "mixed": .5},
                         "state_frozen_train_unit": .3, "definitions": {"state_groups": "saved root distances"},
                         "piece_geometry": {"unit_space": "model_units", "field_order": ["field"],
                                            "piece_indices": [0], "mass_fractions": [1.]}}}


def test_state_components_use_saved_round8_detail_and_mark_absence():
    endpoint = _state_endpoint("ProgressiveBudget_BaseShape", .1)
    indices = np.asarray([[0, 1, 2], [2, 2, 1], [0, 0, 1]])
    arrays, summaries, metadata = round9.state_group_components(endpoint, indices)
    expected = round8.detail_comparison({endpoint["arm"]: endpoint}, indices)["state_groups"]
    assert metadata["status"] == "available"
    assert metadata["frozen_group_weights"] == {"marginal": 2., "mixed": .5}
    assert metadata["frozen_train_unit"] == .3
    assert metadata["nonadditive_to_total_state"] is True
    for group in ("marginal", "mixed"):
        assert summaries[group]["source_mean"] == expected[group]["SOURCE_mean"]
        assert summaries[group]["candidate_mean"] == expected[group][endpoint["arm"] + "_mean"]
        assert summaries[group]["candidate_minus_source"] == expected[group][endpoint["arm"] + "_minus_SOURCE"]
        for side in ("SOURCE", "candidate"):
            np.testing.assert_allclose(arrays[side][group][:, 0] - arrays[side][group][:, 1],
                                       arrays[side][group][:, 2])
    absent = deepcopy(endpoint)
    for record in absent["relation"]["records"]:
        for model in record["models"].values():
            del model["state_groups"]
    assert round9.state_group_components(absent, indices)[2]["status"] == "unavailable"
    broken = deepcopy(endpoint)
    broken["relation"]["records"][0]["models"]["candidate"]["state_groups"]["mixed"][2] += .5
    with pytest.raises(ValueError, match="invalid State mixed"):
        round9.state_group_components(broken, indices)
    del broken["relation"]["records"][0]["models"]["candidate"]["state_groups"]
    with pytest.raises(ValueError, match="incomplete saved State"):
        round9.state_group_components(broken, indices)


def test_state_treatment_contrast_is_paired_round8_detail():
    left = _state_endpoint("ProgressiveBudget_BaseShape", .2)
    right = _state_endpoint("StaticBudget_BaseShape", .1)
    indices = np.asarray([[0, 1, 2], [2, 2, 1], [0, 0, 1]])

    def measured(endpoint):
        state, _, _ = round9.state_group_components(endpoint, indices)
        components = {side: {"State groups": state[side], "Scale blocks": {}, "PH Shape components": {}}
                      for side in ("SOURCE", "candidate")}
        families = {side: {"State": np.ones((3, 3))} for side in ("SOURCE", "candidate")}
        risk = {"member_mse": np.ones((3, 1))}
        return {"endpoint": endpoint, "arrays": [families, components, risk, risk]}

    result = round9._contrast(measured(left), measured(right), indices)
    expected = round8.detail_comparison({right["arm"]: right, left["arm"]: left}, indices)["state_groups"]
    for group in ("marginal", "mixed"):
        assert result["components"]["State groups"][group] == expected[group]["paired_contrast"]
    altered = deepcopy(left)
    altered["relation"]["state_group_weights"]["mixed"] = .6
    with pytest.raises(ValueError, match="State group or piece geometry differs"):
        round9._contrast(measured(altered), measured(right), indices)


def test_scale_blocks_remain_raw_and_fixed_factors_reconstruct_the_aggregate():
    prefit = {"scale.signed": .2, "scale.joint": .8, "scale.log_power_self": .3,
              "scale.rho": .4, "scale.third_order": .6}
    factors = {key: prefit["scale." + key] * (.25 if key == "joint" else 1.) for key in round8.BLOCKS}
    assessment = {"per_condition_scores": {side: [] for side in ("SOURCE", "candidate")}}
    decomposition = {"prefit_coefficients": prefit, "records": []}
    relation, position = {"records": []}, {"records": []}
    expected_raw = {}
    for index in range(100):
        scale_models, relation_models, position_models = {}, {}, {}
        for side, shift in (("SOURCE", 0.), ("candidate", .1)):
            blocks = {key: {"attraction": value + shift, "separation": .2 * (value + shift),
                            "score": .8 * (value + shift)}
                      for key, value in zip(round8.BLOCKS, (1., 2., 3., 4., 5.), strict=True)}
            if index == 0:
                expected_raw[side] = blocks
            aggregate_score = sum(factors[key] * blocks[key]["score"] for key in round8.BLOCKS)
            scale_models[side] = {"blocks": blocks, "definitions": {"Complete_Expanded_Prefit": aggregate_score}}
            relation_models[side] = {"state": [1., .25, .75]}
            score = {"state": .75}
            for kind in ("self", "mutual"):
                for category in ("finite", "essential"):
                    score[f"shape.{kind}.{category}.attraction"] = .2
                    score[f"shape.{kind}.{category}.separation"] = .05
            assessment["per_condition_scores"][side].append(score)
            position_models[side] = {kind: {"ph_ARS": [.4, .1, .3],
                "location_unit_matched_ARS": [.1, .03, .07], "combined_ARS": [.1, .03, .07],
                "native_location_unit_matched_ARS": [.1, .03, .07]} for kind in ("self", "mutual")}
        decomposition["records"].append({"models": scale_models})
        relation["records"].append({"models": relation_models})
        position["records"].append({"models": position_models})
    endpoint = {"assessment": assessment, "decomposition": decomposition, "relation": relation, "position": position}
    families, saved_factors = round8.family_arrays(endpoint)
    components = round8.component_arrays(endpoint)
    assert saved_factors == factors
    assert saved_factors["joint"] == pytest.approx(.2)
    for side in ("SOURCE", "candidate"):
        for key in round8.BLOCKS:
            np.testing.assert_allclose(components[side]["Scale blocks"][key][0],
                [expected_raw[side][key][term] for term in round8.TERMS])
        weighted = sum(saved_factors[key] * components[side]["Scale blocks"][key] for key in round8.BLOCKS)
        np.testing.assert_allclose(weighted, families[side]["Complete expanded Scale"])
