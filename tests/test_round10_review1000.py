"""Focused endpoint-review contracts; no model or campaign data is read."""
import copy

import numpy as np
import pytest

from scripts.analysis import car_round10_review1000 as review


def test_state_groups_compare_distinct_ages_of_the_same_arm():
    ids = ['frame0', 'frame1', 'frame2']

    def make_endpoint(candidate_attraction, epoch):
        def model(attraction):
            triplet = [attraction, 1., attraction - 1.]
            return {'state_groups': {'marginal': triplet, 'mixed': triplet},
                    'piece_mean': {'signed_error_mean_member': [[0.]],
                                   'absolute_error_mean_member': [[0.]]}}
        relation = {'piece_geometry': {'unit_space': 'model_units', 'field_order': ['T'],
                                       'piece_indices': [0], 'mass_fractions': [1.]},
                    'state_group_weights': {'marginal': 1., 'mixed': 1.},
                    'state_frozen_train_unit': 1., 'definitions': {'state_groups': 'frozen'},
                    'records': [{'sample_id': sid, 'models': {'SOURCE': model(3.),
                                 'candidate': model(candidate_attraction)}} for sid in ids]}
        endpoint = {'arm': 'Progressive100_BaseShape', 'epoch': epoch, 'relation': relation,
                    'assessment': {'field_order': ['T'], 'sample_ids': ids}}
        family = {'candidate': {'State': np.tile([candidate_attraction, 1., candidate_attraction - 1.], (3, 1))}}
        component = {'candidate': {'Scale blocks': {}, 'PH Shape components': {},
                     'State groups': {'marginal': True, 'mixed': True}}}
        risk = {'member_mse': np.ones((3, 1))}
        return {'endpoint': endpoint, 'arrays': [family, component, risk, risk]}

    earlier, later = make_endpoint(4., 500), make_endpoint(6., 1000)
    indices = np.array([[0, 1, 2], [2, 2, 2]])
    result = review.endpoint_contrast(later, earlier, indices)
    for group in ('marginal', 'mixed'):
        contrast = result['components']['State groups'][group]
        assert contrast['mean'] == pytest.approx([2., 0., 2.])
        assert contrast['interval_95'][0] == pytest.approx([2., 0., 2.])
        assert contrast['interval_95'][1] == pytest.approx([2., 0., 2.])
    assert earlier['endpoint']['arm'] == later['endpoint']['arm'] == 'Progressive100_BaseShape'


def test_point_rule_does_not_turn_interval_crossing_into_a_new_gate():
    ratios = {'ratio_mean': [1.10, 1.10001, 1.09],
              'ratio_interval_95': [[1.08, 1.08, 1.05], [1.12, 1.12, 1.15]]}
    assert review.field_point_passes(ratios) == [True, False, True]


def test_population_contract_uses_each_matched_source_denominator():
    populations = {'schema': 'car_round10_metric_populations_v1', 'test_locked': True,
                   'field_order': ['CH4', 'T'], 'populations': [
                       {'name': 'online_training', 'source_member_mse': [1., 2.]},
                       {'name': 'fixed_train_startup', 'source_member_mse': [3., 4.]},
                       {'name': 'fixed_train_transfer', 'source_member_mse': [5., 6.]},
                       {'name': 'validation', 'source_member_mse': [7., 8.]},
                   ]}
    fields = lambda values: [{'source': {'member_mse': value}} for value in values]
    out = {'validation': {'field_order': ['CH4', 'T']},
           'histories': {'arm': {'reference_member_mse': [1., 2.]}},
           'startup': {'panels': [{'label': 'SOURCE', 'epoch': 0, 'member': [3., 4.]}]},
           'endpoints': [{'metrics': {'field': fields([7., 8.])}}],
           'transfer': {'status': 'completed', 'endpoints': [{'metrics': {'field': fields([5., 6.])}}]}}
    assert set(review.check_metric_populations(out, populations)) == {
        'online_training', 'fixed_train_startup', 'fixed_train_transfer', 'validation'}
    changed = copy.deepcopy(out)
    changed['transfer']['endpoints'][0]['metrics']['field'] = fields([7., 8.])
    with pytest.raises(ValueError, match='fixed transfer TRAIN'):
        review.check_metric_populations(changed, populations)


def test_age_risk_contrast_uses_paired_sources_and_j4_spread():
    source = {'member_mse': np.ones((2, 1)), 'ensemble_mean_mse': np.ones((2, 1)),
              'unbiased_member_variance': np.ones((2, 1))}
    child_old = {k: np.ones((2, 1)) for k in source}
    child_new = {'member_mse': np.full((2, 1), 2.5), 'ensemble_mean_mse': np.full((2, 1), 1.75),
                 'unbiased_member_variance': np.full((2, 1), 2.)}
    left = {'arrays': [None, None, source, child_new]}
    right = {'arrays': [None, None, source, child_old]}
    indices = np.array([[0, 1], [0, 0]])
    result = review.field_risk_contrast(left, right, indices)
    assert result['member_mse']['mean'] == pytest.approx([1.5])
    assert result['ensemble_mean_mse']['mean'] == pytest.approx([.75])
    assert result['j4_spread']['mean'] == pytest.approx([.75])
    wrong = {'arrays': [None, None, {**source, 'member_mse': np.full((2, 1), 2.)}, child_old]}
    with pytest.raises(ValueError, match='matched SOURCE'):
        review.field_risk_contrast(left, wrong, indices)
