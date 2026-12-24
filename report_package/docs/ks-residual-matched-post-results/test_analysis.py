"""Behavior checks for prospective descriptive analysis, using synthetic values."""
import sys
from pathlib import Path

import pytest

PROJECT = Path(__file__).resolve().parents[2] / 'code/PhyCoFlow-MultiFieldReconstruction-main'
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / 'src'))


def fixture():
    from cases.canonical_matched.collection import METRICS
    from cases.canonical_matched.plan import build_search

    plan = build_search(inactive_families=['B_SF', 'C'])
    expected = {'case': 'ks', 'source_seed': 142, 'split': 'validation',
                'trajectory_ids': ['a', 'b'], 'frames': [None], 'draws': 2}
    records = {}
    for name in [r['id'] for r in plan['candidates']] + ['Base', 'Interpolation']:
        phy = .5 if name == 'A_lr2e-05_w1' else 1.
        values = {m: phy for m in METRICS}
        values['normalized_mse'] = 1.
        records[name] = {'complete': True, 'identity': expected.copy(),
                         'rows': [{'source_seed': 142, 'trajectory_id': i, 'frame': None,
                                   'draw': draw, 'metrics': values.copy()}
                                  for i in ('a', 'b') for draw in (0, 1)]}
        if name == 'A_lr2e-05_w1':
            for row in records[name]['rows']:
                # Each IC has the same mean effect despite differing draw errors.
                for metric in ('temporal_derivative_error', 'curvature_error', 'derivative_composite_error'):
                    row['metrics'][metric] = float(row['draw'])
    return plan, expected, records


def test_paired_descriptive_contrast_preserves_selected_roles_and_known_effect():
    from analysis import analyze

    plan, expected, records = fixture()
    result = analyze(plan, records, expected)
    assert result['roles']['Coherence strategy'] == 'A_lr2e-05_w1'
    contrast = result['contrasts']['Coherence strategy versus Data strategy']['derivative_composite_error']
    assert contrast['difference'] == -.5
    assert contrast['difference_ci95'] == [-.5, -.5]
    assert contrast['relative_change_percent'] == -50.
    assert result['confirmation_claim'] is False
    assert result['bootstrap']['source_seeds'] == 1


@pytest.mark.parametrize('corruption', ['missing_candidate', 'missing_draw', 'duplicate_draw', 'wrong_seed',
                                     'test_split', 'nonfinite', 'wrong_composite'])
def test_analysis_rejects_incomplete_or_inconsistent_evidence(corruption):
    from analysis import analyze

    plan, expected, records = fixture()
    name = next(iter(records))
    if corruption == 'missing_candidate':
        records.pop(name)
    elif corruption == 'missing_draw':
        records[name]['rows'].pop()
    elif corruption == 'duplicate_draw':
        records[name]['rows'].append(records[name]['rows'][0])
    elif corruption == 'wrong_seed':
        records[name]['rows'][0]['source_seed'] = 999
    elif corruption == 'test_split':
        records[name]['identity']['split'] = 'test'
    elif corruption == 'nonfinite':
        records[name]['rows'][0]['metrics']['normalized_mse'] = float('nan')
    else:
        records[name]['rows'][0]['metrics']['derivative_composite_error'] = 999.
    with pytest.raises(ValueError):
        analyze(plan, records, expected)


def test_zero_control_keeps_absolute_effect_without_fabricating_relative_effect():
    from analysis import analyze

    plan, expected, records = fixture()
    for row in records['Base']['rows']:
        row['metrics'] = {k: 0. for k in row['metrics']}
    result = analyze(plan, records, expected)
    c = result['contrasts']['Coherence strategy versus Base']['normalized_mse']
    assert c['relative_change_percent'] is None and c['relative_change_ci95_percent'] is None
    assert c['difference'] == 1. and c['difference_ci95'] == [1., 1.]
