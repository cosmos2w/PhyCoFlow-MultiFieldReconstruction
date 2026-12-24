"""Independent replay behavior checks using existing synthetic records."""
import copy

import pytest
from test_analysis import fixture


def test_replay_known_paired_effect_and_roles():
    from analysis import analyze
    from verify import verify_records

    plan, expected, records = fixture()
    reported = analyze(plan, records, expected)
    assert verify_records(plan, expected, records, reported)['means'] == 135


@pytest.mark.parametrize('fault', ['mean', 'interval', 'role', 'guard', 'missing_row'])
def test_replay_rejects_changed_results(fault):
    from analysis import analyze
    from verify import verify_records

    plan, expected, records = fixture()
    reported = copy.deepcopy(analyze(plan, records, expected))
    if fault == 'mean':
        reported['means']['Base']['normalized_mse'] += .01
    elif fault == 'interval':
        reported['contrasts']['Coherence strategy versus Data strategy']['normalized_mse']['difference_ci95'][1] += .01
    elif fault == 'role':
        reported['roles']['Coherence strategy'] = 'Base'
    elif fault == 'guard':
        reported['selection']['candidates'][0]['mse_guard_passed'] = False
    else:
        records['Base']['rows'].pop()
    with pytest.raises(ValueError):
        verify_records(plan, expected, records, reported)


@pytest.mark.parametrize('scenario', ['zero_control', 'failed_coherence_guard', 'full_grid'])
def test_replay_preserves_zero_ratios_failed_guards_and_full_combinations(scenario):
    from analysis import analyze
    from cases.canonical_matched.plan import build_search
    from verify import verify_records

    plan, expected, records = fixture()
    if scenario == 'zero_control':
        for row in records['Base']['rows']:
            row['metrics'] = {m: 0. for m in row['metrics']}
    elif scenario == 'failed_coherence_guard':
        for candidate in plan['candidates']:
            if candidate['strategy'] == 'coherence':
                for row in records[candidate['id']]['rows']:
                    row['metrics']['normalized_mse'] = 2.
    else:
        template = records['Base']
        plan = build_search(inactive_families=[])
        records = {name: copy.deepcopy(template) for name in
                   [v['id'] for v in plan['candidates']] + ['Base', 'Interpolation']}
        for candidate in plan['candidates']:
            if candidate['arm'] == 'A+B_SF+C':
                for row in records[candidate['id']]['rows']:
                    for metric in ('derivative_composite_error', 'temporal_derivative_error', 'curvature_error'):
                        row['metrics'][metric] = .8
    reported = analyze(plan, records, expected)
    result = verify_records(plan, expected, records, reported)
    assert result['candidates_and_guards'] == len(plan['candidates'])
    if scenario == 'full_grid':
        assert result['means'] == 765 and result['contrasts_and_intervals'] == 150
