"""Behavior checks for the independent numerical replay."""
import copy

import pytest
from analysis import analyze
from test_analysis import fixture
from verify import verify_records


def test_independent_replay_known_interval_and_separate_screens():
    records, expected = fixture()
    result = verify_records(records, expected, analyze(records, expected))
    assert result == {'means': 550, 'contrasts_and_intervals': 220, 'screens': 3}


@pytest.mark.parametrize('fault', ['mean', 'interval', 'screen', 'coverage'])
def test_replay_rejects_corrupted_scientific_result(fault):
    records, expected = fixture()
    reported = copy.deepcopy(analyze(records, expected))
    if fault == 'mean':
        reported['means']['Align32']['normalized_mse'] += .01
    elif fault == 'interval':
        reported['comparisons']['Frozen32']['normalized_mse']['difference_ci95'][1] += .01
    elif fault == 'screen':
        reported['screens']['training_call_advantage']['mean_order_passed'] = True
    else:
        records['Align32']['rows'].pop()
    with pytest.raises(ValueError):
        verify_records(records, expected, reported)
