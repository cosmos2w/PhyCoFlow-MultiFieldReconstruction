"""Complete synthetic search exercises the report's additional provenance binding."""
import hashlib
import json
import sys
from pathlib import Path

import pytest

PROJECT = Path(__file__).resolve().parents[2] / 'code/PhyCoFlow-MultiFieldReconstruction-main'
sys.path[:0] = [str(PROJECT), str(PROJECT / 'src'), str(PROJECT / 'tests')]


def fixture(tmp_path):
    from analysis import analyze
    from cases.canonical_matched.collection import collect_validation
    from test_canonical_matched_collection import digest, write
    from test_canonical_matched_collection import fixture as core_fixture

    output, lock = core_fixture(tmp_path)
    source = Path(lock['source_root'])
    collected = collect_validation(lock)
    records = {}
    completed = {}
    for candidate in lock['plan']['candidates']:
        name = candidate['id']
        path = output / 'validation' / (name + '.json')
        records[name] = json.loads(path.read_text())
        gate = {'passed': True, 'candidate': name, 'source_sha256': lock['source_sha256'],
                'post_hash': collected['completions'][name]['post_hash'], 'optimizer_step': 1,
                'peak_allocated_bytes': 24 * 1024**3, 'total_device_bytes': 80 * 1024**3}
        target = output / 'memory_gates' / (name + '.json')
        write(target, gate)
        write(target.with_suffix('.sha256.json'), {'sha256': digest(target)})
        label = 'Data' if candidate['arm'] == 'Data' else f"{candidate['arm']}_w{candidate['weight']:g}"
        child = output / 'lr2e-05' / label
        completed[name] = {'completion_sha256': digest(child / 'complete.json'), 'evaluation_sha256': digest(path)}
    training = ['t0', 't1', 't2', 't3']
    write(source / 'residual_calibration.json', {'sample_ids': training})
    norms = {'Data': 1., 'PDE': 1., 'A': 1., 'B_SF': 0., 'C': 0.}
    calibration = {'source_sha256': lock['source_sha256'],
                   'post_hash': next(iter(collected['completions'].values()))['post_hash'],
                   'records': [{'norms': norms, 'sample_ids': training} for _ in range(8)],
                   'rms_norms': norms, 'scales': {'PDE': 1., 'A': 1.}}
    path = output / 'lr2e-05/calibration.json'
    write(path, calibration)
    activity = {'complete': True, 'source_sha256': lock['source_sha256'],
                'design_hash': hashlib.sha256(json.dumps(lock['plan'], sort_keys=True).encode()).hexdigest(),
                'inactive_families': ['B_SF', 'C'], 'device': 'cuda', 'calibrations': {'2e-05': digest(path)}}
    path = output / 'activity_gate.json'
    write(path, activity)
    write(path.with_suffix('.sha256.json'), {'sha256': digest(path)})
    control_inputs = {}
    for name, filename in [('Base', 'Base_best.pt.json'), ('Interpolation', 'Interpolation.json')]:
        record = json.loads(json.dumps(next(iter(records.values()))))
        path = source / 'validation_v1' / filename
        write(path, record)
        records[name] = record
        control_inputs[str(path)] = digest(path)
    result = analyze(lock['plan'], records, lock['expected_evaluation'])
    pilot_path = tmp_path / 'pilot.json'
    write(pilot_path, {'inputs': control_inputs, 'analysis': {'means': {n: result['means'][n] for n in ('Base', 'Interpolation')}},
                       'completed': {'Native': {'seconds': 1.}, 'Base': {'seconds': 1.}}})
    write(output / 'collection.json', collected)
    write(output / 'selection.json', result['selection'])
    write(output / 'result.sha256.json', {n: digest(output / (n + '.json')) for n in ('collection', 'selection')})
    write(output / 'calibration_timing.json', {'seconds': 1., 'complete': True})
    lock_path = tmp_path / 'lock.json'
    write(lock_path, lock)
    release_path = tmp_path / 'release.json'
    write(release_path, {'collection_lock': str(lock_path), 'files': {str(lock_path): digest(lock_path)}})
    write(output / 'allocations/123/status.json', {'complete': True, 'phase': 'complete',
              'release_sha256': digest(release_path), 'completed_candidates': completed})
    return {'execution_release': str(release_path), 'execution_release_sha256': digest(release_path),
            'source_report': str(pilot_path), 'source_report_sha256': digest(pilot_path)}, output


def test_complete_report_collection_binds_candidates_controls_and_readiness(tmp_path):
    from collect import load_trial

    plan, _ = fixture(tmp_path)
    result = load_trial(plan)
    assert result['candidate_count'] == 7 and result['row_count'] == 36
    assert result['costs']['candidate_updates'] == 2100
    assert result['analysis']['roles']['Base'] == 'Base'


def test_changed_memory_gate_is_rejected(tmp_path):
    from collect import load_trial

    plan, output = fixture(tmp_path)
    next((output / 'memory_gates').glob('*.json')).write_text('{}')
    with pytest.raises(ValueError, match='Authenticated input'):
        load_trial(plan)
