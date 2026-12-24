"""Authenticate a completed search, its readiness evidence and frozen controls."""
import hashlib
import json
import math
from pathlib import Path

from analysis import analyze
from cases.canonical_matched.collection import collect_validation


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def load_trial(plan):
    inputs = {}

    def read(path, digest=None):
        path = Path(path)
        actual = sha(path)
        if digest is not None and actual != digest:
            raise ValueError('Authenticated input changed: ' + str(path))
        inputs[str(path)] = actual
        return json.loads(path.read_text())

    release = read(plan['execution_release'], plan['execution_release_sha256'])
    lock = read(release['collection_lock'], release['files'][release['collection_lock']])
    source, profile = Path(lock['source_root']), lock['profile']
    output = source / profile
    # A completed driver plus all completed candidates are required before outcomes.
    statuses = [read(p) for p in sorted((output / 'allocations').glob('*/status.json'))]
    complete = [s for s in statuses if s.get('complete') is True and s['phase'] == 'complete']
    if not complete:
        raise ValueError('No completed production search allocation; no outcomes opened')
    for path, digest in release['files'].items():
        if sha(path) != digest:
            raise ValueError('Execution input changed: ' + path)
        inputs[path] = digest
    collected = collect_validation(lock)
    inputs.update(collected['inputs'])
    result_hashes = read(output / 'result.sha256.json')
    saved = read(output / 'collection.json', result_hashes['collection'])
    if saved != collected:
        raise ValueError('Driver collection differs from authenticated current artifacts')
    selection = read(output / 'selection.json', result_hashes['selection'])
    records = {}
    for candidate in lock['plan']['candidates']:
        name = candidate['id']
        records[name] = read(output / 'validation' / (name + '.json'))
        gate_path = output / 'memory_gates' / (name + '.json')
        gate_digest = read(gate_path.with_suffix('.sha256.json'))['sha256']
        gate = read(gate_path, gate_digest)
        completion = collected['completions'][name]
        if (gate['passed'] is not True or gate['candidate'] != name or gate['source_sha256'] != lock['source_sha256']
            or gate['post_hash'] != completion['post_hash'] or gate['optimizer_step'] != 1
            or not 0 < gate['peak_allocated_bytes'] <= gate['total_device_bytes'] - 14 * 1024**3):
            raise ValueError('First-update resource gate differs from the candidate')
        for status in complete:
            bound = status['completed_candidates'].get(name)
            child_label = 'Data' if candidate['arm'] == 'Data' else f"{candidate['arm']}_w{candidate['weight']:g}"
            child = output / f"lr{candidate['lr']:g}" / child_label
            if (status['release_sha256'] != plan['execution_release_sha256']
                or bound != {'completion_sha256': inputs[str(child / 'complete.json')],
                             'evaluation_sha256': inputs[str(output / 'validation' / (name + '.json'))]}):
                raise ValueError('Completed allocation does not bind the collected candidates')
    gate_path = output / 'activity_gate.json'
    activity = read(gate_path, read(gate_path.with_suffix('.sha256.json'))['sha256'])
    if (activity['complete'] is not True or activity['source_sha256'] != lock['source_sha256']
        or activity['design_hash'] != hashlib.sha256(json.dumps(lock['plan'], sort_keys=True).encode()).hexdigest()
        or activity['inactive_families'] != lock['plan']['inactive_families']
        or not activity['device'].startswith('cuda')
        or set(activity['calibrations']) != set(lock['post_settings'])):
        raise ValueError('Production activity gate differs from the planned source/search')
    training_record = read(source / 'residual_calibration.json')
    training_ids = set(training_record['sample_ids'])
    calibrations = {}
    for rate, digest in activity['calibrations'].items():
        calibration = read(output / f'lr{float(rate):g}' / 'calibration.json', digest)
        child_id = next(c['id'] for c in lock['plan']['candidates'] if str(c['lr']) == rate)
        if (len(calibration['records']) != 8 or calibration['source_sha256'] != lock['source_sha256']
            or calibration['post_hash'] != collected['completions'][child_id]['post_hash']
            or any(len(row['sample_ids']) != 4 or not set(row['sample_ids']) <= training_ids for row in calibration['records'])):
            raise ValueError('Incomplete or changed production calibration')
        rms = {n: math.sqrt(math.fsum(row['norms'][n] ** 2 for row in calibration['records']) / 8)
               for n in calibration['rms_norms']}
        for n, value in rms.items():
            if not math.isclose(value, calibration['rms_norms'][n], rel_tol=1e-12, abs_tol=1e-25):
                raise ValueError('Calibration RMS arithmetic mismatch')
        if rms['Data'] <= 1e-12 or any(v < 0 or not math.isfinite(v) for row in calibration['records'] for v in row['norms'].values()):
            raise ValueError('Invalid production calibration norms')
        inactive = [n for n in ('A', 'B_SF', 'C') if rms[n] <= 1e-12]
        if inactive != lock['plan']['inactive_families'] or rms['PDE'] <= 1e-12:
            raise ValueError('Production calibration availability mismatch')
        for n, scale in calibration['scales'].items():
            if not math.isclose(scale, min(1e12, max(1e-12, rms['Data'] / rms[n])), rel_tol=1e-12):
                raise ValueError('Calibration scale arithmetic mismatch')
        calibrations[rate] = {'rms_norms': rms, 'scales': calibration['scales'],
                              'zero_C_batches': sum(row['norms']['C'] == 0 for row in calibration['records'])}
    pilot = read(plan['source_report'], plan['source_report_sha256'])
    for name, filename in [('Base', 'Base_best.pt.json'), ('Interpolation', 'Interpolation.json')]:
        path = source / 'validation_v1' / filename
        records[name] = read(path, pilot['inputs'][str(path)])
    result = analyze(lock['plan'], records, lock['expected_evaluation'])
    if result['selection'] != selection:
        raise ValueError('Analysis reselected a different candidate from the fixed driver selection')
    for name in ('Base', 'Interpolation'):
        for metric, value in result['means'][name].items():
            if not math.isclose(value, pilot['analysis']['means'][name][metric], rel_tol=1e-12, abs_tol=1e-25):
                raise ValueError('Frozen control replay changed')
    calibration_time = read(output / 'calibration_timing.json')
    evaluation_times = [read(p) for p in sorted((output / 'allocations').glob('*/evaluation_times/*.json'))]
    if any(not math.isfinite(v['seconds']) or v['seconds'] < 0 for v in [calibration_time, *evaluation_times]):
        raise ValueError('Invalid recorded execution timing')
    costs = {'candidate_phase_seconds': math.fsum(r['seconds'] for r in collected['completions'].values()),
             'candidate_updates': sum(r['steps'] for r in collected['completions'].values()),
             'source_phase_seconds': math.fsum(r['seconds'] for r in pilot['completed'].values()),
             'calibration_preparation': calibration_time, 'evaluation_invocations': evaluation_times,
             'selected_noops': sum(r['noop'] for r in collected['completions'].values()),
             'limits': 'Timers omit some setup/interruption costs; phase timers are not allocated GPU-hours. First-update gates are included in the fixed optimizer budget.'}
    for path, digest in inputs.items():
        if sha(path) != digest:
            raise ValueError('Input changed during final report collection')
    return {'analysis': result, 'completions': collected['completions'], 'inputs': inputs,
            'calibrations': calibrations, 'costs': costs, 'candidate_count': collected['candidate_count'],
            'row_count': collected['row_count'] + sum(len(records[n]['rows']) for n in ('Base', 'Interpolation')),
            'confirmation_claim': False}
