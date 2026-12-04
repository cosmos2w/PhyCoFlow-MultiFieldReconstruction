#!/usr/bin/env python3
"""Analyze closed epoch-1000 evidence and optional saved TRAIN800 transfers."""
import argparse
import importlib.util
import json
import os
import time
import uuid
from pathlib import Path

START_WALL, START_CPU = time.perf_counter(), time.process_time()
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['OMP_NUM_THREADS'] = '2'
os.environ['MKL_NUM_THREADS'] = '2'
os.environ['OPENBLAS_NUM_THREADS'] = '2'

import numpy as np

from phycoflow_reconstruction.evaluation.adaptive_campaign import atomic_json
from scripts.analysis import car_round8_learning_summary as round8
from scripts.analysis import car_round9_learning_readout as engine
from scripts.analysis import car_round10_learning_readout as round10
from scripts.analysis.car_round8_cached_summary import checked_ref, paired_interval, ref
from scripts.analysis.car_round10_history_prefix import build_readout_with_prefixes

CAMPAIGN = Path('cases/turbulent_combustion/runs/coherence_adaptive_repair/round_10').resolve()
ASSESSMENT = CAMPAIGN / 'assessment'
OUTPUT = ASSESSMENT / 'Review1000_v1'
PREVIOUS = ASSESSMENT / 'Review500_Transfer_v1'
POPULATION = CAMPAIGN / 'operations/Both1000_Authorization_20261129_v1/metric_populations.json'
POPULATION_NOTE = POPULATION.parent / 'METRIC_POPULATIONS.md'
BASE = 'Progressive100_BaseShape'
SPATIAL = 'Progressive100_PH_Preserving_SpatialShape'
INCUMBENT = 'StaticBudget_BaseShape'
HISTORICAL_TRANSFERS = [
    ASSESSMENT / 'Transfer_Historical_StaticBudget_BaseShape_Epoch300_v1/transfer_result.json',
    ASSESSMENT / 'Transfer_Progressive100_BaseShape_Epoch500_v1/transfer_result.json',
]
FAILURE_CONTEXT = {'transfers': [], 'before': set()}


def previous_inputs():
    spec = importlib.util.spec_from_file_location('round10_review500', ASSESSMENT / 'Review500_v1/analyze.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def snapshot_ledger():
    """Read the live ledger once only after all relevant GPU work is terminal."""
    snapshot, receipt = OUTPUT / 'gpu_ledger_snapshot.json', OUTPUT / 'gpu_ledger_snapshot_receipt.json'
    if snapshot.exists():
        ledger = json.loads(snapshot.read_text())
        if not receipt.is_file() or json.loads(receipt.read_text())['snapshot'] != ref(snapshot):
            raise ValueError('existing snapshot does not have its matching receipt')
    else:
        source = CAMPAIGN / 'operations/gpu_ledger.json'
        raw = source.read_bytes()
        ledger = json.loads(raw)
        if ledger.get('active'):
            raise ValueError('all GPU leases must close before the final cost snapshot')
        with snapshot.open('xb') as handle:
            handle.write(raw)
        atomic_json(receipt, {'schema': 'car_round10_review1000_ledger_snapshot_v1',
            'status': 'completed', 'snapshot': ref(snapshot), 'captured_unix': time.time(),
            'source_path': str(source), 'closed_count': len(ledger['closed']),
            'active_count': 0, 'test_locked': True})
    if ledger.get('active'):
        raise ValueError('the saved final ledger snapshot contains active leases')
    return snapshot, receipt, ledger


def sample_indices():
    indices = np.random.default_rng(engine.BOOTSTRAP_SEED).integers(0, 100, size=(engine.REPLICATES, 100))
    draw = np.random.default_rng(engine.BOOTSTRAP_SEED).integers(0, 10, size=(engine.REPLICATES, 10))
    blocks = np.arange(100).reshape(10, 10)[draw].reshape(engine.REPLICATES, 100)
    return indices, blocks


def state_timing_files(paths):
    return {p.resolve() for path in paths for p in (path.parent / 'state_readout_timings').glob('*.json')}


def field_risk_contrast(left, right, sample):
    """Same-panel checkpoint differences in member, mean and J4 spread risk."""
    left_source, left_child = left['arrays'][2:]
    right_source, right_child = right['arrays'][2:]
    result = {}
    for name in ('member_mse', 'ensemble_mean_mse', 'unbiased_member_variance'):
        if not np.allclose(left_source[name], right_source[name], rtol=1e-10, atol=1e-12):
            raise ValueError(f'matched SOURCE {name} differs between endpoints')
        factor = .75 if name == 'unbiased_member_variance' else 1.
        result['j4_spread' if name == 'unbiased_member_variance' else name] = paired_interval(
            factor * (left_child[name] - right_child[name]), sample)
    return result


def field_point_passes(field_intervals):
    """Apply the inclusive point rule regardless of interval endpoints."""
    return [value <= 1.10 for value in field_intervals['ratio_mean']]


def endpoint_contrast(left, right, sample):
    """Keep same-arm endpoint ages distinct for inherited State-group logic."""
    if left['endpoint']['arm'] == right['endpoint']['arm']:
        left = {**left, 'endpoint': {**left['endpoint'], 'arm': 'left_endpoint'}}
        right = {**right, 'endpoint': {**right['endpoint'], 'arm': 'right_endpoint'}}
    return engine._contrast(left, right, sample)


def check_metric_populations(out, populations):
    """Do not mix the four separately defined SOURCE denominators."""
    if (populations.get('schema') != 'car_round10_metric_populations_v1'
            or populations.get('test_locked') is not True
            or populations['field_order'] != out['validation']['field_order']):
        raise ValueError('frozen metric population contract differs')
    by_name = {p['name']: p for p in populations['populations']}
    if set(by_name) != {'online_training', 'fixed_train_startup', 'fixed_train_transfer', 'validation'}:
        raise ValueError('four distinct metric populations are required')

    def equal(actual, expected, label):
        if not np.allclose(actual, expected, rtol=1e-10, atol=1e-14):
            raise ValueError(f'{label} SOURCE member-MSE denominator differs')

    for history in out['histories'].values():
        equal(history['reference_member_mse'], by_name['online_training']['source_member_mse'], 'online TRAIN')
    source = [p for p in out['startup']['panels'] if p['label'] == 'SOURCE' and p['epoch'] == 0]
    if len(source) != 1:
        raise ValueError('one fixed startup SOURCE panel is required')
    equal(source[0]['member'], by_name['fixed_train_startup']['source_member_mse'], 'fixed startup TRAIN')
    for endpoint in out['endpoints']:
        equal([row['source']['member_mse'] for row in endpoint['metrics']['field']],
              by_name['validation']['source_member_mse'], 'VALIDATION')
    if out['transfer']['status'] == 'completed':
        for endpoint in out['transfer']['endpoints']:
            equal([row['source']['member_mse'] for row in endpoint['metrics']['field']],
                  by_name['fixed_train_transfer']['source_member_mse'], 'fixed transfer TRAIN')
    return by_name


def detailed_review(paths, task_paths):
    indices, blocks = sample_indices()
    old = previous_inputs()
    helper = old.helper100()
    endpoints = {key: engine.load_endpoint(path) for key, path in paths.items()}
    first = endpoints[(BASE, 1000)]
    ids = [f'trajectory_000000:{i}' for i in range(8000, 8100)]
    if first['panel']['sample_ids'] != ids:
        raise ValueError('declared VALIDATION100 sample IDs required')
    measured, positions, details = {}, {}, {}
    for key, endpoint in endpoints.items():
        if (endpoint['arm'], endpoint['epoch']) != key:
            raise ValueError(f'endpoint arm or literal age differs: {key}')
        round8.check_common(first, endpoint)
        metrics, *arrays = engine.endpoint_metrics(endpoint, indices)
        positions[key] = helper.position_arrays(endpoint)
        measured[key] = {'endpoint': endpoint, 'arrays': arrays}
        fields = helper.field_intervals(arrays[2], arrays[3], indices)
        training, plan = endpoint['training'], endpoint['plan']
        details[f'{key[0]}_Epoch{key[1]:03d}'] = {
            'arm': key[0], 'epoch': key[1], 'receipt': ref(paths[key]),
            'checkpoint': plan['checkpoint'], 'native_bank': endpoint['banks']['native']['ref'],
            'selected_bank': endpoint['banks']['selected']['ref'],
            'training_result': plan.get('round10_training_result', plan.get('round9_training_result', plan['training_result'])),
            'prepared_config': training.get('prepared_config'), 'saved_config': training.get('saved_config'),
            'matrix': training.get('matrix'), 'code_receipt': training.get('code_receipt'),
            'metrics': metrics, 'block_sensitivity': engine.endpoint_metrics(endpoint, blocks)[0],
            'field_intervals': {'paired_conditions': fields,
                                'ten_block': helper.field_intervals(arrays[2], arrays[3], blocks)},
            'field_point_pass': field_point_passes(fields),
            'position': {'paired_conditions': helper.position_summary(positions[key], indices),
                         'ten_block': helper.position_summary(positions[key], blocks)}}

    pairs = {
        'spatial1000_minus_base1000': ((SPATIAL, 1000), (BASE, 1000)),
        'base1000_minus_base500': ((BASE, 1000), (BASE, 500)),
        'base1000_minus_base300': ((BASE, 1000), (BASE, 300)),
        'spatial1000_minus_spatial500': ((SPATIAL, 1000), (SPATIAL, 500)),
        'spatial1000_minus_spatial300': ((SPATIAL, 1000), (SPATIAL, 300)),
        'base1000_minus_incumbent300': ((BASE, 1000), (INCUMBENT, 300)),
        'spatial1000_minus_incumbent300': ((SPATIAL, 1000), (INCUMBENT, 300)),
        'base1000_minus_r9_static500': ((BASE, 1000), (INCUMBENT, 500)),
        'spatial1000_minus_r9_static500': ((SPATIAL, 1000), (INCUMBENT, 500)),
    }
    contrasts = {}
    for label, (left, right) in pairs.items():
        contrasts[label] = {'left': list(left), 'right': list(right),
            'paired_conditions': endpoint_contrast(measured[left], measured[right], indices),
            'ten_block': endpoint_contrast(measured[left], measured[right], blocks),
            'position': {'paired_conditions': helper.position_contrast(positions[left], positions[right], indices),
                         'ten_block': helper.position_contrast(positions[left], positions[right], blocks)},
            'field_risk_difference': {'paired_conditions': field_risk_contrast(measured[left], measured[right], indices),
                                      'ten_block': field_risk_contrast(measured[left], measured[right], blocks)}}

    rows, task_detail, units, binding = {}, {}, None, None
    for key, path in task_paths.items():
        wrapper = engine.load(path)
        if (wrapper.get('status') != 'completed' or (wrapper.get('arm'), wrapper.get('epoch')) != key
                or wrapper.get('members') != 4 or wrapper.get('test_locked') is not True
                or wrapper.get('child_native') != endpoints[key]['banks']['native']['ref']):
            raise ValueError(f'task wrapper does not bind its native endpoint: {key}')
        data = engine.load(checked_ref(wrapper['tasks']))
        spec = engine.load(checked_ref(data['spec']))
        if (data['sample_ids'] != ids or data['source_native'] != first['assessment']['source_native']
                or any([r['sample_id'] for r in data['rows'][side]] != ids for side in ('SOURCE', 'candidate'))):
            raise ValueError('task panel, SOURCE or row order differs')
        current = spec['task_normalizers']
        current_binding = {name: data[name]['sha256'] for name in ('event', 'regional_task')}
        if units is None:
            units, binding, source_rows = current, current_binding, data['rows']['SOURCE']
        elif current != units or current_binding != binding or data['rows']['SOURCE'] != source_rows:
            raise ValueError('task normalizers, definitions or SOURCE rows differ')
        rows[key] = data['rows']
        task_detail[f'{key[0]}_Epoch{key[1]:03d}'] = {'arm': key[0], 'epoch': key[1], 'receipt': ref(path),
            'scores': {name: {'normalizer': units[name],
                'source_mean_raw': float(np.mean([r[name + '_score'] for r in data['rows']['SOURCE']])),
                'candidate_mean_raw': float(np.mean([r[name + '_score'] for r in data['rows']['candidate']])),
                'candidate_minus_source_normalized': {
                    label: paired_interval(np.asarray([(a[name + '_score'] - b[name + '_score']) / units[name]
                            for a, b in zip(data['rows']['candidate'], data['rows']['SOURCE'])]), sample)
                    for label, sample in (('paired_conditions', indices), ('ten_block', blocks))}}
                for name in ('event', 'regional')}}
    task_contrasts = {}
    for label, (left, right) in pairs.items():
        task_contrasts[label] = {}
        for name in ('event', 'regional'):
            difference = np.asarray([(a[name + '_score'] - b[name + '_score']) / units[name]
                                     for a, b in zip(rows[left]['candidate'], rows[right]['candidate'])])
            task_contrasts[label][name] = {'paired_conditions': paired_interval(difference, indices),
                                            'ten_block': paired_interval(difference, blocks)}
    return {'endpoints': details, 'comparisons': contrasts, 'tasks': task_detail,
            'task_binding': binding, 'task_normalizers': units, 'task_contrasts': task_contrasts,
            'observation': 'Point field rule uses the matched VALIDATION SOURCE and <=1.10; frame and ten-block intervals are descriptive, not gates or independent seed replication.',
            'native_ph': 'unavailable; selected Q4096 PH is the declared observable'}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('base-assessment', 'spatial-assessment', 'base-tasks', 'spatial-tasks', 'history-prefix-dir'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--transfer', type=Path, action='append', default=[],
                        help='completed additional epoch-1000 TRAIN800 transfer result; at most one per arm')
    parser.add_argument('--output-dir', type=Path, default=OUTPUT,
                        help='named campaign assessment attempt; default Review1000_v1')
    return parser.parse_args()


def main():
    global OUTPUT
    args = parse_args()
    OUTPUT = args.output_dir.resolve()
    if not OUTPUT.is_relative_to(ASSESSMENT.resolve()):
        raise ValueError('the output attempt must belong to the campaign assessment directory')
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if os.environ.get('CAR_ROUND10_LEASE_TOKEN'):
        raise ValueError('the analysis must run CPU-only outside a GPU lease')
    if (OUTPUT / 'readout.json').exists():
        raise FileExistsError('existing 1000 readout will be preserved')
    if len(args.transfer) > 2:
        raise ValueError('at most two endpoint TRAIN800 transfer packages are authorized')
    for path in (args.base_assessment, args.spatial_assessment, args.base_tasks, args.spatial_tasks, *args.transfer):
        if not path.is_file():
            raise FileNotFoundError(f'completed endpoint input required: {path}')
    for arm in (BASE, SPATIAL):
        if not (args.history_prefix_dir / f'{arm}_Epoch1000/capture_receipt.json').is_file():
            raise FileNotFoundError('verified closed 1000 prefixes must be captured before analysis')

    old = previous_inputs()
    paths, task_paths = dict(old.PATHS), dict(old.TASK_PATHS)
    paths.update({(BASE, 1000): args.base_assessment, (SPATIAL, 1000): args.spatial_assessment})
    task_paths.update({(BASE, 1000): args.base_tasks, (SPATIAL, 1000): args.spatial_tasks})
    transfers = [*HISTORICAL_TRANSFERS, *args.transfer]
    before = state_timing_files(transfers)
    FAILURE_CONTEXT.update(transfers=transfers, before=before)
    snapshot, snapshot_receipt, ledger = snapshot_ledger()
    original_costs, original_load, original_ref = round10.costs, engine.load, round10.ref
    live_path = (CAMPAIGN / 'operations/gpu_ledger.json').resolve()

    def frozen_costs(campaign, assessments, tasks, transfer_paths=()):
        engine.load = lambda path: ledger if Path(path).resolve() == live_path else original_load(path)
        round10.ref = lambda path: original_ref(snapshot) if Path(path).resolve() == live_path else original_ref(path)
        try:
            return original_costs(campaign, assessments, tasks, transfer_paths)
        finally:
            engine.load, round10.ref = original_load, original_ref

    readout_args = argparse.Namespace(campaign=CAMPAIGN, assessment=list(paths.values()),
        task=[path for key, path in task_paths.items() if key[0] in (BASE, SPATIAL) or key == (INCUMBENT, 300)],
        probe=[], transfer=transfers, threads=2)
    round10.costs = frozen_costs
    try:
        out = build_readout_with_prefixes(readout_args, args.history_prefix_dir)
    finally:
        round10.costs = original_costs

    previous = engine.load(PREVIOUS / 'readout.json')
    out['startup'] = previous['startup']
    out['startup_reused_from'] = previous['startup_reused_from']
    out['startup_paired_contrasts_reused_from'] = previous['startup_paired_contrasts_reused_from']
    expected = {(BASE, 500), (INCUMBENT, 300)}
    observed = {(e['validation_gap']['validation_arm'], e['epoch']) for e in out['transfer']['endpoints']
                if e['validation_gap']['status'] == 'available'}
    new = observed - expected
    if (not expected.issubset(observed) or len(observed) != len(transfers)
            or not new.issubset({(BASE, 1000), (SPATIAL, 1000)}) or len(new) != len(args.transfer)):
        raise ValueError('each TRAIN transfer must bind an authorized matched checkpoint')
    population = engine.load(POPULATION)
    if (population['readout'] != ref(PREVIOUS / 'readout.json')
            or population['literal_source_checkpoint_sha256'] !=
               previous['review500']['common_scientific_identity']['source_checkpoint']['sha256']):
        raise ValueError('literal SOURCE checkpoint differs from the metric population contract')
    check_metric_populations(out, population)
    out['metric_populations'] = {'contract': ref(POPULATION), 'description': ref(POPULATION_NOTE),
        'populations': population['populations'], 'field_order': population['field_order'],
        'interpretation': 'Distinct online TRAIN, fixed startup TRAIN, fixed transfer TRAIN and VALIDATION laws and SOURCE denominators; do not compare raw MSE across laws.'}
    out['review1000'] = detailed_review(paths, task_paths)
    out['review1000']['transfer_1000_coverage'] = {'available_arms': sorted(arm for arm, age in new),
        'unavailable_arms': sorted({BASE, SPATIAL} - {arm for arm, age in new}),
        'scope': 'Optional saved TRAIN800 endpoints only; no additional model inference. TRAIN conditions are sampled and shuffled; no temporal block claim is made.'}
    out['previous_review500'] = ref(ASSESSMENT / 'Review500_v1/readout.json')
    out['previous_transfer_review'] = ref(PREVIOUS / 'readout.json')
    out['cost']['ledger_snapshot_receipt'] = ref(snapshot_receipt)
    out['cost']['ledger_snapshot_scope'] = 'Closed Round 10 ledger after the requested epoch-1000 and transfer work.'
    prior_extra = list(previous['cost']['cpu_only_extra_analyses'])
    for path in sorted(OUTPUT.glob('analysis_failed_*.json')):
        failed = engine.load(path)
        if failed.get('exclusive_cpu_seconds') is None:
            out['cost']['cpu_cost_notes'].append(f'Failed analysis CPU scope remains unknown: {path}')
        else:
            prior_extra.append({'receipt': ref(path), 'status': 'failed',
                'cpu_seconds': failed['exclusive_cpu_seconds'], 'wall_seconds': failed['wall_seconds'],
                'scope': 'failed analysis excluding new State companion CPU already counted separately'})
    out['cost']['cpu_only_extra_analyses'] = prior_extra
    prior_cpu = sum(item['cpu_seconds'] for item in prior_extra)
    out['cost']['cpu_only_seconds_known'] += prior_cpu
    out['cost']['cpu_process_seconds_known'] += prior_cpu
    new_state = sorted(state_timing_files(transfers) - before)
    nested_cpu = sum(engine.load(path)['cpu_seconds'] for path in new_state)
    elapsed_cpu, elapsed_wall = time.process_time() - START_CPU, time.perf_counter() - START_WALL
    exclusive_cpu = elapsed_cpu - nested_cpu
    if exclusive_cpu < -1e-6:
        raise ValueError('nested State CPU exceeds enclosing analysis CPU')
    exclusive_cpu = max(0., exclusive_cpu)
    timing = OUTPUT / 'analysis_timing.json'
    atomic_json(timing, {'schema': 'car_round10_review1000_analysis_timing_v1', 'status': 'completed',
        'wall_seconds': elapsed_wall, 'cpu_seconds': elapsed_cpu, 'nested_new_state_cpu_seconds': nested_cpu,
        'exclusive_cpu_seconds': exclusive_cpu, 'new_state_timing_receipts': [ref(p) for p in new_state],
        'threads': 2, 'additional_inference': False, 'test_locked': True})
    out['cost']['cpu_only_extra_analyses'].append({'receipt': ref(timing), 'status': 'completed',
        'cpu_seconds': exclusive_cpu, 'wall_seconds': elapsed_wall,
        'scope': 'analysis excluding new State companion CPU already counted separately'})
    out['cost']['cpu_only_seconds_known'] += exclusive_cpu
    out['cost']['cpu_process_seconds_known'] += exclusive_cpu
    out['cost']['cpu_cost_notes'].append('Transfer core, position and State child timers are counted once; overlapping wrapper time is excluded. Untimed reports and other work remain unknown.')
    out.update(additional_inference=False, test_locked=True,
        review_scope='Closed endpoint evidence, verified 1000 journal prefixes, fixed population contracts and closed cost snapshot.',
        review1000_analysis={'analysis': ref(Path(__file__)), 'analysis_timing': ref(timing),
            'readout_engine': ref(Path(round10.__file__)), 'endpoint_engine': ref(Path(engine.__file__)),
            'history_prefix_engine': ref(Path(build_readout_with_prefixes.__code__.co_filename)),
            'state_support_engine': ref(Path('scripts/analysis/car_round8_support_readout.py'))})
    atomic_json(OUTPUT / 'readout.json', out)
    print(json.dumps({'status': 'completed', 'readout': ref(OUTPUT / 'readout.json'),
        'gpu_hours': out['cost']['occupied_gpu_hours'], 'unused_gpu_hours': 64 - out['cost']['occupied_gpu_hours'],
        'optional_train1000_arms': sorted(arm for arm, age in new),
        'analysis_wall_seconds': elapsed_wall, 'analysis_cpu_seconds': elapsed_cpu}, indent=2), flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        nested = None
        try:
            created = state_timing_files(FAILURE_CONTEXT['transfers']) - FAILURE_CONTEXT['before']
            nested = sum(engine.load(path)['cpu_seconds'] for path in created)
        except (OSError, KeyError, TypeError, ValueError):
            pass
        cpu = time.process_time() - START_CPU
        atomic_json(OUTPUT / f'analysis_failed_{uuid.uuid4().hex}.json', {
            'schema': 'car_round10_review1000_analysis_timing_v1', 'status': 'failed',
            'error_type': type(error).__name__, 'error': str(error),
            'wall_seconds': time.perf_counter() - START_WALL, 'cpu_seconds': cpu,
            'nested_new_state_cpu_seconds': nested,
            'exclusive_cpu_seconds': max(0., cpu - nested) if nested is not None else None,
            'additional_inference': False, 'test_locked': True})
        raise
