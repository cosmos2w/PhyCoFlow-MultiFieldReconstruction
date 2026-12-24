"""Independent arithmetic replay from archived rows; no model or training calls."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from analysis import ARMS, ENDPOINTS, METRICS


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_records(records, expected, reported):
    if set(records) != set(ARMS):
        raise ValueError('Incomplete comparison')
    ids = expected['trajectory_ids']
    if len(set(ids)) != len(ids) or not ids:
        raise ValueError('Invalid IC cohort')
    cells = {(i, f, d) for i in ids for f in expected['frames'] for d in range(expected['draws'])}
    arrays, means = {}, {}
    for name, record in records.items():
        rows = record['rows']
        if (record.get('complete') is not True or len(rows) != len(cells)
            or {(v['trajectory_id'], v['frame'], v['draw']) for v in rows} != cells
            or any(record['identity'].get(k) != v for k, v in expected.items())):
            raise ValueError('Incomplete or changed evaluation coverage')
        if any(v['source_seed'] != expected['source_seed'] or set(v['metrics']) != set(METRICS)
               or any(x < 0 or not math.isfinite(x) for x in v['metrics'].values()) for v in rows):
            raise ValueError('Invalid metric payload')
        per_ic = [[math.fsum(v['metrics'][m] for v in rows if v['trajectory_id'] == i)
                   / (len(expected['frames']) * expected['draws']) for m in METRICS] for i in ids]
        arrays[name] = np.array(per_ic)
        means[name] = {m: math.fsum(row[j] for row in per_ic) / len(ids) for j, m in enumerate(METRICS)}
        for m in METRICS:
            if not math.isclose(means[name][m], reported['means'][name][m], rel_tol=2e-12, abs_tol=1e-25):
                raise ValueError('Reported mean differs from IC replay')
    if not np.array_equal(arrays['Frozen8'], arrays['Frozen8_replay']):
        raise ValueError('Frozen replay changed')
    rng = np.random.default_rng(20260908)
    draws = rng.integers(len(ids), size=(10000, len(ids)))
    weights = np.array([np.bincount(row, minlength=len(ids)) for row in draws]) / len(ids)
    references = ('Frozen32', 'Align8_updates', 'Align8_calls', 'ArchivedData+Smoothing32')
    bounds = {}
    for ref in references:
        differences = arrays['Align32'] - arrays[ref]
        resampled = np.einsum('bi,im->bm', weights, differences, optimize=False)
        bounds[ref] = np.quantile(resampled, [.025, .975], axis=0)
        for j, m in enumerate(METRICS):
            value = reported['comparisons'][ref][m]
            point = math.fsum(differences[:, j]) / len(ids)
            tolerance = 2e-12 * max(abs(means['Align32'][m]), abs(means[ref][m]), 1e-12)
            if abs(point - value['difference']) > tolerance or any(
                abs(bounds[ref][i, j] - value['difference_ci95'][i]) > tolerance for i in (0, 1)
            ):
                raise ValueError('Reported difference or interval differs from paired replay')
            ratio = means['Align32'][m] / means[ref][m] if means[ref][m] > 0 else None
            if (value['ratio'] is not None if ratio is None else
                value['ratio'] is None or not math.isclose(ratio, value['ratio'], rel_tol=2e-12, abs_tol=1e-25)):
                raise ValueError('Ratio or zero-reference status changed')
    specifications = {
        'alignment_mechanism': (('Frozen32', 'Align8_updates'), True),
        'training_call_advantage': (('Align8_calls',), True),
        'competitive_raw_source': (('ArchivedData+Smoothing32',), False),
    }
    for name, (refs, strict) in specifications.items():
        checks = {ref: {'normalized_mse': means['Align32']['normalized_mse'] <= means[ref]['normalized_mse'],
                        'v_gradient_error': (means['Align32']['v_gradient_error'] < means[ref]['v_gradient_error']
                                             if strict else means['Align32']['v_gradient_error'] <= means[ref]['v_gradient_error'])}
                  for ref in refs}
        passed = all(value for check in checks.values() for value in check.values())
        crossing = [f'{ref}/{metric}' for ref in refs for metric in ENDPOINTS
                    if bounds[ref][0, METRICS.index(metric)] <= 0 <= bounds[ref][1, METRICS.index(metric)]]
        replay = {'checks': checks, 'mean_order_passed': passed,
                  'zero_in_descriptive_intervals': crossing, 'apparent_advantage_uncertain': bool(passed and crossing)}
        if replay != reported['screens'][name]:
            raise ValueError('Reported screen differs from fixed ordering/uncertainty rule')
    return {'means': len(ARMS) * len(METRICS), 'contrasts_and_intervals': len(references) * len(METRICS), 'screens': 3}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--analysis-sha256', required=True)
    args = parser.parse_args()
    folder = args.report
    if sha(folder / 'analysis.json') != args.analysis_sha256:
        raise ValueError('Report analysis changed')
    payload = json.loads((folder / 'analysis.json').read_text())
    receipt = json.loads((folder / 'receipt.json').read_text())
    for relative, digest in receipt['artifacts'].items():
        if sha(folder / relative) != digest:
            raise ValueError('Report artifact changed')
    plan_path = folder / 'plan.json'
    if sha(plan_path) != '2cc5585e27b0511d5b3b0d4112938e96b70d3490154dd1a9c7acffd338aac8c4':
        raise ValueError('Prospective report plan changed')
    plan = json.loads(plan_path.read_text())

    def archived(path):
        path = str(path)
        copy_path = folder / payload['input_copies'][path]
        if sha(copy_path) != payload['input_sha256'][path]:
            raise ValueError('Archived raw input changed')
        return json.loads(copy_path.read_text())

    source = Path(plan['root'])
    statuses = {arm: archived(source / arm / 'trial_status.json') for arm in ('Align32', 'Align8_updates', 'Align8_calls')}
    if any(v['complete'] is not True or v['state'] != 'complete' for v in statuses.values()):
        raise ValueError('Require every completed arm before raw outcomes')
    records = {}
    for arm, status in statuses.items():
        for label, value in status['evaluations'].items():
            if label == 'Frozen':
                name = {'Align32': 'Frozen32', 'Align8_updates': 'Frozen8', 'Align8_calls': 'Frozen8_replay'}[arm]
            else:
                name = arm + ('+Smoothing32' if label.endswith('Smoothing32') else '')
            records[name] = archived(value['path'])
        if payload['costs'][arm]['spent_updates'] != status['training']['steps']:
            raise ValueError('Recorded optimizer expenditure differs')
    release = archived(plan['release'])
    settings = archived(release['settings'])
    records['ArchivedData+Smoothing32'] = archived(settings['archived_smoothing_validation'])
    result = verify_records(records, plan['expected'], payload['analysis'])
    result.update(analysis_sha256=args.analysis_sha256, verifier_sha256=sha(__file__),
                  scope='Independent IC means, multiplicity-weighted paired bootstrap and fixed screens from archived raw rows; no model rerun.')
    destination = folder / 'independent-verification.json'
    if destination.exists():
        raise FileExistsError('Preserve earlier verification')
    destination.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
