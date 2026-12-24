"""Independent raw-row replay of fixed KS selection and descriptive intervals."""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[2] / 'code/PhyCoFlow-MultiFieldReconstruction-main'
sys.path[:0] = [str(PROJECT), str(PROJECT / 'src')]
from cases.canonical_matched.collection import METRICS


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_records(plan, expected, records, reported):
    candidates = {v['id']: v for v in plan['candidates']}
    ids = expected['trajectory_ids']
    if (set(records) != set(candidates) | {'Base', 'Interpolation'} or len(set(ids)) != len(ids)
        or not ids or expected['case'] != 'ks' or expected['split'] != 'validation'
        or expected['frames'] != [None] or expected['draws'] != 2):
        raise ValueError('Complete declared KS comparison required')
    coverage = {(i, None, d) for i in ids for d in (0, 1)}
    means, arrays = {}, {}
    for name, record in records.items():
        cells = {(v['trajectory_id'], v['frame'], v['draw']): v for v in record['rows']}
        if (record['complete'] is not True or len(cells) != len(record['rows']) or set(cells) != coverage
            or any(record['identity'].get(k) != v for k, v in expected.items())):
            raise ValueError('Incomplete or changed IC/draw coverage')
        for row in cells.values():
            values = row['metrics']
            if (row['source_seed'] != expected['source_seed'] or set(values) != set(METRICS)
                or any(not math.isfinite(v) or v < 0 for v in values.values())):
                raise ValueError('Invalid metric or source identity')
            if not math.isclose(values['derivative_composite_error'],
                                (values['temporal_derivative_error'] + values['curvature_error']) / 2,
                                rel_tol=1e-12, abs_tol=1e-15):
                raise ValueError('Changed physical endpoint definition')
        values = [[(cells[i, None, 0]['metrics'][m] + cells[i, None, 1]['metrics'][m]) / 2 for m in METRICS] for i in ids]
        arrays[name] = np.array(values)
        means[name] = {m: math.fsum(row[j] for row in values) / len(ids) for j, m in enumerate(METRICS)}
        for m in METRICS:
            if not math.isclose(means[name][m], reported['means'][name][m], rel_tol=2e-12, abs_tol=1e-25):
                raise ValueError('Reported mean differs')
    anchor = 'Data_lr2e-05_w0'
    limit = means[anchor]['normalized_mse'] * 1.05
    guards = {name: means[name]['normalized_mse'] <= limit for name in candidates}

    def choose(names):
        eligible = [name for name in names if guards[name]]
        if eligible:
            return min(eligible, key=lambda n: (means[n]['derivative_composite_error'], means[n]['normalized_mse'], n))
        return min(names, key=lambda n: (means[n]['normalized_mse'], n)) if names else None

    selection = reported['selection']
    if selection['anchor_id'] != anchor or selection['development_mse_tolerance'] != .05:
        raise ValueError('Selection anchor or safeguard changed')
    if len(selection['candidates']) != len(candidates) or {v['id'] for v in selection['candidates']} != set(candidates):
        raise ValueError('Candidate coverage changed')
    for value in selection['candidates']:
        if value['mse_guard_passed'] != guards[value['id']]:
            raise ValueError('Candidate safeguard differs')
    groups = {s: [n for n, v in candidates.items() if v['strategy'] == s] for s in ('Data', 'PDE', 'coherence')}
    chosen = {s: choose(names) for s, names in groups.items()}
    for s, name in chosen.items():
        if selection['strategies'][s]['id'] != name:
            raise ValueError('Selected strategy differs')
    coherence = groups['coherence']
    special = {
        'best_single': choose([n for n in coherence if '+' not in candidates[n]['arm']]),
        'best_proper_subset': choose([n for n in coherence if candidates[n]['arm'] != 'A+B_SF+C']),
        'full_combination': choose([n for n in coherence if candidates[n]['arm'] == 'A+B_SF+C']),
    }
    for key, name in special.items():
        if (selection[key]['id'] if selection[key] is not None else None) != name:
            raise ValueError('Selected combination differs')
    for arm in {candidates[n]['arm'] for n in coherence}:
        if selection['coherence_arms'][arm]['id'] != choose([n for n in coherence if candidates[n]['arm'] == arm]):
            raise ValueError('Selected family weight differs')
    roles = {label + ' strategy': chosen[s] for label, s in [('Data', 'Data'), ('PDE', 'PDE'), ('Coherence', 'coherence')]}
    for label, key in [('Best single', 'best_single'), ('Best proper subset', 'best_proper_subset'), ('ABC', 'full_combination')]:
        if special[key] is not None:
            roles[label] = special[key]
    roles['Coherence-rate Data'] = f"Data_lr{candidates[chosen['coherence']]['lr']:g}_w0"
    roles['PDE-rate Data'] = f"Data_lr{candidates[chosen['PDE']]['lr']:g}_w0"
    roles.update(Base='Base', Interpolation='Interpolation')
    if roles != reported['roles']:
        raise ValueError('Reported comparison roles differ')
    pairs = [('Coherence strategy', 'Data strategy'), ('Coherence strategy', 'Coherence-rate Data'),
             ('Coherence strategy', 'PDE strategy'), ('PDE strategy', 'Data strategy'),
             ('PDE strategy', 'PDE-rate Data'), ('ABC', 'Best single'), ('ABC', 'Best proper subset'),
             ('Coherence strategy', 'Base'), ('Coherence strategy', 'Interpolation'), ('Data strategy', 'Base')]
    pairs = [(a, b) for a, b in pairs if a in roles and b in roles]
    if set(reported['contrasts']) != {a + ' versus ' + b for a, b in pairs}:
        raise ValueError('Contrast set changed')
    indices = np.random.default_rng(20260908).integers(len(ids), size=(10000, len(ids)))
    # Direct row-index resampling deliberately differs from the production multiplicity matrix.
    resampled = {name: arrays[name][indices].mean(axis=1) for name in set(roles.values())}
    for left, right in pairs:
        a, b = roles[left], roles[right]
        interval = np.quantile(resampled[a] - resampled[b], [.025, .975], axis=0)
        for j, m in enumerate(METRICS):
            saved = reported['contrasts'][left + ' versus ' + right][m]
            tolerance = 2e-12 * max(abs(means[a][m]), abs(means[b][m]), 1e-12)
            if abs(saved['difference'] - (means[a][m] - means[b][m])) > tolerance or any(
                abs(saved['difference_ci95'][k] - interval[k, j]) > tolerance for k in (0, 1)
            ):
                raise ValueError('Absolute contrast or interval differs')
            relative = (means[a][m] / means[b][m] - 1) * 100 if means[b][m] > 0 else None
            ci = (np.quantile((resampled[a][:, j] / resampled[b][:, j] - 1) * 100, [.025, .975]).tolist()
                  if np.all(resampled[b][:, j] > 0) else None)
            for actual, expected_value in [(saved['relative_change_percent'], relative),
                                            (saved['relative_change_ci95_percent'], ci)]:
                if (actual is not None if expected_value is None else actual is None or
                    not np.allclose(actual, expected_value, rtol=2e-10, atol=2e-10)):
                    raise ValueError('Relative contrast, interval or zero-reference status differs')
    return {'means': len(means) * len(METRICS), 'contrasts_and_intervals': len(pairs) * len(METRICS),
            'candidates_and_guards': len(candidates), 'roles': len(roles)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--analysis-sha256', required=True)
    args = parser.parse_args()
    report = args.report
    if sha(report / 'analysis.json') != args.analysis_sha256:
        raise ValueError('Analysis checksum changed')
    payload = json.loads((report / 'analysis.json').read_text())
    receipt = json.loads((report / 'receipt.json').read_text())
    for path, digest in receipt['artifacts'].items():
        if sha(report / path) != digest:
            raise ValueError('Report artifact changed')
    if sha(report / 'plan.json') != '8473e2b66eec164fb37dd6f76ab0112c650a2c32bbcc8aa75bee8b233b9e6428':
        raise ValueError('Prospective report plan changed')
    report_plan = json.loads((report / 'plan.json').read_text())

    def archived(path):
        digest = payload['inputs'][str(path)]
        copy_path = report / 'inputs' / (digest + Path(path).suffix)
        if sha(copy_path) != digest:
            raise ValueError('Archived input changed')
        return json.loads(copy_path.read_text())

    release = archived(report_plan['execution_release'])
    lock = archived(release['collection_lock'])
    if len(payload['completions']) != 49 or any(v['steps'] != 300 for v in payload['completions'].values()):
        raise ValueError('Full search budget required before outcome replay')
    source = Path(lock['source_root'])
    records = {v['id']: archived(source / lock['profile'] / 'validation' / (v['id'] + '.json')) for v in lock['plan']['candidates']}
    records.update(Base=archived(source / 'validation_v1/Base_best.pt.json'),
                   Interpolation=archived(source / 'validation_v1/Interpolation.json'))
    result = verify_records(lock['plan'], lock['expected_evaluation'], records, payload['analysis'])
    result.update(analysis_sha256=args.analysis_sha256, verifier_sha256=sha(__file__),
                  scope='Independent raw-row IC arithmetic, direct paired bootstrap and fixed selection; no model or solver recomputation.')
    target = report / 'independent-verification.json'
    if target.exists():
        raise FileExistsError('Preserve earlier verification')
    target.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
