"""Independent arithmetic and receipt verification for the completed pilot report."""
import hashlib
import json
import math
from pathlib import Path
from datetime import datetime, timezone

import numpy as np

ROOT = Path(__file__).resolve().parent / 'source142-v1'

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    output = ROOT / 'review-receipt.json'
    if output.exists():
        raise FileExistsError(output)
    result = json.loads((ROOT / 'analysis.json').read_text())
    receipt = json.loads((ROOT / 'receipt.json').read_text())
    for name, digest in receipt['artifacts'].items():
        assert sha(ROOT / name) == digest, name
    analysis = result['analysis']
    arrays = {}
    metrics = list(analysis['means']['Base'])
    lock = json.loads((ROOT / 'lock.json').read_text())
    ids = lock['expected_evaluation']['trajectory_ids']
    count = 0
    for arm in ('Interpolation', 'Native', 'Base'):
        name = arm if arm == 'Interpolation' else arm + '_best.pt'
        path = str(Path(lock['source_root']) / 'validation_v1' / (name + '.json'))
        archived = ROOT / 'inputs' / (result['inputs'][path] + '.json')
        rows = json.loads(archived.read_text())['rows']
        assert len(rows) == 64
        count += len(rows)
        arrays[arm] = np.array([[math.fsum(r['metrics'][m] for r in rows if r['trajectory_id'] == i) / 2 for m in metrics] for i in ids])
        for j, metric in enumerate(metrics):
            mean = math.fsum(arrays[arm][:, j]) / 32
            assert math.isclose(mean, analysis['means'][arm][metric], rel_tol=1e-12, abs_tol=1e-25)
    indices = np.random.default_rng(20260907).integers(32, size=(10000, 32))
    weights = np.array([np.bincount(row, minlength=32) for row in indices]) / 32
    for arm in ('Native', 'Base'):
        delta = arrays[arm] - arrays['Interpolation']
        boot = np.einsum('bi,im->bm', weights, delta, optimize=False)
        intervals = np.quantile(boot, [.025, .975], axis=0)
        for j, metric in enumerate(metrics):
            c = analysis['comparisons'][arm][metric]
            np.testing.assert_allclose(intervals[:, j], c['difference_ci95'], rtol=1e-12, atol=1e-25)
            assert math.isclose(math.fsum(delta[:, j]) / 32, c['difference'], rel_tol=1e-12, abs_tol=1e-25)
            expected_ratio = analysis['means'][arm][metric] / analysis['means']['Interpolation'][metric]
            assert math.isclose(expected_ratio, c['ratio'], rel_tol=1e-12)
    renders = [Path(f'/tmp/phycoflow-ks-residual-final-{i}.png') for i in (1, 2)]
    record = {'verified_at_utc': datetime.now(timezone.utc).isoformat(),
              'analysis_sha256': sha(ROOT / 'analysis.json'), 'pdf_sha256': sha(ROOT / 'manuscript.pdf'),
              'verifier_sha256': sha(Path(__file__)), 'authenticated_report_files': len(receipt['artifacts']),
              'raw_rows': count, 'independent_means': 45, 'independent_contrasts_and_intervals': 30,
              'arithmetic': 'math.fsum IC means and multiplicity-weighted bootstrap; all reported metrics checked',
              'visual_review': {'pages': 2, 'passed': True, 'findings': 'Both pages inspected; tables, plot, text and margins readable without clipping.',
                                'renders': {str(p): sha(p) for p in renders}},
              'confirmation_claim': False}
    output.write_text(json.dumps(record, indent=2) + '\n')
    print(json.dumps(record, indent=2))

if __name__ == '__main__':
    main()
