"""Review the complete fixed training-only calibration before choosing a design variant."""
import csv
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    here = Path(__file__).resolve().parent
    audit = here / 'activity-v1'
    status = json.loads((audit / 'status.json').read_text())
    if status.get('complete') is not True:
        raise ValueError('The fixed eight-batch activity audit is still incomplete')
    out = here / 'activity-review-v1'
    if out.exists():
        raise FileExistsError('Preserve the completed activity review')
    inputs = {}
    receipt = json.loads((audit / 'receipt.json').read_text())
    for name, digest in receipt.items():
        path = audit / name
        assert sha(path) == digest, path
        inputs[str(path)] = digest
    protocol = json.loads((audit / 'protocol.json').read_text())
    record = json.loads((audit / 'calibration.json').read_text())
    identity = json.loads((audit / 'post-protocol.json').read_text())
    assert hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest() == record['post_hash']
    assert sha(here / 'audit.py') == protocol['script_sha256']
    assert protocol['optimizer_updates'] == status['optimizer_updates'] == 0
    assert record['split'] == 'train' and len(record['records']) == 8
    assert protocol['training_batch_seeds'] == list(range(700000, 700008))
    assert protocol['reconstruction_seeds'] == list(range(800000, 800008))
    assert record['source_sha256'] == protocol['source_sha256']
    design_path = here / 'design-v1/release.json'
    assert sha(design_path) == '93a5ea5c4c0d49d3d5569273e47d9dd99936c5edbd00f7277c604e36f9381946'
    design = json.loads(design_path.read_text())
    assert protocol['source_sha256'] == design['source_checkpoint_sha256']
    for path, digest in design['files'].items():
        assert sha(Path(path)) == digest, path
        inputs[path] = digest
    root = here.parents[1]
    source_cfg = json.loads((root / 'docs/ks-residual-source-v1/seed142.json').read_text())
    residual = json.loads((Path(source_cfg['output']) / 'residual_calibration.json').read_text())
    training_ids = set(residual['sample_ids'])
    assert len(training_ids) == 192
    assert all(len(row['sample_ids']) == 4 and set(row['sample_ids']) <= training_ids for row in record['records'])
    assert record['scale_bounds'] == [1e-12, 1e12]
    names = ('Data', 'PDE', 'A', 'B_SF', 'B_SF_lag', 'B_SF_band', 'C')
    rms = {name: math.sqrt(math.fsum(row['norms'][name] ** 2 for row in record['records']) / 8) for name in names}
    assert rms['Data'] > 1e-12
    summaries = []
    for name in names:
        norms = [row['norms'][name] for row in record['records']]
        assert all(math.isfinite(v) and v >= 0 for v in norms)
        assert math.isclose(rms[name], record['rms_norms'][name], rel_tol=1e-12, abs_tol=1e-25)
        inactive = name != 'Data' and rms[name] <= 1e-12
        assert (name in record['inactive_families']) == inactive
        raw_scale = None if name == 'Data' or inactive else rms['Data'] / rms[name]
        scale = None if raw_scale is None else min(1e12, max(1e-12, raw_scale))
        if scale is not None:
            assert math.isclose(raw_scale, record['raw_scales'][name], rel_tol=1e-12)
            assert math.isclose(scale, record['scales'][name], rel_tol=1e-12)
        summaries.append({'objective': name, 'zero_gradient_batches': norms.count(0.),
                          'below_threshold_batches': sum(v <= 1e-12 for v in norms),
                          'rms_gradient_norm': rms[name], 'raw_scale': raw_scale,
                          'scale': scale, 'inactive': inactive})
    families = ('A', 'B_SF', 'C')
    inactive = [name for name in families if name in record['inactive_families']]
    variant = None if len(inactive) == 3 or 'PDE' in record['inactive_families'] else 'inactive_' + ('_'.join(inactive) or 'none')
    if variant is not None:
        assert variant in design['variants']
    review = {'reviewed_at_utc': datetime.now(timezone.utc).isoformat(), 'inputs': inputs,
              'audit_wall_seconds_after_initial_authentication': status['wall_seconds'],
              'source_sha256': record['source_sha256'], 'batches': 8,
              'unique_training_samples': len({s for row in record['records'] for s in row['sample_ids']}),
              'objectives': summaries, 'cpu_supported_variant': variant,
              'production_gpu_activity_gate_required': True, 'confirmation_claim': False,
              'limits': ['Local CPU gradient activity, not GPU replication or physical usefulness.',
                         'No gradient cosine/conflict diagnostic was measured on this residual source.',
                         'Hard-forward topology uses a straight-through estimator; zero batches remain explicit.']}
    out.mkdir()
    (out / 'review.json').write_text(json.dumps(review, indent=2) + '\n')
    with (out / 'summary.csv').open('w') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    (out / 'receipt.json').write_text(json.dumps({'review_sha256': sha(out / 'review.json'),
                                                'csv_sha256': sha(out / 'summary.csv'),
                                                'reviewer_sha256': sha(Path(__file__))}, indent=2) + '\n')
    print(json.dumps({'review': str(out), 'cpu_supported_variant': variant, 'objectives': summaries}))


if __name__ == '__main__':
    main()
