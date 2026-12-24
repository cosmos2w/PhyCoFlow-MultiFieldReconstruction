"""Training-only activity audit using the unchanged canonical calibration API."""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
PROJECT = ROOT / 'code/PhyCoFlow-MultiFieldReconstruction-main'
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / 'src'))

import torch
from cases.canonical_extension.data import file_sha256
from cases.canonical_extension.post import CanonicalPost
from cases.canonical_extension.training import write_json
from cases.canonical_extension.training_data import CanonicalData
from cases.canonical_residual.training import ResidualExperiment


def main():
    destination = Path(__file__).with_name('activity-v1')
    if destination.exists():
        raise FileExistsError('Preserve the existing activity audit')
    pilot = ROOT / 'docs/ks-residual-source-results/source142-v1'
    report = json.loads((pilot / 'analysis.json').read_text())
    review = json.loads((pilot / 'review-receipt.json').read_text())
    assert file_sha256(pilot / 'analysis.json') == review['analysis_sha256']
    assert report['analysis']['development_screen']['passed'] is True
    for path, digest in report['inputs'].items():
        assert file_sha256(path) == digest, path
    cfg_path = ROOT / 'docs/ks-residual-source-v1/seed142.json'
    settings_path = ROOT / 'docs/canonical-extension-source-v1/post_settings.json'
    cfg = json.loads(cfg_path.read_text())
    settings = json.loads(settings_path.read_text())
    protocol = {'purpose': 'Pre-search activity audit on the completed residual Base; no optimization or held-out evaluation',
                'source_sha256': report['completed']['Base']['best_sha256'],
                'source_report_sha256': review['analysis_sha256'],
                'source_config_sha256': file_sha256(cfg_path),
                'settings_sha256': file_sha256(settings_path),
                'script_sha256': file_sha256(Path(__file__)),
                'training_batch_seeds': list(range(700000, 700008)),
                'reconstruction_seeds': list(range(800000, 800008)),
                'batch_size': 4, 'sampling_steps': 8, 'cpu_threads': 2,
                'device': 'cpu', 'optimizer_updates': 0,
                'calibration': 'Unchanged CanonicalPost.calibration, eight batches, RMS relative to residual Data objective',
                'limitation': 'CPU local gradients; GPU calibration must be measured separately before a production search',
                'inactive_policy': 'Record inactivity; do not change loss definitions, floors or topology to force activity; no automatic search launch'}
    assert settings['calibration_batches'] == 8
    destination.mkdir()
    write_json(destination / 'protocol.json', protocol)
    torch.set_num_threads(2)
    start = perf_counter()
    write_json(destination / 'status.json', {'complete': False, 'started_at_utc': datetime.now(timezone.utc).isoformat()})
    data = CanonicalData(**{**cfg['data'], 'device': 'cpu'})
    try:
        experiment = ResidualExperiment(cfg['training'], data, cfg['output'])
        assert experiment.cfg['batch_size'] == 4 and experiment.cfg['sampling_steps'] == 8
        post = CanonicalPost(experiment, settings, profile='residual_activity_audit_v1')
        assert post.source_hash == protocol['source_sha256']
        calibration = post.calibration()
        ids = {data.readers['train'].trajectory_ids[i] for i in data.splits['train']}
        assert len(calibration['records']) == 8
        assert all(sample.rsplit(':', 1)[0] in ids for row in calibration['records'] for sample in row['sample_ids'])
        assert file_sha256(post.source) == protocol['source_sha256']
        write_json(destination / 'calibration.json', calibration)
        write_json(destination / 'post-protocol.json', json.loads((post.output / 'protocol.json').read_text()))
        write_json(destination / 'sources.json', json.loads((post.output / 'sources.json').read_text()))
        result = {'complete': True, 'finished_at_utc': datetime.now(timezone.utc).isoformat(),
                  'wall_seconds': perf_counter() - start, 'optimizer_updates': 0,
                  'inactive_families': calibration['inactive_families'],
                  'training_membership_verified': True, 'source_unchanged': True,
                  'confirmation_claim': False}
        write_json(destination / 'status.json', result)
        write_json(destination / 'receipt.json', {p.name: file_sha256(p) for p in destination.iterdir() if p.is_file()})
        print(json.dumps(result), flush=True)
    finally:
        data.close()


if __name__ == '__main__':
    main()
