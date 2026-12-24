"""Bind all prospective collection variants; choose none from partial activity."""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROJECT = ROOT / 'code/PhyCoFlow-MultiFieldReconstruction-main'
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / 'src'))

from cases.canonical_extension.data import file_sha256
from cases.canonical_extension.training import write_json
from cases.canonical_matched.collection import collect_validation


def main():
    here = Path(__file__).resolve().parent
    destination = here / 'collection-design-v1'
    if destination.exists():
        raise FileExistsError('Preserve earlier collection designs')
    design_path = here / 'design-v1/release.json'
    expected_design = '93a5ea5c4c0d49d3d5569273e47d9dd99936c5edbd00f7277c604e36f9381946'
    assert file_sha256(design_path) == expected_design
    design = json.loads(design_path.read_text())
    for path, digest in design['files'].items():
        assert file_sha256(path) == digest, path
    pilot_lock = ROOT / 'docs/ks-residual-source-results/protocol-v1/lock.json'
    pilot = json.loads(pilot_lock.read_text())
    expected = pilot['expected_evaluation']
    assert expected['trajectory_ids'] == [str(i) for i in range(70192, 70224)]
    assert expected['split'] == 'validation' and expected['frames'] == [None] and expected['draws'] == 2
    settings_path = ROOT / 'docs/canonical-extension-source-v1/post_settings.json'
    old = json.loads(settings_path.read_text())
    settings = {k: old[k] for k in ('steps', 'lr', 'validate_every', 'checkpoint_every', 'calibration_batches', 'auxiliary')}
    audit = Path(pilot['source_root']) / 'residual_activity_audit_v1'
    post_identity = json.loads((audit / 'protocol.json').read_text())
    archive = json.loads((audit / 'sources.json').read_text())
    code_hash = hashlib.sha256(json.dumps(archive, sort_keys=True).encode()).hexdigest()
    assert code_hash == post_identity['source_code_hash']
    for relative, text in archive.items():
        assert (PROJECT / relative).read_text() == text, relative
    files = {str(design_path): expected_design, str(pilot_lock): file_sha256(pilot_lock),
             str(Path(__file__)): file_sha256(Path(__file__))}
    for name in ('plan.py', 'execution.py', 'collection.py'):
        path = PROJECT / 'cases/canonical_matched' / name
        files[str(path)] = file_sha256(path)
    destination.mkdir()
    variants = {}
    for label, specification in design['variants'].items():
        path = here / 'design-v1' / (label + '.json')
        assert file_sha256(path) == specification['sha256']
        plan = json.loads(path.read_text())
        plan_hash = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
        lock = {'source_root': pilot['source_root'], 'profile': 'matched_post_v1',
                'source_sha256': design['source_checkpoint_sha256'], 'plan': plan,
                'expected_evaluation': expected, 'post_source_code_hash': code_hash,
                'post_settings': {str(lr): {**settings, 'lr': lr, 'matched_design_hash': plan_hash,
                    'matched_execution_sha256': files[str(PROJECT / 'cases/canonical_matched/execution.py')]}
                    for lr in sorted({r['lr'] for r in plan['candidates']})}}
        lock_path = destination / (label + '.json')
        write_json(lock_path, lock)
        # Read-only real-source probe: no matched candidate has been trained.
        try:
            collect_validation(lock)
        except FileNotFoundError as error:
            missing = str(error.filename)
            assert '/matched_post_v1/' in missing and missing.endswith('/complete.json')
        else:
            raise RuntimeError('Expected missing production candidates during preparation')
        variants[label] = {'sha256': file_sha256(lock_path), 'readiness_probe_missing': missing}
    write_json(destination / 'release.json', {'files': files, 'variants': variants,
                'source_design_sha256': expected_design, 'chosen_variant': None,
                'gpu_submission_authorized': False, 'confirmation_claim': False,
                'scope': 'Prospective artifact collection locks; execution allocation and readiness remain separate'})
    print(json.dumps({'collection_design': str(destination), 'variants': len(variants),
                      'release_sha256': file_sha256(destination / 'release.json')}))


if __name__ == '__main__':
    main()
