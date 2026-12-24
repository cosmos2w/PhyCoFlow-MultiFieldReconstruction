"""Seal a single bounded KS search request after the complete activity review."""
import hashlib
import json
from pathlib import Path


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    here = Path(__file__).resolve().parent
    root = here.parents[1]
    project = root / 'code/PhyCoFlow-MultiFieldReconstruction-main'
    output = here / 'execution-v1'
    if output.exists():
        raise FileExistsError('Preserve earlier execution releases')
    source_design = here / 'design-v1/release.json'
    collection_design = here / 'collection-design-v1/release.json'
    assert sha(source_design) == '93a5ea5c4c0d49d3d5569273e47d9dd99936c5edbd00f7277c604e36f9381946'
    assert sha(collection_design) == 'e577961788a228524848c2df459a1ed6db8f793a60515f0b5ff2e8b38bcf4570'
    design = json.loads(source_design.read_text())
    collection = json.loads(collection_design.read_text())
    review_path = here / 'activity-review-v1/review.json'
    review = json.loads(review_path.read_text())
    receipt_path = review_path.with_name('receipt.json')
    receipt = json.loads(receipt_path.read_text())
    assert sha(review_path) == receipt['review_sha256']
    assert sha(here / 'review_activity.py') == receipt['reviewer_sha256']
    assert review['batches'] == 8 and review['source_sha256'] == design['source_checkpoint_sha256']
    variant = review['cpu_supported_variant']
    if variant is None:
        raise ValueError('No available matched strategy; preserve the activity result')
    collection_lock = here / 'collection-design-v1' / (variant + '.json')
    assert sha(collection_lock) == collection['variants'][variant]['sha256']
    lock = json.loads(collection_lock.read_text())
    source_config = root / 'docs/ks-residual-source-v1/seed142.json'
    cfg = json.loads(source_config.read_text())
    source = Path(cfg['output'])
    files = {**design['files'], **collection['files'], **review['inputs']}
    for path in (source_design, collection_design, collection_lock, review_path, receipt_path,
                 review_path.with_name('summary.csv'), here / 'review_activity.py', here / 'driver.py',
                 here / 'test_driver.py', Path(__file__), here / 'execution-engineering-v1.json'):
        files[str(path)] = sha(path)
    # Bind live implementations against the actual source and auxiliary archives.
    for path in (source / 'sources.json', source / 'residual_calibration.sources.json',
                 source / 'residual_activity_audit_v1/sources.json'):
        files[str(path)] = sha(path)
        for relative, text in json.loads(path.read_text()).items():
            code = project / relative
            assert code.read_text() == text, code
            files[str(code)] = sha(code)
    for name, digest in files.items():
        assert sha(name) == digest, name
    release = {'type': 'ks_residual_matched_post_execution_v1', 'files': files,
               'source_config': str(source_config), 'collection_lock': str(collection_lock),
               'cpu_review': str(review_path), 'variant': variant,
               'maximum_updates': lock['plan']['optimizer_updates'],
               'resources': {'account': 'cnteef', 'partition': 'gpu-h100', 'h100': 1,
                             'cpus': 12, 'memory_gib': 125, 'maximum_hours': 8},
               'automatic_resubmission': False, 'confirmation_claim': False}
    output.mkdir()
    release_path = output / 'release.json'
    release_path.write_text(json.dumps(release, indent=2) + '\n')
    digest = sha(release_path)
    shell = f'''#!/bin/bash
#SBATCH --job-name=phycoflow-ks-post-v1
#SBATCH --account=cnteef
#SBATCH --partition=gpu-h100
#SBATCH --gres=gpu:h100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=125G
#SBATCH --time=08:00:00
#SBATCH --no-requeue
#SBATCH --chdir={project}
#SBATCH --output=/scratch/zituoc/phycoflow-scaleup.lG3n7e/ks-matched-post-v1-%j.log
set -euo pipefail
exec {root}/.venv/bin/python -u {here}/driver.py --release {release_path} --release-sha256 {digest} "$@"
'''
    shell_path = output / 'run.sh'
    shell_path.write_text(shell)
    plan = {'submission_argv': ['sbatch', '--parsable', str(shell_path)],
            'submission_authorized': False, 'job_submitted': False,
            'release_sha256': digest, 'shell_sha256': sha(shell_path),
            'driver_sha256': sha(here / 'driver.py'),
            'resources': release['resources'], 'variant': variant,
            'candidate_count': len(lock['plan']['candidates']),
            'optimizer_updates': release['maximum_updates'],
            'predecessor': '18104837; already completed, independently checked by driver',
            'resume_policy': 'Fresh submission only; later allocations require separate authorization and explicit --resume'}
    (output / 'submission-plan.json').write_text(json.dumps(plan, indent=2) + '\n')
    print(json.dumps({'release': str(release_path), 'release_sha256': digest,
                      'files': len(files), 'candidates': len(lock['plan']['candidates']),
                      'optimizer_updates': release['maximum_updates']}))


if __name__ == '__main__':
    main()
