"""Seal the availability-dependent search rules before production outcomes exist."""
import json
import sys
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROJECT = ROOT / 'code/PhyCoFlow-MultiFieldReconstruction-main'
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / 'src'))

from cases.canonical_extension.data import file_sha256
from cases.canonical_extension.training import write_json
from cases.canonical_matched.plan import FAMILIES, build_search


def main():
    here = Path(__file__).resolve().parent
    out = here / 'design-v1'
    if out.exists():
        raise FileExistsError('Preserve existing design releases')
    report_path = ROOT / 'docs/ks-residual-source-results/source142-v1/analysis.json'
    report = json.loads(report_path.read_text())
    review_path = report_path.with_name('review-receipt.json')
    review = json.loads(review_path.read_text())
    assert file_sha256(report_path) == review['analysis_sha256']
    assert report['analysis']['development_screen']['passed']
    inputs = {**report['inputs'], str(report_path): file_sha256(report_path),
              str(review_path): file_sha256(review_path)}
    for path in (here / 'protocol.md', Path(__file__),
                 PROJECT / 'cases/canonical_matched/plan.py',
                 PROJECT / 'tests/test_canonical_matched_plan.py',
                 PROJECT / 'tests/test_residual_post_integration.py',
                 ROOT / 'docs/canonical-extension-source-v1/post_settings.json'):
        inputs[str(path)] = file_sha256(path)
    for path, digest in inputs.items():
        assert file_sha256(path) == digest, path
    out.mkdir()
    variants = {}
    for count in range(3):
        for inactive in combinations(FAMILIES, count):
            label = 'inactive_' + ('_'.join(inactive) or 'none')
            plan = build_search(inactive_families=list(inactive))
            write_json(out / (label + '.json'), plan)
            variants[label] = {'sha256': file_sha256(out / (label + '.json')),
                               'inactive_families': list(inactive),
                               'candidates': len(plan['candidates']),
                               'optimizer_updates': plan['optimizer_updates']}
    write_json(out / 'release.json', {'stage': 'Prospective design only; execution release pending',
               'files': inputs, 'variants': variants,
               'source_checkpoint_sha256': report['completed']['Base']['best_sha256'],
               'selection_data': 'Validation only; complete artifacts and exact coverage must be authenticated before select_search_means',
               'cpu_activity_result_used_to_choose_variant': False,
               'production_calibration_required': True,
               'gpu_submission_authorized': False,
               'confirmation_claim': False})
    print(json.dumps({'design': str(out), 'release_sha256': file_sha256(out / 'release.json'),
                      'input_files': len(inputs), 'availability_variants': len(variants)}))


if __name__ == '__main__':
    main()
