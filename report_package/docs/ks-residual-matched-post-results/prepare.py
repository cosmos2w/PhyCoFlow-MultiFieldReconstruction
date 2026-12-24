"""Seal the report contract without reading post-training outcomes."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    release = ROOT / 'docs/ks-residual-matched-post-v1/execution-v1/release.json'
    source = ROOT / 'docs/ks-residual-source-results/source142-v1/analysis.json'
    expected = {
        release: '9f29466e397dbf39a26384e8b38a9e6174d3fa258323b44a21a1d1bd1f48dce4',
        source: '9ecf3686ed46c01249591334cf5a698b9db705d3f2d97abb1fd746995c2acc5e',
    }
    for path, digest in expected.items():
        if sha(path) != digest:
            raise ValueError('Previously sealed input changed: ' + str(path))
    out = HERE / 'plan-v1'
    out.mkdir()
    plan = {
        'type': 'ks_residual_matched_validation_report_v1',
        'execution_release': str(release), 'execution_release_sha256': expected[release],
        'source_report': str(source), 'source_report_sha256': expected[source],
        'report_files': {str(HERE / name): sha(HERE / name) for name in
                         ('analysis.py', 'collect.py', 'report.py', 'protocol.md')},
        'selection': 'Unchanged sealed search selector; require complete driver and all candidates.',
        'bootstrap': {'resamples': 10000, 'seed': 20260908,
                      'unit': 'paired validation IC after averaging two draws',
                      'interval': 'percentile 2.5% and 97.5%; conditional on selected methods and source'},
        'new_confirmation_margins': False, 'confirmation_claim': False,
    }
    target = out / 'plan.json'
    target.write_text(json.dumps(plan, indent=2) + '\n')
    (out / 'release.json').write_text(json.dumps({
        'plan': str(target), 'plan_sha256': sha(target),
        'preparation_sha256': sha(__file__), 'production_results_available': False,
        'engineering_files': {str(HERE / name): sha(HERE / name) for name in
                              ('engineering.py', 'test_analysis.py', 'test_collect.py')},
    }, indent=2) + '\n')
    print(json.dumps({'plan': str(target), 'sha256': sha(target)}))


if __name__ == '__main__':
    main()
