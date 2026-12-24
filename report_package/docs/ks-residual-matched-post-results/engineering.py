"""Render a full 49-candidate synthetic layout; never load production outcomes."""
import argparse
import json
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2] / 'code/PhyCoFlow-MultiFieldReconstruction-main'
sys.path[:0] = [str(PROJECT), str(PROJECT / 'src')]

from analysis import analyze
from cases.canonical_matched.collection import METRICS
from cases.canonical_matched.plan import build_search
from report import render, sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path(__file__).with_name('engineering-v1'))
    args = parser.parse_args()
    plan = build_search(inactive_families=[])
    expected = {'case': 'ks', 'source_seed': 142, 'split': 'validation',
                'trajectory_ids': [str(i) for i in range(32)], 'frames': [None], 'draws': 2}
    records = {}
    for index, name in enumerate([c['id'] for c in plan['candidates']] + ['Base', 'Interpolation']):
        mse = 1e-8 * (1 + (index % 7 - 3) * .015)
        phy = 2e-6 * (1 + (index % 11 - 5) * .035)
        rows = []
        for i in range(32):
            for draw in (0, 1):
                values = {m: phy * (1 + i / 100 + draw / 1000) for m in METRICS}
                values['normalized_mse'] = mse * (1 + i / 100 + draw / 1000)
                rows.append({'source_seed': 142, 'trajectory_id': str(i), 'frame': None,
                             'draw': draw, 'metrics': values})
        records[name] = {'complete': True, 'identity': expected.copy(), 'rows': rows}
    result = {'analysis': analyze(plan, records, expected), 'candidate_count': 49, 'row_count': 3264,
              'inputs': {}, 'completions': {}, 'calibrations': {},
              'costs': {'candidate_updates': 14700, 'candidate_phase_seconds': 98.,
                        'selected_noops': 7, 'source_phase_seconds': 100.,
                        'calibration_preparation': {'seconds': 1.}, 'evaluation_invocations': []},
              'engineering_only': True, 'confirmation_claim': False}
    receipt = render(result, args.output, engineering=True)
    receipt['artifacts'] = {p.name: sha(p) for p in args.output.iterdir() if p.is_file()}
    (args.output / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps({'engineering_report': str(args.output)}))


if __name__ == '__main__':
    main()
