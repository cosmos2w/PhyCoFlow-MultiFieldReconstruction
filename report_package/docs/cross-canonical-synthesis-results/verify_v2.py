"""Independently reconcile synthesis exports with their archived analysis records."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report', type=Path)
    args = parser.parse_args()
    report = args.report
    receipt = json.loads((report / 'receipt.json').read_text())
    for relative, expected in receipt['artifacts'].items():
        if digest(report / relative) != expected:
            raise ValueError('Changed report artifact: ' + relative)
    analyses = {}
    for path, expected in receipt['inputs'].items():
        archive = report / 'inputs' / (expected + Path(path).suffix)
        if digest(archive) != expected or digest(path) != expected:
            raise ValueError('Changed source or archive: ' + path)
        if path.endswith('/analysis.json'):
            analyses[expected] = json.loads(archive.read_text())
    expected_effects = {}
    def visit(value):
        if isinstance(value, dict):
            if {'candidate', 'reference', 'metric', 'relative_change', 'counts'} <= value.keys():
                key = (value['candidate'], value['reference'], value['metric'])
                expected_effects.setdefault(key, []).append(value)
            else:
                for child in value.values():
                    visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)
    for value in analyses.values():
        visit(value)
    effects = json.loads((report / 'effects.json').read_text())
    exported_csv = list(csv.DictReader((report / 'effects.csv').open()))
    if len(effects) != 24 or len(exported_csv) != 24:
        raise ValueError('Incomplete planned export')
    for value, row in zip(effects, exported_csv, strict=True):
        key = (value['candidate'], value['reference'], value['metric'])
        original = {k: v for k, v in value.items() if k not in ('case', 'stage')}
        if original not in expected_effects[key]:
            raise ValueError('Effect differs from archived original')
        for k, v in row.items():
            if (float(v) != value[k]) if k in ('relative_change', 'low', 'high') else (v != value[k]):
                raise ValueError('CSV differs from JSON')
    new = json.loads((report / 'new-evidence.json').read_text())
    ks = analyses['32a42f39e0aa6008abe04e1b1f48332a5058acce934cd7597e85a9df53a65ed7']['analysis']
    br = analyses['ebf5aef0b770e3c18823e79154510747d7c0c352ea2701c322de865097bcee85']['analysis']
    if new != {'ks_matched': ks, 'br_sampler': br}:
        raise ValueError('New evidence differs from the reviewed records')
    ks_count = br_count = 0
    for label, metrics in ks['contrasts'].items():
        candidate, reference = label.split(' versus ')
        for metric, value in metrics.items():
            cm = ks['means'][ks['roles'][candidate]][metric]
            rm = ks['means'][ks['roles'][reference]][metric]
            assert math.isclose(cm - rm, value['difference'], rel_tol=1e-9, abs_tol=1e-16)
            assert math.isclose((cm / rm - 1) * 100, value['relative_change_percent'], rel_tol=1e-9, abs_tol=1e-8)
            ks_count += 1
    for reference, metrics in br['comparisons'].items():
        for metric, value in metrics.items():
            cm = br['means']['Align32'][metric]
            rm = br['means'][reference][metric]
            assert math.isclose(cm - rm, value['difference'], rel_tol=1e-9, abs_tol=1e-14)
            if value['ratio'] is not None:
                assert math.isclose(cm / rm, value['ratio'], rel_tol=1e-9, abs_tol=1e-12)
            br_count += 1
    assert ks_count == 150 and br_count == 220
    assert len(ks['roles']) == 10
    assert len(br['screens']) == 3 and not any(v['mean_order_passed'] for v in br['screens'].values())
    cost = analyses['c39e1c7145d0076fe734afdb072bfd2aae59f392bae1fe87a01a9f48b1aceb06']
    allocation = analyses['3ac9c5d9fde57e561a396048c96f319f03ccdd3a1fe8d9264cd886f38b908035']
    rows = cost['completed_phases']
    assert len(rows) == 674
    hours = sum(r['recorded_phase_seconds'] for r in rows) / 3600
    noops = [r for r in rows if r['selected_zero']]
    assert len(noops) == 62 and sum(r['executed_updates'] for r in noops) == 14300
    assert f'{hours:.3f}' == '42.117'
    assert f"{allocation['total_allocated_h100_hours']:.6f}" == '27.285278'
    text = (report / 'manuscript.md').read_text()
    for expected in ('42.117', '27.285278', '14,300', '2.858', '674', '2.3624', '14.48%'):
        assert expected in text
    assert f"{br['comparisons']['ArchivedData+Smoothing32']['v_gradient_error']['ratio']:.4f}" == '2.3624'
    assert f"{100 * (br['comparisons']['Align8_calls']['normalized_mse']['ratio'] - 1):.2f}" == '14.48'
    result = {'effect_records_exactly_reconciled': 24, 'csv_rows': 24,
              'new_ks_contrasts_and_intervals_exactly_preserved': ks_count,
              'new_br_comparisons_and_intervals_exactly_preserved': br_count,
              'new_means_exactly_preserved': sum(len(v) for v in ks['means'].values()) + sum(len(v) for v in br['means'].values()),
              'ks_selection_roles': 10, 'br_failed_screens': 3,
              'cost_rows': len(rows), 'recorded_phase_hours': hours,
              'authenticated_inputs_and_copies': len(receipt['inputs']),
              'authenticated_artifacts': len(receipt['artifacts']),
              'pdf_sha256': digest(report / 'manuscript.pdf'),
              'verification_script_sha256': digest(__file__),
              'limits': 'Reconciles existing effects/intervals; no raw-row bootstrap, model or solver recomputation.'}
    target = report / 'numerical-verification.json'
    if target.exists():
        raise FileExistsError('Preserve earlier verification')
    target.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
