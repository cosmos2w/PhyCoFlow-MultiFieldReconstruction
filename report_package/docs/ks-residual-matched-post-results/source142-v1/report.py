"""Render an authenticated completed search into a compact development report."""
import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROJECT = ROOT / 'code/PhyCoFlow-MultiFieldReconstruction-main'
sys.path[:0] = [str(PROJECT), str(PROJECT / 'src')]

from cases.canonical_matched.collection import METRICS
from collect import load_trial, sha


def render(result, out, *, engineering=False):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from reportlab.lib import colors
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.platypus import (
        Image,
        PageBreak,
        Paragraph,
        SimpleDocTemplate,
        Spacer,
        Table,
        TableStyle,
    )

    if out.exists():
        raise FileExistsError('Preserve existing reports')
    out.mkdir(parents=True)
    a = result['analysis']
    selection = a['selection']
    anchor = a['means'][selection['anchor_id']]
    ratios = anchor['normalized_mse'] > 0 and anchor['derivative_composite_error'] > 0
    fig, ax = plt.subplots(figsize=(8.2, 2.7), constrained_layout=True)
    for strategy, color in [('Data', '#627A91'), ('PDE', '#BD7445'), ('coherence', '#167E7D')]:
        rows = [r for r in selection['candidates'] if r['strategy'] == strategy]
        x = [r['means']['normalized_mse'] / (anchor['normalized_mse'] if ratios else 1) for r in rows]
        y = [r['means']['derivative_composite_error'] / (anchor['derivative_composite_error'] if ratios else 1) for r in rows]
        ax.scatter(x, y, color=color, label=strategy, s=28, alpha=.8)
        chosen = selection['strategies'][strategy]['means']
        ax.scatter([chosen['normalized_mse'] / (anchor['normalized_mse'] if ratios else 1)],
                   [chosen['derivative_composite_error'] / (anchor['derivative_composite_error'] if ratios else 1)],
                   marker='*', s=130, color=color, edgecolor='black', linewidth=.6)
    ax.axvline(1.05 if ratios else 1.05 * anchor['normalized_mse'], color='#888888', linestyle='--', linewidth=1)
    ax.set_xlabel('MSE / anchor Data' if ratios else 'MSE (zero anchor: raw means)')
    ax.set_ylabel('Derivative error / anchor Data' if ratios else 'Derivative error')
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    fig.savefig(out / 'search.png', dpi=180)
    fig.savefig(out / 'search.pdf')
    plt.close(fig)
    body = ParagraphStyle('body', fontName='Helvetica', fontSize=8.5, leading=11, spaceAfter=7)
    heading = ParagraphStyle('heading', parent=body, fontName='Helvetica-Bold', fontSize=13, leading=16, spaceBefore=8)
    title = ParagraphStyle('title', parent=heading, fontSize=18, leading=22)
    cell = ParagraphStyle('cell', parent=body, fontSize=7, leading=9, spaceAfter=0)
    story, prose = [], []
    prefix = 'ENGINEERING FIXTURE — NOT SCIENTIFIC RESULTS. ' if engineering else ''

    def p(text, style=body):
        story.append(Paragraph(text, style))
        prose.append(text)

    def table(rows, widths):
        t = Table([[Paragraph(str(x), cell) for x in row] for row in rows], colWidths=widths, repeatRows=1)
        t.setStyle(TableStyle([('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#DDEAE9')),
                              ('VALIGN', (0, 0), (-1, -1), 'TOP'),
                              ('TOPPADDING', (0, 0), (-1, -1), 4), ('BOTTOMPADDING', (0, 0), (-1, -1), 4)]))
        story.append(t)
        story.append(Spacer(1, 7))

    def effects(pairs):
        rows = [['Comparison / endpoint', 'Change', 'Paired 95% interval']]
        for pair in pairs:
            if pair not in a['contrasts']:
                continue
            for metric, label in [('normalized_mse', 'MSE'), ('derivative_composite_error', 'derivative')]:
                v = a['contrasts'][pair][metric]
                percent = v['relative_change_percent']
                ci = v['relative_change_ci95_percent']
                rows.append([pair + ' / ' + label, 'undefined' if percent is None else f'{percent:+.2f}%',
                             'undefined; see absolute CSV' if ci is None else f'[{ci[0]:+.2f}%, {ci[1]:+.2f}%]'])
        table(rows, [278, 74, 140])

    p(prefix + 'KS residual: matched post-training development', title)
    counts = {s: sum(r['strategy'] == s for r in selection['candidates']) for s in ('coherence', 'PDE', 'Data')}
    p(f'{counts["coherence"]} coherence candidates, {counts["PDE"]} distinct PDE candidates and {counts["Data"]} learning-rate Data controls. Every child spends 300 updates, with the same seven validation-MSE checkpoints. Stars identify selected strategies; the dashed line is the common 5% MSE safeguard.')
    p('Checkpoint and strategy selection used these validation ICs. Results and nominal paired intervals are development evidence conditional on one source; they do not establish fresh confirmation or independent-source generalization.')
    story.append(Image(str(out / 'search.png'), width=492, height=162))
    rows = [['Role', 'Selected candidate / control', 'MSE', 'Derivative', 'MSE guard']]
    for role, name in a['roles'].items():
        m = a['means'][name]
        candidate = next((r for r in selection['candidates'] if r['id'] == name), None)
        rows.append([role, name, f'{m["normalized_mse"]:.4g}', f'{m["derivative_composite_error"]:.4g}',
                     'control' if candidate is None else ('pass' if candidate['mse_guard_passed'] else 'FAIL')])
    table(rows, [90, 192, 72, 76, 62])
    p('All candidates appear in the scatter and CSV, including failed safeguards and selected no-ops. If every candidate in a strategy fails, its minimum-MSE failure is retained. Frozen controls are shown in the table; interpolation is excluded from the candidate scatter. Equal search counts do not imply equal wall time or effective statistical complexity.')
    story.append(PageBreak())
    p(prefix + 'Native physical diagnostics and strategy comparisons', heading)
    roles = ['Interpolation', 'Base', 'Data strategy', 'PDE strategy', 'Coherence strategy']
    table([['Metric', *roles]] + [[m.replace('_', ' '), *[f'{a["means"][a["roles"][role]][m]:.4g}' for role in roles]] for m in METRICS],
          [192, 60, 60, 60, 60, 60])
    p('The derivative composite averages relative temporal-derivative and curvature squared errors on full trajectories. Target PDE/balance rows are numerical reference floors. Lower error is preferable; reducing a trained descriptor alone is not evidence of improved physical reconstruction.')
    effects(['Coherence strategy versus Data strategy', 'Coherence strategy versus PDE strategy', 'PDE strategy versus Data strategy'])
    p('Bootstrap: 10,000 paired IC resamples, seed 20260908, after averaging two draws within IC. Intervals omit checkpoint/strategy-selection uncertainty and source variability. No multiplicity adjustment or new numerical confirmation threshold is applied.')
    story.append(PageBreak())
    p(prefix + 'Optimization controls, combinations and costs', heading)
    effects(['Coherence strategy versus Coherence-rate Data', 'PDE strategy versus PDE-rate Data',
             'ABC versus Best single', 'ABC versus Best proper subset'])
    if 'ABC' not in a['roles']:
        p('ABC is unavailable under this activity pattern; its increment is not evaluated.')
    c = result['costs']
    table([['Recorded work', 'Value'], ['Candidate optimizer updates', c['candidate_updates']],
           ['Candidate phase seconds', f'{c["candidate_phase_seconds"]:.2f}'],
           ['Selected no-op outputs', c['selected_noops']], ['Source Native + Base phase seconds', f'{c["source_phase_seconds"]:.2f}'],
           ['Calibration preparation seconds', f'{c["calibration_preparation"]["seconds"]:.2f}'],
           ['Recorded evaluation/cache invocations', len(c['evaluation_invocations'])]], [340, 152])
    p('First-update memory checks are included in the fixed optimizer budget. Calibration is repeated per learning rate. Timers omit some setup/interruption work and are not allocated GPU-hours; cache reads are labeled separately. Eight denoiser calls per draw means 16 calls per evaluated IC. Measured inference latency is unavailable.')
    p('A uses distribution matching on 64 spatial points; B_SF uses native-grid lag/band spectra; C uses H0 topology on 64 points at 17 time slices, with a hard forward score and straight-through gradients. PDE uses the complete native KS residual with time derivatives from reconstructed trajectories. These objectives differ in information and resolution.')
    p('The source CPU audit found C activity in one of eight batches. Production GPU calibration and zero-gradient counts accompany the report. Activity does not establish usefulness. All 15 metrics and every specified contrast, including frozen controls, remain in the JSON/CSVs. Independent source replication and separately locked fresh confirmation remain required.')
    def footer(canvas, doc):
        canvas.setFont('Helvetica', 7)
        canvas.drawString(60, 22, 'ENGINEERING FIXTURE' if engineering else 'PhyCoFlow | Selected validation evidence; not confirmation')
        canvas.drawRightString(552, 22, str(doc.page))
    SimpleDocTemplate(str(out / 'manuscript.pdf'), pagesize=(612, 792), leftMargin=60, rightMargin=60,
                      topMargin=38, bottomMargin=38).build(story, onFirstPage=footer, onLaterPages=footer)
    (out / 'analysis.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    (out / 'manuscript.md').write_text('\n\n'.join(prose) + '\n')
    with (out / 'candidates.csv').open('w') as handle:
        writer = csv.writer(handle)
        writer.writerow(['candidate', 'strategy', 'arm', 'lr', 'weight', 'guard', *METRICS])
        writer.writerows([[r['id'], r['strategy'], r['arm'], r['lr'], r['weight'], r['mse_guard_passed'],
                          *[r['means'][m] for m in METRICS]] for r in selection['candidates']])
    with (out / 'contrasts.csv').open('w') as handle:
        writer = csv.writer(handle)
        writer.writerow(['contrast', 'metric', 'difference', 'difference_ci95', 'relative_change_percent', 'relative_change_ci95_percent'])
        writer.writerows([[name, metric, v['difference'], json.dumps(v['difference_ci95']), v['relative_change_percent'],
                           json.dumps(v['relative_change_ci95_percent'])] for name, values in a['contrasts'].items() for metric, v in values.items()])
    return {'engineering_only': engineering, 'confirmation_claim': False, 'visual_inspection': 'pending'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if sha(args.plan) != args.plan_sha256:
        raise ValueError('Analysis plan checksum changed')
    plan = json.loads(args.plan.read_text())
    for path, digest in plan['report_files'].items():
        if sha(path) != digest:
            raise ValueError('Report implementation changed')
    result = load_trial(plan)
    receipt = render(result, args.output)
    archive = args.output / 'inputs'
    archive.mkdir()
    for path, digest in result['inputs'].items():
        if Path(path).suffix in ('.json', '.py', '.md', '.cpp'):
            target = archive / (digest + Path(path).suffix)
            shutil.copyfile(path, target)
            if sha(target) != digest:
                raise ValueError('Input changed during archival')
    shutil.copyfile(args.plan, args.output / 'plan.json')
    for name in ('analysis.py', 'collect.py', 'report.py'):
        shutil.copyfile(Path(__file__).with_name(name), args.output / name)
    receipt['artifacts'] = {str(p.relative_to(args.output)): sha(p) for p in args.output.rglob('*') if p.is_file()}
    (args.output / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps({'report': str(args.output), 'candidates': result['candidate_count'], 'rows': result['row_count']}))


if __name__ == '__main__':
    main()
