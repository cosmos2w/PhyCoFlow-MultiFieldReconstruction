"""Render reviewed sampler arithmetic as a PDF; preserve the original analysis."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

from analysis import ARMS, NATIVE


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def render(payload, output, *, engineering=False):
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

    output.mkdir(parents=True, exist_ok=False)
    a = payload['analysis']
    arms = [name for name in ARMS if name != 'Frozen8_replay']
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.7), sharey=True, layout='constrained')
    for ax, metric, title in zip(axes, ('normalized_mse', 'v_gradient_error'), ('Normalized MSE', 'Native v-gradient error')):
        ax.barh(arms, [a['means'][name][metric] for name in arms], color=['#1B7A80' if name == 'Align32' else '#9DAEB6' for name in arms])
        ax.set_xlabel(title, fontsize=9)
        ax.tick_params(labelsize=8)
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].invert_yaxis()
    fig.savefig(output / 'native_endpoints.png', dpi=200)
    fig.savefig(output / 'native_endpoints.pdf')
    plt.close(fig)
    body = ParagraphStyle('body', fontName='Helvetica', fontSize=8.5, leading=11, spaceAfter=7)
    heading = ParagraphStyle('heading', parent=body, fontName='Helvetica-Bold', fontSize=15, leading=18, spaceAfter=10)
    cell = ParagraphStyle('cell', parent=body, fontSize=7, leading=9, spaceAfter=0)
    story = []
    prefix = 'ENGINEERING FIXTURE — NOT SCIENTIFIC RESULTS. ' if engineering else ''
    def p(text, title=False):
        story.append(Paragraph(text, heading if title else body))
    def table(rows, widths):
        t = Table([[Paragraph(str(v), cell) for v in row] for row in rows], colWidths=widths, repeatRows=1)
        t.setStyle(TableStyle([('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#DDEAE9')),
                              ('VALIGN', (0, 0), (-1, -1), 'TOP'),
                              ('TOPPADDING', (0, 0), (-1, -1), 4), ('BOTTOMPADDING', (0, 0), (-1, -1), 4)]))
        story.extend([t, Spacer(1, 7)])
    p(prefix + 'Brusselator: sampler alignment and matched controls', True)
    p('Single-source validation comparison: 32 ICs, three frames and two draws. Align32 spends 1,500 updates at 32 denoising steps; Align8_updates spends 1,500 at eight steps; Align8_calls spends 5,500 at eight steps. All complete before analysis. These are source-development results, not fresh confirmation or evidence of coherence/PDE post-training benefit.')
    story.append(Image(str(output / 'native_endpoints.png'), width=504, height=207))
    p('Figure 1. Native endpoint means for every distinct planned reconstruction. The duplicate Frozen8 replay is verified exactly and omitted from the figure. Smoothing results remain separate from the raw Align32 candidate used in every screen.')
    rows = [['Predeclared screen', 'Mean order', 'Advantage uncertain']]
    for name, value in a['screens'].items():
        rows.append([name.replace('_', ' '), 'pass' if value['mean_order_passed'] else 'fail',
                     'yes' if value['apparent_advantage_uncertain'] else 'no'])
    table(rows, [300, 85, 119])
    p('Alignment requires strictly lower native v-gradient error and no higher MSE than both Frozen32 and Align8_updates. Training-call advantage applies that ordering separately against Align8_calls. Competitive raw source requires no higher MSE or native v-gradient error than archived Data+Smoothing32. The screens cannot substitute for one another.')
    p('The uncertainty flag applies to passed mean orderings whose endpoint intervals include zero. A “no” flag on a failed screen is not evidence of an advantage. Intervals condition on one source and omit checkpoint-selection and independent-source uncertainty. Passing a screen does not automatically promote a source.')
    story.append(PageBreak())
    p(prefix + 'Native physical reconstruction and uncertainty', True)
    roles = ['Frozen32', 'Align32', 'Align8_updates', 'Align8_calls', 'ArchivedData+Smoothing32']
    table([['Metric', 'Frozen32', 'Align32', '8 / updates', '8 / calls', 'Archived smooth']] +
          [[m.replace('_', ' '), *[f'{a["means"][role][m]:.4g}' for role in roles]] for m in NATIVE], [189, 63, 63, 63, 63, 63])
    rows = [['Raw Align32 versus', 'Endpoint', 'Difference [95% interval]', 'Ratio']]
    for ref, metrics in a['comparisons'].items():
        for metric, label in [('normalized_mse', 'MSE'), ('v_gradient_error', 'v-gradient')]:
            v = metrics[metric]
            rows.append([ref, label, f'{v["difference"]:+.4g} [{v["difference_ci95"][0]:+.4g}, {v["difference_ci95"][1]:+.4g}]',
                         'undefined' if v['ratio'] is None else f'{v["ratio"]:.4g}'])
    table(rows, [170, 65, 207, 62])
    p('Intervals use 10,000 paired IC resamples, seed 20260908, after averaging the six frame/draw measurements within each IC. Lower error is preferable; zero reference means produce undefined ratios. Paired PDE diagnostics use privileged temporal labels and retain target discretization floors. Descriptor/residual reduction alone does not establish physical usefulness.')
    story.append(PageBreak())
    p(prefix + 'Frequency sensitivity, costs and interpretation', True)
    metrics = ['common64_v_gradient_error', 'common128_v_gradient_error',
               'common64_paired_pde_residual_mse', 'common128_paired_pde_residual_mse',
               'tail64_power_fraction', 'target_tail64_power_fraction',
               'tail128_power_fraction', 'target_tail128_power_fraction']
    table([['Metric', 'Frozen32', 'Align32', '8 / updates', '8 / calls', 'Archived smooth']] +
          [[m.replace('_', ' '), *[f'{a["means"][role][m]:.4g}' for role in roles]] for m in metrics], [189, 63, 63, 63, 63, 63])
    p('Common-band metrics compare projected reconstruction and reference on the same spatial support. They cannot replace failed native endpoints; nonlinear closure can leave a nonzero reference residual after projection. All 55 native/common-band/tail metrics and every specified interval remain in the original numerical archive.')
    rows = [['Arm', 'Spent / selected', 'No-op', 'Train seconds', 'Train calls', 'Calls / IC']]
    for name, value in payload['costs'].items():
        rows.append([name, f'{value["spent_updates"]} / {value["selected_step"]}', str(value['noop']),
                     f'{value["recorded_training_seconds"]:.2f}', value['training_batch_forward_calls'],
                     value['denoiser_calls_per_IC_two_draws_three_frames']])
    table(rows, [130, 95, 50, 85, 75, 69])
    p('The training-call match counts denoiser forwards, including one native-loss call per update. It does not match backward work, elapsed time, optimizer updates or validation opportunities: Align8_calls has 23 MSE-selection checkpoints versus seven in each shorter arm. Pilot updates count toward the stated budgets. Saved invocation events retain separate pilot and failure costs; the last invocation time is not total campaign time.')
    p('Archived Data+Smoothing32 includes its distinct earlier 300-update adaptation. Smoothing adds filtering work; denoiser-call counts are not measured inference latency. Phase timers omit some setup, evaluation and interrupted work and must not be added to overlapping allocated GPU-hours. No-op outputs still incur their recorded training costs.')
    p('Sensor restoration follows the model contract and engineering checks; these saved evaluations lack a separately measured observation-error column. Independent-source replication, any new-source gradient audit, matched post-training and separately locked confirmation remain later work. This report changes no method, numerical margin or resource authorization.')
    p('Provenance: the original report analysis and its independent numerical verification are copied with hashes. This PDF is a presentation layer; it does not recompute decisions or select a different source. The original report retains raw-input mappings, protocol/checkpoint identities and all metric exports.')
    def footer(canvas, doc):
        canvas.setFont('Helvetica', 7)
        canvas.drawString(54, 23, 'ENGINEERING FIXTURE' if engineering else 'PhyCoFlow | Single-source validation; not confirmation')
        canvas.drawRightString(558, 23, str(doc.page))
    SimpleDocTemplate(str(output / 'manuscript.pdf'), pagesize=(612, 792), leftMargin=54, rightMargin=54,
                      topMargin=38, bottomMargin=38).build(story, onFirstPage=footer, onLaterPages=footer)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path)
    parser.add_argument('--analysis-sha256')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--engineering', action='store_true')
    args = parser.parse_args()
    if args.engineering:
        from analysis import analyze
        from test_analysis import fixture
        records, expected = fixture()
        payload = {'analysis': analyze(records, expected), 'costs': {}}
        for name, steps, calls, nfe in [('Align32', 1500, 49500, 192), ('Align8_updates', 1500, 13500, 48), ('Align8_calls', 5500, 49500, 48)]:
            payload['costs'][name] = {'spent_updates': steps, 'selected_step': steps, 'noop': False,
                                    'recorded_training_seconds': 100., 'training_batch_forward_calls': calls,
                                    'denoiser_calls_per_IC_two_draws_three_frames': nfe}
    else:
        if args.source is None or args.analysis_sha256 is None:
            parser.error('Production requires source and analysis checksum')
        if sha(args.source / 'analysis.json') != args.analysis_sha256:
            raise ValueError('Source analysis changed')
        verification = json.loads((args.source / 'independent-verification.json').read_text())
        if verification['analysis_sha256'] != args.analysis_sha256 or any(
            verification[k] != v for k, v in [('means', 550), ('contrasts_and_intervals', 220), ('screens', 3)]
        ):
            raise ValueError('Complete independent numerical verification required')
        payload = json.loads((args.source / 'analysis.json').read_text())
    render(payload, args.output, engineering=args.engineering)
    if not args.engineering:
        for name in ('analysis.json', 'independent-verification.json', 'metrics.csv', 'plan.json'):
            shutil.copyfile(args.source / name, args.output / name)
        if sha(args.output / 'analysis.json') != args.analysis_sha256:
            raise ValueError('Analysis changed during copy')
    shutil.copyfile(__file__, args.output / 'presentation.py')
    receipt = {'engineering_only': args.engineering, 'new_confirmation': False, 'visual_review': 'pending',
               'source': None if args.source is None else str(args.source),
               'artifacts': {p.name: sha(p) for p in args.output.iterdir() if p.is_file()}}
    (args.output / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps({'output': str(args.output), 'engineering_only': args.engineering}))


if __name__ == '__main__':
    main()
