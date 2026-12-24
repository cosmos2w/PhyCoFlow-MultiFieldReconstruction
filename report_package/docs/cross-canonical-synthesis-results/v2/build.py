"""Compose existing authenticated results; never select or resample outcomes."""
import argparse
import csv
import hashlib
import json
import math
import shutil
from pathlib import Path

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

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / 'docs'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    sources = {
        'kolmogorov': ('kolmogorov-confirmation-results/five-source-v1/confirmation/canonical/paper', '3753f763996543645fa76f16c0930a02643abf706d54206604b9ca383fb74751'),
        'extension': ('canonical-extension-development-results/five-source-v3', '8a7c390840a402673edf9fa3a4de103866d0808ccfb36b697a84a658244ae939'),
        'residual': ('ks-residual-source-results/source142-v1', '9ecf3686ed46c01249591334cf5a698b9db705d3f2d97abb1fd746995c2acc5e'),
    }
    data, inputs = {}, {}
    for name, (folder, digest) in sources.items():
        path = DOCS / folder / 'analysis.json'
        review = DOCS / folder / 'review-receipt.json'
        if sha(path) != digest or json.loads(review.read_text())['analysis_sha256'] != digest:
            raise ValueError('Reviewed analysis changed: ' + name)
        data[name] = json.loads(path.read_text())
        inputs[str(path)] = digest
        inputs[str(review)] = sha(review)
        manuscript = DOCS / folder / 'manuscript.md'
        inputs[str(manuscript)] = sha(manuscript)
    supporting = [
        'cross-canonical-family-gradient-results/v1/manuscript.md',
        'cross-canonical-cost-results/v3/report/manuscript.md',
        'cross-canonical-cost-results/v3/report/review-receipt.json',
        'cross-canonical-cost-results/allocation-v3/README.md',
        'brusselator-filtered-source-preparation-v1/audit-paper-v1/summary.json',
        'brusselator-filtered-source-preparation-v1/audit-review-v1.json',
        'brusselator-filtered-source-preparation-v1/source-import-review-v1.json',
        'cross-canonical-methodology-results/v1/manuscript.md',
        'canonical-extension-data-results/v1/manuscript.md',
        'ks-residual-matched-post-v1/execution-v1/release.json',
        'ks-residual-matched-post-v1/activity-review-v1/review.json',
        'bounded-resume-2026-09-08/gpu-calibration-review-v1/review.json',
        'brusselator-sampler-alignment-v1/execution-v1/submission-plan.json',
    ]
    for name in supporting:
        path = DOCS / name
        inputs[str(path)] = sha(path)
    additions = {
        'ks_matched': ('ks-residual-matched-post-results/source142-v1/analysis.json', '32a42f39e0aa6008abe04e1b1f48332a5058acce934cd7597e85a9df53a65ed7'),
        'br_sampler': ('brusselator-sampler-results/source142-v1/analysis.json', 'ebf5aef0b770e3c18823e79154510747d7c0c352ea2701c322de865097bcee85'),
        'cost': ('cross-canonical-cost-results/v3/analysis.json', 'c39e1c7145d0076fe734afdb072bfd2aae59f392bae1fe87a01a9f48b1aceb06'),
        'allocation': ('cross-canonical-cost-results/allocation-v3/analysis.json', '3ac9c5d9fde57e561a396048c96f319f03ccdd3a1fe8d9264cd886f38b908035'),
    }
    for name, (relative, digest) in additions.items():
        path = DOCS / relative
        if sha(path) != digest:
            raise ValueError('New reviewed input changed: ' + name)
        data[name] = json.loads(path.read_text())
        inputs[str(path)] = digest
    for relative in ('ks-residual-matched-post-results/production-review-v1.json', 'brusselator-sampler-results/production-review-v1.json'):
        path = DOCS / relative
        inputs[str(path)] = sha(path)
        review = json.loads(path.read_text())
        expected = additions['ks_matched' if relative.startswith('ks-') else 'br_sampler'][1]
        if review['analysis_sha256'] != expected:
            raise ValueError('New report review mismatch')
    km, bs = data['ks_matched']['analysis'], data['br_sampler']['analysis']
    new_evidence = {'ks_matched': km, 'br_sampler': bs}
    if any(v['mean_order_passed'] for v in bs['screens'].values()):
        raise ValueError('Brusselator screen interpretation changed')
    k, e, r = data['kolmogorov'], data['extension'], data['residual']['analysis']['means']
    gates = {name: v['passes_ordered_gate'] for name, v in k['decisions']['claims'].items()}
    if gates != {'usefulness': True, 'pde_comparability': True, 'abc_increment': False}:
        raise ValueError('Historical gate interpretation changed')
    checks = [c['effect'] for claim in k['decisions']['claims'].values() for c in claim['checks']]
    effects = []
    for effect in checks:
        effects.append({'case': 'kolmogorov', 'stage': 'locked confirmation', **effect})
    for case, arm, metric in [('ks', 'A+C', 'derivative_composite_error'), ('brusselator', 'B', 'v_gradient_error')]:
        for reference in ('Data', 'PDE'):
            for endpoint in ('normalized_mse', metric):
                effects.append({'case': case, 'stage': 'archived development', **e['effects'][case][arm][reference][endpoint]})
    for v in effects:
        if not math.isclose(v['candidate_mean'] / v['reference_mean'] - 1, v['relative_change'], rel_tol=1e-12, abs_tol=1e-15):
            raise ValueError('Effect arithmetic changed')
        if v['counts']['sources'] != 5 or v['counts']['trajectories'] != (64 if v['case'] == 'kolmogorov' else 32):
            raise ValueError('Cohort contract changed')
    def find(case, reference, metric, candidate=None):
        return next(v for v in effects if v['case'] == case and v['reference'] == reference
                    and v['metric'] == metric and (candidate is None or v['candidate'] == candidate))
    def fmt(v):
        return f"{100*v['relative_change']:+.2f}% [{100*v['low']:+.2f}, {100*v['high']:+.2f}]"
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    fig, axes = plt.subplots(1, 3, figsize=(9, 2.55), layout='constrained')
    for ax, case, metric, title in zip(axes, ('kolmogorov', 'ks', 'brusselator'),
                                     ('vorticity_relative_l2', 'derivative_composite_error', 'v_gradient_error'),
                                     ('Kolmogorov: confirmation', 'KS: archived development', 'Brusselator: archived development')):
        references = ('Data', 'PDE_assisted', 'PDE_static') if case == 'kolmogorov' else ('Data', 'PDE')
        for i, reference in enumerate(references):
            v = find(case, reference, metric, 'B' if case == 'kolmogorov' else None)
            ax.plot([100*v['low'], 100*v['high']], [i, i], color='#287F85', lw=2)
            ax.plot(100*v['relative_change'], i, 'o', color='#287F85')
        ax.axvline(0, color='#999999', lw=.8)
        ax.set_yticks(range(len(references)), [x.replace('_', ' ') for x in references], fontsize=8)
        ax.set_ylim(len(references)-.5, -.5)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel('Physical error change (%)', fontsize=8)
        ax.spines[['top', 'right']].set_visible(False)
        ax.tick_params(axis='x', labelsize=8)
    fig.savefig(out / 'physical_effects.png', dpi=200)
    fig.savefig(out / 'physical_effects.pdf')
    plt.close(fig)
    body = ParagraphStyle('body', fontName='Helvetica', fontSize=9, leading=12, spaceAfter=8)
    heading = ParagraphStyle('heading', parent=body, fontName='Helvetica-Bold', fontSize=14, leading=17, spaceAfter=10)
    cell = ParagraphStyle('cell', parent=body, fontSize=8, leading=10, spaceAfter=0)
    story, markdown = [], []
    def p(text, title=False):
        story.append(Paragraph(text, heading if title else body))
        markdown.append(('## ' if title else '') + text)
    def table(rows, widths):
        t = Table([[Paragraph(str(v), cell) for v in row] for row in rows], colWidths=widths, repeatRows=1)
        t.setStyle(TableStyle([('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#DDEAE9')),
                              ('VALIGN', (0, 0), (-1, -1), 'TOP'),
                              ('TOPPADDING', (0, 0), (-1, -1), 5), ('BOTTOMPADDING', (0, 0), (-1, -1), 5)]))
        story.extend([t, Spacer(1, 8)])
        markdown.append('\n'.join(['| ' + ' | '.join(map(str, row)) + ' |' for row in rows[:1]]
                                  + ['|' + '---|' * len(rows[0])]
                                  + ['| ' + ' | '.join(map(str, row)) + ' |' for row in rows[1:]]))
    p('PhyCoFlow: current evidence across three canonical reconstruction problems', True)
    p('Results-and-discussion integration draft | 8 September 2026 | Existing analyses, no new selection')
    p('Sparse reconstruction can achieve similar MSE while differing in derivatives, integral quantities and unobserved-field structure. PhyCoFlow tests distributional, spectral and topological post-training families against continued data fitting and explicit PDE supervision. The evidence supports a restricted Kolmogorov result. A stronger KS source and a strategy-budget-matched search do not establish a broader coherence advantage; longer-sampler Brusselator alignment fails its source screens.')
    p('On fresh Kolmogorov trajectories, spectral family B reduces native-vorticity error by 2.53% versus Data while passing the locked MSE and integral guardrails. Its PDE comparisons pass endpoint-specific non-inferiority checks; ABC does not pass the required incremental-vorticity checks. In the archived five-source extensions, KS A+C and Brusselator B do not establish physical usefulness over Data. On the separate competitive KS residual source, selected A has higher derivative error than best Data and PDE. These new single-source validation outcomes retain their distinct evidence status.')
    story.append(Image(str(out / 'physical_effects.png'), width=504, height=143))
    markdown.append('![Selected physical contrasts, with separate axes and evidence stages.](physical_effects.png)')
    p('Figure 1. Frozen selected-method physical contrasts. Negative changes favor the candidate. Panels have independent scales and different physical endpoints; neither effect size nor absolute error is pooled across systems. Lines reproduce existing nominal two-sided 95% crossed source/IC bootstrap intervals. KS/Brusselator panels do not carry confirmation verdicts.')
    rows = [['Case / evidence', 'MSE versus Data', 'Physical error versus Data']]
    for case, label, metric in [('kolmogorov', 'Kolmogorov / B', 'vorticity_relative_l2'), ('ks', 'KS / A+C', 'derivative_composite_error'), ('brusselator', 'Brusselator / B', 'v_gradient_error')]:
        rows.append([label, fmt(find(case, 'Data', 'normalized_mse')), fmt(find(case, 'Data', metric))])
    table(rows, [140, 182, 182])
    p('Kolmogorov uses five sources and 64 fresh ICs; each extension uses five sources and 32 held-out development ICs. Shared ICs across sources are crossed repetitions, not 320 or 160 independent trajectories. Method selection involved earlier source models. Five-source percentile intervals have limited model-seed precision.')
    story.append(PageBreak())
    p('What the comparisons establish', True)
    p('The Kolmogorov confirmation retains its original ordered gates: usefulness passed; PDE comparability passed; ABC increment did not pass. The primary tolerances are 5% for MSE, 10% for PDE-vorticity comparison, and 10% for the integral guardrails. These engineering tolerances belong to that historical lock and are not new thresholds for KS or Brusselator.')
    table([['Material Kolmogorov result', 'Change [95% interval]'],
           ['B versus Data: enstrophy error', fmt(find('kolmogorov', 'Data', 'enstrophy_relative_error'))],
           ['ABC versus B: native vorticity', fmt(find('kolmogorov', 'B', 'vorticity_relative_l2', 'ABC'))],
           ['ABC versus AB: native vorticity', fmt(find('kolmogorov', 'AB', 'vorticity_relative_l2', 'ABC'))]], [305, 199])
    p('B has higher enstrophy error than Data while remaining within its guardrail. PDE controls lower vorticity error more than B but raise several integral errors. Non-inferiority on named endpoints therefore establishes neither equality nor universal PDE superiority. ABC improves some integral quantities without meeting the required vorticity increment over B and AB. Selected A/C/AC no-ops remain in the full confirmation report.')
    p('In the archived extension, source 142 selected a weight for each arm using validation; weights and representative roles were frozen for sources 143–146 before development-test access. Seven coherence groups with three weights provide 21 opportunities against three PDE candidates. This per-arm search cannot establish comparability to an equally tuned PDE strategy. Its unfavorable results remain informative under the recorded design.')
    p('KS A+C physical error is ' + fmt(find('ks', 'PDE', 'derivative_composite_error')) + ' versus archived PDE. Brusselator B physical error is ' + fmt(find('brusselator', 'PDE', 'v_gradient_error')) + ' versus PDE. Neither extension establishes selected-method physical usefulness over Data. The broad Brusselator interval retains substantial source variability; no adverse source is removed.')
    p('Observation-preserving smoothing sharply improves native physical errors in both archived extensions, and KS Fourier/cubic interpolation is a strong observation-only control. Common-band evaluations probe frequency sensitivity; they cannot replace the native primary endpoint. These controls preclude attributing every derivative gain to a uniquely physical effect of coherence training.')
    p('No cross-system average is reported: Kolmogorov vorticity relative L2, KS temporal-derivative/curvature relative squared error, and unobserved Brusselator v-gradient error measure different reconstruction properties. Full native diagnostics and unfavorable trade-offs remain in the source reports.')
    story.append(PageBreak())
    p('Source strength, objective information and mechanisms', True)
    mse_ratio = r['Base']['normalized_mse'] / r['Interpolation']['normalized_mse']
    phy_ratio = r['Base']['derivative_composite_error'] / r['Interpolation']['derivative_composite_error']
    p(f'The new KS residual source learns corrections to the observation-only Fourier/cubic interpolant and restores exact sensors. Its single-source validation MSE/interpolation ratio is {mse_ratio:.6f}; the derivative-composite ratio is {phy_ratio:.6f}. Native and Base complete 8,000 and 1,500 updates respectively. These results pass the existing two-endpoint 1.05 competitiveness screen; validation-selected source performance is not evidence that subsequent coherence training helps.')
    table([['KS validation metric', 'Interpolation', 'Residual Base'],
           *[[m.replace('_', ' '), f'{r["Interpolation"][m]:.6g}', f'{r["Base"][m]:.6g}'] for m in
             ('normalized_mse', 'derivative_composite_error', 'mean_field_error', 'pde_residual_mse', 'target_pde_residual_mse')]], [270, 117, 117])
    p('Mean-field error remains higher than interpolation, and reconstructed PDE residual remains above the target discretization floor. The old source-142 Base/interpolation MSE ratio of 13.11 and the residual-source ratios refer to validation; they must not be presented as five-source means or fresh-test source replication.')
    table([['Information / family', 'Contract that must remain explicit'],
           ['A: distributions', 'Paired dense training references; KS spatial projection to 64 points, Brusselator to 32 by 32.'],
           ['B: spectra', 'Relational cross-field B for multifield cases; separately defined single-field B_SF for KS. No relabeling of cross-field B as applicable to KS.'],
           ['C: topology', 'KS spatial H0 at 17 time slices; Brusselator periodic H0/H1. Hard forward scores use straight-through gradients.'],
           ['PDE', 'KS time derivatives come from reconstructed trajectories. Assisted Kolmogorov/Brusselator controls use privileged paired temporal information.'],
           ['Independent physics', 'Native derivatives, integral/balance diagnostics and localization remain necessary beyond trained descriptor or residual reduction.']], [132, 372])
    p('The completed three-case gradient audit samples three fixed training batches on each original source-142 Base. Equal RMS scaling leaves directional disagreement; these local cosines neither demonstrate optimization damage nor explain held-out effects causally. KS residual calibration uses eight training batches: C is nonzero in one CPU batch and two production-GPU batches, satisfying the predeclared aggregate activity rule in each execution. All seven production families are active in aggregate. This activity check is not a confirmation or causal performance study.')
    p('Direct joint training averages calibrated enabled families. The separately labeled specialist adaptation changes the training path and adds teacher acquisition; mixed or negative specialist findings remain in its development report. Neither local gradient agreement nor equal student update counts establish a combination advantage.')
    story.append(PageBreak())
    p('Competitive KS source: completed matched search', True)
    p('All 49 candidates completed 300 updates each: seven coherence families times three weights, 21 PDE rate/weight candidates, and seven exact-rate Data controls. Every candidate had seven checkpoint opportunities including step zero. Coherence and PDE have equal strategy-level candidate counts, but search different axes: coherence varies family and weight at learning rate 2e-5; PDE varies seven rates and three weights. The comparison establishes behavior on these fixed grids, not exhaustive or axis-identical tuning.')
    p('Selection minimizes the native derivative composite under the predeclared 5% MSE safeguard against the common rate-2e-5 Data anchor, with recorded tie-breaks and all-fail fallback. Best Data and PDE use learning rate 1.6e-4, the upper tested boundary; PDE and A use weight 1. Selected A also supplies the best-single and best-proper-subset roles. The fixed grid is retained without outcome-driven expansion.')
    def km_fmt(label, metric):
        v = km['contrasts'][label][metric]
        lo, hi = v['relative_change_ci95_percent']
        return f"{v['relative_change_percent']:+.2f}% [{lo:+.2f}, {hi:+.2f}]"
    ks_comparisons = [
        ('A versus best Data', 'Coherence strategy versus Data strategy'),
        ('A versus same-rate Data', 'Coherence strategy versus Coherence-rate Data'),
        ('A versus selected PDE', 'Coherence strategy versus PDE strategy'),
        ('PDE versus best Data', 'PDE strategy versus Data strategy'),
        ('ABC versus A', 'ABC versus Best single'),
    ]
    table([['Residual KS comparison', 'MSE change [95% interval]', 'Derivative change [95% interval]'],
           *[[label, km_fmt(key, 'normalized_mse'), km_fmt(key, 'derivative_composite_error')] for label, key in ks_comparisons]], [150, 177, 177])
    fig, ax = plt.subplots(figsize=(7, 2.2), layout='constrained')
    for i, (label, key) in enumerate(ks_comparisons):
        v = km['contrasts'][key]['derivative_composite_error']
        ax.plot(v['relative_change_ci95_percent'], [i, i], color='#287F85', lw=2)
        ax.plot(v['relative_change_percent'], i, 'o', color='#287F85')
    ax.set_yticks(range(5), [v[0] for v in ks_comparisons], fontsize=8)
    ax.invert_yaxis()
    ax.axvline(0, color='#999999', lw=.8)
    ax.set_xlabel('KS derivative-composite error change (%)', fontsize=9)
    ax.spines[['top', 'right']].set_visible(False)
    fig.savefig(out / 'ks_matched_effects.png', dpi=200)
    fig.savefig(out / 'ks_matched_effects.pdf')
    plt.close(fig)
    story.append(Image(str(out / 'ks_matched_effects.png'), width=504, height=158.4))
    markdown.append('![KS matched-search derivative contrasts.](ks_matched_effects.png)')
    p('Figure 2. Existing nominal paired-IC 95% intervals on the same 32 validation ICs used for selection, with two draws per IC. They omit source-seed and selection uncertainty and have no multiplicity adjustment. Negative changes favor the candidate. No fresh confirmation or new numerical margin is implied.')
    p('A improves the derivative composite by less than 1% against same-rate Data but is worse than best Data and selected PDE. ABC is worse than A, so neither broader usefulness nor an ABC increment is established. PDE improves MSE and derivatives versus Data while worsening energy, production, dissipation and spectrum relative errors. The full 15-metric report retains those trade-offs and the one selected no-op that still spent 300 updates.')
    story.append(PageBreak())
    p('Brusselator: failed alignment screens and source preparation', True)
    p('The three completed alignment arms share the archived source-142 Base. Align32 and Align8_updates each spent 1,500 updates; Align8_calls spent 5,500. The first and last spend 49,500 training batch forward calls, compared with 13,500 for the short eight-step arm. These counts include native-loss forwards but omit backward and validation work. The long arm selected update 3,250 after its full budget, with 23 checkpoint opportunities versus seven for each short arm.')
    br_labels = ['Frozen32', 'Align32', 'Align8_updates', 'Align8_calls', 'Align8_calls+Smoothing32', 'ArchivedData+Smoothing32']
    table([['Brusselator validation output', 'MSE', 'Native v-gradient error'],
           *[[name, f"{bs['means'][name]['normalized_mse']:.6f}", f"{bs['means'][name]['v_gradient_error']:.6f}"] for name in br_labels]], [270, 117, 117])
    table([['Predeclared raw Align32 screen', 'Result'],
           ['Alignment mechanism', 'Failed: native v-gradient error exceeds Frozen32.'],
           ['Training-call advantage', 'Failed: MSE exceeds Align8_calls.'],
           ['Competitive raw source', 'Failed: native v-gradient error exceeds archived Data + smoothing.']], [220, 284])
    p('Align32 has 14.48% higher MSE than Align8_calls and 2.3624 times the archived smoothed control\'s v-gradient error. Its MSE difference versus Frozen32 has a nominal paired-IC 95% interval spanning zero. All three screens remain failed; favorable filtered outputs do not replace the prespecified raw source or retroactively pass its screen. The 32-IC, three-frame, two-draw evaluation is single-source development evidence.')
    p('The resulting source-design review proposes a separately identified eight-step endpoint with differentiable periodic filtering to a 32-by-32 grid and back, followed by exact observed-u restoration. This proposal is motivated post hoc by the sensitivity results. It preserves all source acquisition costs and does not demonstrate identification of the unobserved v field; conditioning still contains only sparse u observations.')
    p('Engineering checks establish native-grid forward behavior, differentiability and sensor restoration. A fixed paired raw/filtered CPU gradient audit completed three four-sample training batches per variant with unchanged source weights. A/B/C/PDE remain active through filtering. Filtered ABC has MSE-gradient cosines +0.4158 to +0.4935 and PDE-gradient cosines of both signs; local conflicts persist. This does not establish a performance benefit.')
    p('An authenticated zero-update import of the completed Align8_calls weights passed an exact production training-sample forward comparison against the filtered endpoint. It retains the 5,500 updates spent and the selected step 3,250. Independent-source validation, matched Data/PDE/coherence post-training and fresh confirmation remain required. This preparation does not promote a source or add a new training phase.')
    story.append(PageBreak())
    p('Costs, reproducibility and the remaining scientific tests', True)
    p('The completed phase ledger covers 674 declared phases and 42.117 recorded phase-hours, including the 49 KS candidates and three Brusselator alignment phases. Its 62 selected no-op outputs still consumed 14,300 updates and 2.858 phase-hours. Sixteen distinct additional specialist teachers cost 1,863.0 recorded seconds; their acquisition is already included in direct post-training and must not be counted twice. Timers omit several preparation, evaluation and interruption costs.')
    p('The four named completed allocations total 27.285278 H100-hours, including idle time and all work inside those jobs. This allocation measure overlaps the phase ledger; adding the two would manufacture a campaign total. Eight-step inference requires 16 denoiser calls per KS IC or 48 per three-frame Kolmogorov/Brusselator IC with two draws. A 32-step Brusselator comparison requires 192 calls. Calls are not measured hardware latency.')
    table([['Remaining test', 'Prepared work and required evidence'],
           ['KS independent replication', 'Freeze the selected source-142 recipes and replicate the negative/mixed matched-search outcomes on independent residual-source seeds; preserve full physical diagnostics.'],
           ['Brusselator filtered source', 'Define an independent-source development protocol for the fixed filtered endpoint, retain raw and strong smoothed controls, then run matched post-training if justified.'],
           ['Independent replication', 'Replicate selected recipes across independent new-source seeds without outcome-driven changes to weights or endpoints.'],
           ['Fresh confirmation', 'Freeze methods, fresh cohorts, endpoints and separately approved numerical margins before opening outcomes. Earlier confirmation ICs are already observed.'],
           ['Complete cost/claim audit', 'Measure missing operations and matched inference latency on authorized hardware; integrate production outcomes and verify every final claim.']], [137, 367])
    p('Both approved bounded GPU trials completed successfully and have no live worker. Further independent-source work requires its own concrete execution protocol within the resource authorization. This draft changes neither experiment budgets nor confirmation margins. Forecasting, kl_only and unknown-PDE application experiments remain deferred. The full cross-canonical research goal is unfinished.')
    p('Evidence provenance and integration scope', True)
    p('This draft composes authenticated existing analyses and reviewed reports. The original 24 effects are preserved. New exports retain all 150 KS matched-search contrasts, 220 Brusselator sampler comparisons, their means and the existing selection/screen records. Existing intervals and ordered decisions are copied without resampling or reselection. Analysis digests, supporting reports and extracted records are archived with hashes. Raw model execution, numerical solvers and bootstrap draws were not repeated here.')
    p('Source reports: Kolmogorov canonical confirmation (five-source-v1); archived extensions (five-source-v3); KS residual source and matched search (source142-v1); Brusselator sampler (source142-v1/source142-paper-v1); original and filtered-source gradient audits; cost ledger (v3) and allocation-v3; methodology and numerical dataset reports (v1). These retain all metrics, example-selection rules, resolution checks and historical limitations. This is a results/discussion integration draft, not a completed literature introduction or a new confirmation report.')
    def footer(canvas, doc):
        canvas.setFont('Helvetica', 7)
        canvas.drawString(54, 23, 'PhyCoFlow | Evidence integration draft | Overall research goal unfinished')
        canvas.drawRightString(558, 23, str(doc.page))
    SimpleDocTemplate(str(out / 'manuscript.pdf'), pagesize=(612, 792), leftMargin=54,
                      rightMargin=54, topMargin=38, bottomMargin=38).build(story, onFirstPage=footer, onLaterPages=footer)
    (out / 'manuscript.md').write_text('\n\n'.join(markdown) + '\n')
    (out / 'effects.json').write_text(json.dumps(effects, indent=2) + '\n')
    (out / 'new-evidence.json').write_text(json.dumps(new_evidence, indent=2) + '\n')
    with (out / 'effects.csv').open('w') as handle:
        writer = csv.DictWriter(handle, fieldnames=['case', 'stage', 'candidate', 'reference', 'metric', 'relative_change', 'low', 'high'], extrasaction='ignore')
        writer.writeheader()
        writer.writerows(effects)
    archive = out / 'inputs'
    archive.mkdir()
    for path, digest in inputs.items():
        if sha(path) != digest:
            raise ValueError('Input changed during report generation')
        shutil.copyfile(path, archive / (digest + Path(path).suffix))
    shutil.copyfile(__file__, out / 'build.py')
    receipt = {'inputs': inputs, 'effect_records': len(effects), 'ordered_gates': gates,
               'residual_validation_ratios': {'mse': mse_ratio, 'derivative_composite': phy_ratio},
               'new_selection': False, 'new_confirmation': False, 'visual_review': 'pending',
               'artifacts': {str(p.relative_to(out)): sha(p) for p in out.rglob('*') if p.is_file()}}
    (out / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps({'output': str(out), 'effects': len(effects), 'inputs': len(inputs)}))


if __name__ == '__main__':
    main()
