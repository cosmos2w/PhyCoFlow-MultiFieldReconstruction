#!/usr/bin/env python3
"""Render Round 12 from completed saved assessments; never run inference.

`draft` creates a coordinator-editable input manifest in DATA2. `render`
requires completed own-SOURCE assessments and explicit final decisions and
writes a raw report under the campaign's reports directory. `smoke` renders
known historical R11 evidence in campaign cache and is not a Round 12 result.
All input file references have the form {"path": ..., "sha256": ...}.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from textwrap import fill

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT)]
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import yaml

from scripts.analysis import car_round9_learning_readout as histories
from scripts.analysis import report_car_round8 as grids
from scripts.analysis import report_car_round9 as pdf_export
from scripts.analysis import report_car_round10 as legacy
from scripts.analysis import report_car_round11 as old_report
from scripts.analysis.car_round8_cached_summary import checked_ref, ref
from scripts.posttraining.assess_car_round2_checkpoints import matched_rows
from scripts.posttraining.assess_car_round12 import common_spec, read_row

MEMBERS = {'ffm': 4, 'senseiver': 1}
TERMS = ('attraction', 'separation', 'score')
TERM_NAMES = ('Attraction', 'Positive separation', 'Fair score')
COLORS = ('#1f5a96', '#d97b24', '#377d62', '#9b5289')
FAMILIES = (('state', 'State'), ('scale_complete_expanded', 'Complete expanded Scale'), ('shape', 'PH'))
COST_MEASURES = ('Occupied GPU-hours including failures', 'Assessment GPU generation',
                 'CPU score work and wall', 'Final CPU queue tail',
                 'Peak allocated and reserved memory', 'Device and qualification failures')


def load(path):
    return json.loads(Path(path).read_text())


def bound(value):
    return load(checked_ref(value))


def copy_implementation_checks(value, evidence):
    if not value:
        return None
    contents = checked_ref(value).read_bytes()
    digest = hashlib.sha256(contents).hexdigest()
    if digest != value['sha256']:
        raise ValueError('implementation note changed while being copied')
    (evidence / 'Implementation_and_Checks.md').write_bytes(contents)
    return {'source': value, 'relative_path': 'evidence/Implementation_and_Checks.md', 'sha256': digest}


def num(value):
    if value is None or isinstance(value, bool):
        return 'unavailable'
    try:
        number = float(value)
    except (ValueError, TypeError):
        return 'unavailable'
    return f'{number:.5g}' if math.isfinite(number) else 'unavailable'


def interval(value, i=None):
    if value is None:
        return 'unavailable'
    values = np.asarray(value, dtype=float)
    if i is not None:
        values = values[:, i]
    if values.shape != (2,) or not np.isfinite(values).all():
        return 'unavailable'
    return f'[{num(values[0])}, {num(values[1])}]'


def text_value(value):
    return str(value).replace('|', r'\|').replace('\n', ' ').strip()


def table(headers, rows):
    lines = ['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---'] * len(headers)) + ' |']
    lines.extend('| ' + ' | '.join(text_value(x) for x in row) + ' |' for row in rows)
    return '\n'.join(lines) + '\n\n'


def campaign_path(path):
    campaign = Path(path).resolve(strict=True)
    root = Path('/data2/wanglz/PhyCoFlow-MultiFieldReconstruction').resolve(strict=True)
    if not campaign.is_relative_to(root) or campaign.name != 'round_12':
        raise ValueError('Round 12 campaign must be under the existing DATA2 project root')
    return campaign


def draft(args):
    campaign = campaign_path(args.campaign)
    output = args.output.resolve()
    if not output.is_relative_to(campaign / 'reports'):
        raise ValueError('draft input must be inside campaign reports')
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        'schema': 'car_round12_report_inputs_v1', 'status': 'draft', 'campaign': str(campaign),
        'decisions': {'summary': 'REQUIRED measured outcome and disposition.',
            'ffm': {'decision': 'undecided', 'selected_epoch': None, 'selected_checkpoint': None,
                    'terminal_epoch': None, 'reason': 'REQUIRED measured gain and costs.'},
            'senseiver': {'decision': 'undecided', 'selected_epoch': None, 'selected_checkpoint': None,
                          'terminal_epoch': None, 'reason': 'REQUIRED measured gain and costs.'},
            'engineering': 'REQUIRED per-lane executor choices, qualifications and rejected attempts.'},
        'lanes': [{'model': model, 'name': 'REQUIRED descriptive name',
            'training_result': None, 'history_epoch': None, 'figure_selection': None,
            'validation': [{'assessment': None, 'position': None}],
            'train_diagnostic': None, 'accepted1500_comparison': None,
            'prior_decision': None} for model in MEMBERS],
        'costs': [{'measure': measure, 'value': None, 'explanation': 'REQUIRED scope, evidence or reason unavailable.'}
                  for measure in COST_MEASURES],
        'implementation_checks': None,
        'limitations': ['VALIDATION was used for development and selection; no new TEST assessment was performed.'],
        'notes': {
            'references': 'All input file references are {path, sha256}; training_result must contain run_dir and be completed.',
            'validation': 'For each actual assessed age provide assessment.json and position.json references. A Senseiver terminal at 2000 includes ages 500, 1000 and 2000; age 100 is optional. Both lanes use the same FFM-derived observer but each has its own SOURCE.',
            'training': 'history_epoch is the actual training terminal; selected_epoch may instead be an assessed earlier checkpoint, SOURCE (0) or retained FFM epoch 1500.',
            'selection': 'figure_selection is the frozen SOURCE-only receipt for this model and panel.',
            'comparison': 'FFM must include the cached comparison_to_accepted1500.json; each lane must include its matched terminal TRAIN800 diagnostic.',
            'prior_decision': 'For Senseiver continuation beyond 500, provide the hash-bound original epoch-500 acceptance receipt.',
            'implementation_checks': 'Optional hash-bound English Markdown note; copied into evidence and linked by the report.',
            'qualification_cost': 'Include rejected qualification attempts and their occupied GPU time in the existing cost rows; explicitly label any unknown cost.',
            'final': 'Only the coordinator changes status to final after assessing all required measurements and setting the decisions.'}}
    with output.open('x') as f:
        json.dump(manifest, f, indent=2, allow_nan=False)
        f.write('\n')
    print(output)


def saved_executor(training):
    config = yaml.safe_load(checked_ref(training['saved_config']).read_text())
    name = config['optimization']['multitask']['coherence_aggregation']['family_vjp']
    if not isinstance(name, str) or not name.strip():
        raise ValueError('saved training configuration must identify its family VJP executor')
    return name


def validate_manifest(manifest, campaign):
    if (manifest.get('schema') != 'car_round12_report_inputs_v1' or manifest.get('status') != 'final'
            or Path(manifest.get('campaign', '')).resolve(strict=True) != campaign):
        raise ValueError('coordinator final manifest for this campaign is required')
    if manifest.get('implementation_checks'):
        checked_ref(manifest['implementation_checks'])
    decisions = manifest.get('decisions', {})
    if not isinstance(decisions.get('summary'), str) or not decisions['summary'].strip() or 'REQUIRED' in decisions['summary']:
        raise ValueError('measured overall decision is required')
    if not isinstance(decisions.get('engineering'), str) or not decisions['engineering'].strip() or 'REQUIRED' in decisions['engineering']:
        raise ValueError('engineering disposition is required')
    lanes = manifest.get('lanes', [])
    if len(lanes) != 2 or {x.get('model') for x in lanes} != set(MEMBERS):
        raise ValueError('exactly one FFM and one Senseiver lane required')
    resolved = []
    for lane in lanes:
        model = lane['model']
        decision = decisions.get(model, {})
        if (not isinstance(lane.get('name'), str) or not lane['name'].strip() or 'REQUIRED' in lane['name']
                or not decision.get('decision') or decision['decision'] == 'undecided'
                or not decision.get('reason') or 'REQUIRED' in decision['reason']
                or not isinstance(decision.get('terminal_epoch'), int)
                or not isinstance(decision.get('selected_epoch'), int)):
            raise ValueError(f'{model}: descriptive name and explicit decisions required')
        checked_ref(decision['selected_checkpoint'])
        training = bound(lane['training_result'])
        epoch = lane.get('history_epoch')
        if (training.get('status') != 'completed' or not training.get('run_dir')
                or training.get('lane') != model or training.get('test_locked') is not True
                or training.get('reporting_epoch') != epoch or epoch != decision['terminal_epoch']):
            raise ValueError(f'{model}: completed terminal training result and matching history age required')
        executor = saved_executor(training)
        history = histories.training_history({'training': training, 'epoch': epoch})
        selection = bound(lane['figure_selection'])
        if (selection.get('schema') != 'car_round12_source_figure_selection_v1'
                or selection.get('model') != model or selection.get('split') != 'validation'
                or selection.get('test_locked') is not True):
            raise ValueError(f'{model}: frozen SOURCE-only figure selection required')
        endpoints = []
        for entry in lane.get('validation', []):
            assessment = bound(entry['assessment'])
            position = bound(entry['position'])
            if (assessment.get('schema') != 'car_round12_matched_assessment_v1'
                    or assessment.get('status') != 'completed' or assessment.get('model') != model
                    or assessment.get('members') != MEMBERS[model] or assessment.get('split') != 'validation'
                    or assessment.get('test_locked') is not True or len(assessment.get('sample_ids', [])) != 100
                    or len(set(assessment['sample_ids'])) != 100 or assessment.get('additional_inference') is not False
                    or position.get('schema') != 'car_round12_position_v1' or position.get('status') != 'completed'
                    or position.get('assessment') != entry['assessment'] or position.get('sample_ids') != assessment['sample_ids']
                    or position.get('model') != model or position.get('test_locked') is not True):
                raise ValueError(f'{model}: completed matched VALIDATION assessment and position required')
            if (selection['source_checkpoint'] != assessment['source_checkpoint']
                    or selection['source_banks'] != assessment['source_banks']):
                raise ValueError(f'{model}: SOURCE-only selection identity differs')
            baseline = bound(assessment['source_baseline'])
            if (baseline.get('status') != 'completed' or baseline.get('model') != model
                    or baseline.get('source_checkpoint') != assessment['source_checkpoint']
                    or baseline.get('sample_ids') != assessment['sample_ids']
                    or baseline.get('banks') != assessment['source_banks']):
                raise ValueError(f'{model}: matched own-SOURCE baseline differs')
            if len(assessment['field_order']) != len(assessment['field_units']):
                raise ValueError('field names and units differ')
            leaves = assessment['summary'].get('scale_leaves')
            if not leaves or set(leaves) != {'self', 'pair_signed', 'pair_rho'}:
                raise ValueError('complete signed/rho Scale leaf summaries are required')
            for side in ('SOURCE', 'child'):
                if [r['sample_id'] for r in assessment['per_condition'][side]] != assessment['sample_ids']:
                    raise ValueError('per-condition assessment identity differs')
                if any(set(row.get('scale_leaves', {})) != set(leaves)
                       for row in assessment['per_condition'][side]):
                    raise ValueError('per-condition signed/rho Scale leaves are required')
            if [r['sample_id'] for r in position['records']] != assessment['sample_ids']:
                raise ValueError('per-condition position identity differs')
            endpoints.append({'assessment': assessment, 'position': position, 'baseline': baseline,
                              'ref': entry['assessment'], 'position_ref': entry['position']})
        endpoints.sort(key=lambda x: x['assessment']['epoch'])
        if not endpoints or len({e['assessment']['epoch'] for e in endpoints}) != len(endpoints):
            raise ValueError(f'{model}: distinct assessed ages required')
        if endpoints[-1]['assessment']['epoch'] != epoch:
            raise ValueError(f'{model}: terminal checkpoint assessment required')
        ages = {e['assessment']['epoch'] for e in endpoints}
        if model == 'senseiver' and epoch == 2000 and not {500, 1000, 2000}.issubset(ages):
            raise ValueError('Senseiver epoch 2000 report requires the matched 500, 1000 and 2000 assessments')
        if training['checkpoint']['sha256'] != endpoints[-1]['assessment']['child_checkpoint']['sha256']:
            raise ValueError(f'{model}: terminal assessment and trained checkpoint differ')
        ids = endpoints[0]['assessment']['sample_ids']
        for e in endpoints:
            a = e['assessment']
            if (a['sample_ids'] != ids or a['source_checkpoint'] != endpoints[0]['assessment']['source_checkpoint']
                    or a['donor_source_checkpoint'] != endpoints[0]['assessment']['donor_source_checkpoint']):
                raise ValueError('within-lane panel, SOURCE or common observer changed')
        chosen = decision['selected_epoch']
        if chosen in (e['assessment']['epoch'] for e in endpoints):
            chosen_doc = next(e['assessment'] for e in endpoints if e['assessment']['epoch'] == chosen)
            checked_ref(chosen_doc['child_checkpoint'])
            if chosen_doc['child_checkpoint']['sha256'] != decision['selected_checkpoint']['sha256']:
                raise ValueError('selected checkpoint does not match the selected assessment')
        elif chosen == 0:
            if decision['selected_checkpoint'] != endpoints[0]['assessment']['source_checkpoint']:
                raise ValueError('selected SOURCE checkpoint differs')
        elif model != 'ffm' or chosen != 1500:
            raise ValueError('selected checkpoint is not an assessed checkpoint or retained FFM 1500')
        prior = None
        if model == 'senseiver' and epoch > 500 and not lane.get('prior_decision'):
            raise ValueError('Senseiver continuation requires the original epoch-500 decision')
        if lane.get('prior_decision'):
            prior = bound(lane['prior_decision'])
            previous = next((e for e in endpoints if e['assessment']['epoch'] == 500), None)
            if (model != 'senseiver' or previous is None
                    or prior.get('schema') != 'car_round12_scoped_decision_v1'
                    or prior.get('model') != model or prior.get('test_locked') is not True
                    or prior.get('selected_epoch') != 500 or prior.get('terminal_epoch') != 500
                    or not prior.get('decision', '').startswith('adopt')
                    or prior.get('validation') != previous['ref']
                    or prior.get('validation_position') != previous['position_ref']
                    or prior.get('selected_checkpoint', {}).get('sha256')
                       != previous['assessment']['child_checkpoint']['sha256']):
                raise ValueError('Senseiver prior epoch-500 decision does not match its saved assessment')
        comparison = None
        if model == 'ffm':
            comparison = bound(lane['accepted1500_comparison'])
            if (comparison.get('schema') != 'car_round12_accepted_comparison_v1'
                    or comparison.get('status') != 'completed' or comparison.get('test_locked') is not True
                    or comparison.get('sample_ids') != ids or comparison.get('current_assessment') != endpoints[-1]['ref']
                    or epoch != 2000):
                raise ValueError('FFM requires the cached matched epoch 2000 minus 1500 comparison')
            if chosen == 1500:
                old = bound(comparison['accepted_assessment'])
                # The old bank receipt binds the exact evaluated checkpoint bytes.
                old_bank = bound(old['child_native'])
                if old_bank.get('checkpoint_sha256') != decision['selected_checkpoint']['sha256']:
                    raise ValueError('retained 1500 checkpoint differs from accepted assessment')
        if not lane.get('train_diagnostic'):
            raise ValueError(f'{model}: completed terminal TRAIN800 diagnostic is required')
        diagnostic = bound(lane['train_diagnostic'])
        train_donor_path = common_spec(campaign, 'train')
        train_donor = load(train_donor_path)
        train_panel = bound(train_donor['panel'])
        train_baseline = bound(diagnostic['source_baseline'])
        validation = endpoints[-1]['assessment']
        validation_baseline = endpoints[-1]['baseline']
        validation_donor = bound(validation_baseline['donor_spec'])
        if (diagnostic.get('schema') != 'car_round12_matched_assessment_v1'
                or diagnostic.get('status') != 'completed' or diagnostic.get('model') != model
                or diagnostic.get('members') != MEMBERS[model] or diagnostic.get('split') != 'train'
                or train_panel.get('split') != 'train' or len(train_panel['sample_ids']) != 800
                or len(set(train_panel['sample_ids'])) != 800
                or diagnostic.get('sample_ids') != train_panel['sample_ids']
                or diagnostic.get('epoch') != epoch or diagnostic.get('test_locked') is not True
                or diagnostic.get('additional_inference') is not False
                or diagnostic.get('source_checkpoint') != validation['source_checkpoint']
                or diagnostic.get('donor_source_checkpoint') != validation['donor_source_checkpoint']
                or diagnostic.get('donor_source_checkpoint') != train_donor['source_checkpoint']
                or diagnostic['child_checkpoint']['sha256'] != validation['child_checkpoint']['sha256']
                or diagnostic['child_checkpoint']['sha256'] != training['checkpoint']['sha256']
                or diagnostic.get('field_order') != validation['field_order']
                or diagnostic.get('field_order') != train_panel['field_order']
                or diagnostic.get('field_units') != validation['field_units']
                or diagnostic.get('field_units') != train_donor['field_units']
                or diagnostic.get('physical_mask') != validation['physical_mask']
                or diagnostic.get('physical_mask') != train_donor['physical_mask']
                or train_baseline.get('schema') != 'car_round12_source_baseline_v1'
                or train_baseline.get('status') != 'completed' or train_baseline.get('model') != model
                or train_baseline.get('members') != MEMBERS[model] or train_baseline.get('split') != 'train'
                or train_baseline.get('test_locked') is not True
                or train_baseline.get('source_checkpoint') != diagnostic['source_checkpoint']
                or train_baseline.get('donor_source_checkpoint') != diagnostic['donor_source_checkpoint']
                or train_baseline.get('sample_ids') != diagnostic['sample_ids']
                or train_baseline.get('banks') != diagnostic['source_banks']
                or train_baseline.get('panel') != train_donor['panel']
                or train_baseline.get('donor_spec') != ref(train_donor_path)
                or train_baseline.get('normalizer_sha256') != train_panel['normalizer_sha256']
                or train_baseline.get('normalizer_sha256') != validation_baseline['normalizer_sha256']
                or train_baseline.get('endpoint_law') != validation_baseline['endpoint_law']
                or any(train_donor[key] != validation_donor[key] for key in
                       ('core', 'core_config', 'core_manifest', 'expanded_bank', 'prefit',
                        'assessment_contract', 'event', 'regional_task', 'task_normalizers'))
                or any([row['sample_id'] for row in diagnostic['per_condition'][side]] != train_panel['sample_ids']
                       for side in ('SOURCE', 'child'))):
            raise ValueError(f'{model}: TRAIN800 terminal diagnostic identity differs')
        checked_ref(training['checkpoint'])
        checked_ref(diagnostic['child_checkpoint'])
        resolved.append({'model': model, 'name': lane['name'], 'decision': decision, 'history': history,
            'training': training, 'training_ref': lane['training_result'], 'executor': executor, 'selection': selection,
            'selection_ref': lane['figure_selection'], 'endpoints': endpoints, 'comparison': comparison,
            'comparison_ref': lane.get('accepted1500_comparison'), 'diagnostic': diagnostic,
            'diagnostic_ref': lane.get('train_diagnostic'), 'prior_decision': prior,
            'prior_decision_ref': lane.get('prior_decision')})
    first, second = (v['endpoints'][0]['assessment'] for v in resolved)
    if (first['sample_ids'] != second['sample_ids'] or first['field_order'] != second['field_order']
            or first['donor_source_checkpoint'] != second['donor_source_checkpoint']):
        raise ValueError('architectures do not share the declared panel and FFM-derived observer')
    observers = {(e['baseline']['donor_spec']['sha256'], e['position']['fit']['sha256'])
                 for lane in resolved for e in lane['endpoints']}
    if len(observers) != 1:
        raise ValueError('common observer or position artifact differs between assessments')
    costs = manifest.get('costs', [])
    if (not set(COST_MEASURES).issubset({r.get('measure') for r in costs})
            or any(not row.get('measure') or not row.get('explanation') or 'REQUIRED' in row['explanation'] for row in costs)):
        raise ValueError('each required cost category needs measured values or an explicit unavailable explanation')
    return resolved


def savefig(fig, folder, stem, *, pad_inches=.1):
    folder.mkdir(parents=True, exist_ok=True)
    pdf, png = folder / (stem + '.pdf'), folder / (stem + '.png')
    fig.savefig(pdf, bbox_inches='tight', pad_inches=pad_inches)
    fig.savefig(png, dpi=150, bbox_inches='tight', pad_inches=pad_inches)
    plt.close(fig)
    return {'pdf': f'figures/{pdf.name}', 'png': f'figures/{png.name}'}


def add_page(pages, fig, folder, stem, caption, *, pad_inches=.1):
    pages.append({**savefig(fig, folder, stem, pad_inches=pad_inches), 'caption': caption, 'alt': stem.replace('_', ' ')})


def history_figures(lane, folder, pages):
    history = lane['history']; rows = history['raw_epochs']; ages = [r['epoch'] for r in rows]
    name = lane['name']; fields = history['fields']
    def mark_boundary(fig):
        if lane['model'] != 'ffm' or ages[-1] <= 1500:
            return ''
        for ax in fig.axes:
            ax.axvline(1500, color='.25', ls=':', lw=.9)
        return f' The vertical dotted line marks inherited epoch 1500; epochs 1501 to {ages[-1]} are new Round 12 training.'

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
    for i, field in enumerate(fields):
        axes[0, 0].plot(ages, [r['online_source_ratio'][i] for r in rows], lw=.8, label=field)
        axes[0, 1].plot(ages, [r['multipliers'][i] for r in rows], lw=.8, label=field)
        axes[1, 0].plot(ages, [r['final_violation'][i] for r in rows], lw=.8, label=field)
    axes[0, 0].axhline(1.03, color='.2', ls='--', lw=.8, label='final TRAIN member-MSE allowance')
    axes[1, 0].axhline(0., color='.3', lw=.7)
    axes[1, 1].plot(ages, [r['scalars'].get('optimizer_lr', np.nan) for r in rows], color=COLORS[0])
    for ax, title in zip(axes.flat, ('Sampled TRAIN member MSE / SOURCE', 'Field PI multipliers',
                                      'Normalized final field violation', 'Optimizer learning rate'), strict=True):
        ax.set_title(title, fontsize=10); ax.set_xlabel('Reporting epoch'); ax.grid(alpha=.18); ax.tick_params(labelsize=8)
    axes[0, 0].legend(fontsize=7, ncol=2); axes[0, 1].legend(fontsize=7, ncol=2)
    fig.suptitle(fill(name, 90) + ' | complete recorded training history', fontsize=11)
    add_page(pages, fig, folder, f'{lane["model"]}_history_constraints',
             'Changing-draw sampled TRAIN risk and feedback, reconstructed from every saved action; the 3% member-MSE training allowance is separate from the 5% held-out member-RMSE decision allowance. No scalar ConFIG objective is implied.' + mark_boundary(fig))
    # The epoch journal may contain loss diagnostics omitted by the compact helper.
    raw = histories.jsonl(checked_ref(history['history']))
    raw = [r for r in raw if r.get('epoch', 0) <= ages[-1]]
    numeric = sorted({k for r in raw for k, v in r.items() if isinstance(v, (int, float)) and not isinstance(v, bool)
                      and math.isfinite(v) and ('loss' in k.lower() or 'direction' in k.lower() or 'gradient' in k.lower())})
    numeric = [k for k in numeric if not k.startswith('coherence_component/')]
    if numeric:
        for page, start in enumerate(range(0, len(numeric), 6), 1):
            chosen = numeric[start:start+6]
            fig, axes = plt.subplots(len(chosen), 1, figsize=(11, max(3, 1.8*len(chosen))), squeeze=False, constrained_layout=True)
            for ax, key in zip(axes[:, 0], chosen, strict=True):
                ax.plot([r['epoch'] for r in raw], [r.get(key, np.nan) for r in raw], lw=.8)
                ax.set_title(key, fontsize=8); ax.grid(alpha=.18); ax.tick_params(labelsize=7)
            axes[-1, 0].set_xlabel('Reporting epoch')
            fig.suptitle(fill(name, 90) + ' | sampled losses and direction diagnostics', fontsize=10)
            add_page(pages, fig, folder, f'{lane["model"]}_history_loss_{page:02d}',
                     'Recorded sampled training losses and gradient-direction diagnostics are displayed individually; the plotted quantities do not define a scalar ConFIG objective.' + mark_boundary(fig))
    grouped = defaultdict(list)
    names = next((r['sampled_components'] for r in rows if r.get('sampled_components')), {})
    for key in names:
        parts = key.split('/')
        group = parts[0] if len(parts) == 1 else f'{parts[0]} [{parts[-1]}]'
        grouped[group].append(key)
    groups = list(grouped.items())
    for page, start in enumerate(range(0, len(groups), 3), 1):
        chosen = groups[start:start+3]
        fig, axes = plt.subplots(len(chosen), 1, figsize=(12, 2.8*len(chosen)), squeeze=False, constrained_layout=True)
        for ax, (group, keys) in zip(axes[:, 0], chosen, strict=True):
            for key in keys:
                parts = key.split('/')
                suffix = parts[1] if len(parts) > 1 else parts[0]
                ax.plot(ages, [(r.get('sampled_components') or {}).get(key, np.nan) for r in rows], lw=.8, label=suffix)
            ax.set_title(group, fontsize=9); ax.grid(alpha=.18); ax.tick_params(labelsize=7)
            ax.legend(fontsize=6.5, ncol=3, loc='best')
        axes[-1, 0].set_xlabel('Reporting epoch')
        fig.suptitle(fill(name, 90) + ' | all recorded sampled components', fontsize=10)
        add_page(pages, fig, folder, f'{lane["model"]}_history_components_{page:02d}',
                 'All saved component columns are shown with their original family, term and unit labels; missing historical prefixes stay missing. These changing-draw sampled values are distinct from held-out observer scores.' + mark_boundary(fig))


def errbar(ax, y, summary, i=None):
    mean = summary.get('mean')
    if i is not None:
        mean = np.asarray(mean, dtype=float)[i]
    mean = float(mean)
    for offset, key, color in ((-.08, 'interval_95', COLORS[0]), (.08, 'ten_block_interval_95', COLORS[1])):
        pair = summary.get(key)
        if pair is None:
            continue
        values = np.asarray(pair, dtype=float)
        if i is not None:
            values = values[:, i]
        if values.shape == (2,) and np.isfinite(values).all():
            # Quantile intervals need not contain the estimate; draw endpoints directly.
            ax.plot(values, [y+offset, y+offset], color=color, lw=2.2)
            ax.plot(values, [y+offset, y+offset], '|', color=color, markersize=7)
    ax.plot(mean, y, 'o', color='.12', markersize=3)


def ars_page(lane, endpoint, folder, pages):
    a = endpoint['assessment']; p = endpoint['position']; s = a['summary']; model = lane['model']; epoch = a['epoch']
    groups = [('State', s['state_components']), ('Complete expanded Scale', s['complete_expanded_scale'])]
    for kind in ('self', 'mutual'):
        for key, label in (('ph_ARS', 'PH'), ('location_unit_matched_ARS', 'Location')):
            item = p['paired'][kind][key]
            groups.append((f'{label} {kind}', {term: {k:(v[i] if k == 'mean' else [v[0][i],v[1][i]])
                if v is not None else None for k,v in item.items()} for i,term in enumerate(TERMS)}))
    for page_no, chunk in enumerate((groups, [(f'Scale {k}', v) for k, v in s['scale_blocks'].items()]), 1):
        fig, axes = plt.subplots(1, 3, figsize=(12, max(3.4, .62*len(chunk)+1.5)), sharey=True, constrained_layout=True)
        for col, term in enumerate(TERMS):
            ax = axes[col]
            for i, (_, value) in enumerate(chunk):
                errbar(ax, i, value[term])
            ax.axvline(0, color='.4', lw=.8); ax.set_title(TERM_NAMES[col]); ax.grid(axis='x', alpha=.16)
            ax.set_yticks(range(len(chunk)), [x[0] for x in chunk])
            if col:
                ax.tick_params(labelleft=False)
            ax.invert_yaxis()
        fig.supxlabel('Child minus own SOURCE (units in caption)', fontsize=9)
        fig.suptitle(f'{model} | VALIDATION epoch {epoch} | A/R/S with paired and ten-block intervals', fontsize=10)
        caption = ('Child minus own SOURCE; black dots are paired mean differences, blue intervals are paired-condition 95% and orange intervals are ten-block 95%. A/R/S means attraction, positive separation and fair score; S = A - R. State and complete Scale are divided by their frozen units; PH uses raw observer units and location uses its TRAIN unit. ' +
                   ('Complete expanded Scale is the primary Scale definition.' if page_no == 1 else 'Scale block A/R/S are shown in their saved raw block units divided by the frozen Scale unit; they are not separately weighted aggregate contributions.'))
        add_page(pages, fig, folder, f'{model}_epoch{epoch}_ars_{page_no:02d}', caption)


def field_page(lane, endpoint, folder, pages):
    a = endpoint['assessment']; fields = a['field_order']; fs = a['summary']['fields']; e = a['epoch']
    ratio = fs['pooled_member_rmse_ratio']
    fig, axes = plt.subplots(1, 2, figsize=(11, max(3.8, .6*len(fields)+1.6)), constrained_layout=True)
    for i, field in enumerate(fields):
        errbar(axes[0], i, {'mean': ratio['point'][i],
            'interval_95': [ratio['interval_95'][0][i],ratio['interval_95'][1][i]],
            'ten_block_interval_95': None if ratio['ten_block_interval_95'] is None else
                [ratio['ten_block_interval_95'][0][i],ratio['ten_block_interval_95'][1][i]]})
        values = [math.sqrt(fs[key]['child'][i] / fs[key]['source'][i]) if fs[key]['source'][i] > 0 else np.nan
                  for key in ('member_mse','ensemble_mean_mse')]
        for j,v in enumerate(values):
            axes[1].plot(v, i + (j-.5)*.18, 'o', color=COLORS[j], markersize=4)
    axes[0].axvline(1, color='.5', lw=.8); axes[0].axvline(1.05, color='red', ls='--', lw=.8)
    axes[0].set_xlabel('Pooled-member RMSE / own SOURCE'); axes[0].set_yticks(range(len(fields)), fields); axes[0].invert_yaxis(); axes[0].grid(axis='x', alpha=.18)
    axes[1].axvline(1, color='.5', lw=.8)
    axes[1].set_yticks(range(len(fields)), fields); axes[1].invert_yaxis(); axes[1].set_xlabel('Child RMSE / own SOURCE RMSE'); axes[1].grid(axis='x', alpha=.18)
    for j, name in enumerate(('Member RMSE ratio', 'Ensemble-mean RMSE ratio')):
        axes[1].plot([], [], 'o', color=COLORS[j], label=name)
    axes[1].legend(fontsize=7, ncol=2)
    fig.suptitle(f'{lane["model"]} | VALIDATION epoch {e} | field retention', fontsize=11)
    member_note = ('For J4, the ensemble-mean prediction error is shown separately from pooled-member error.'
                   if lane['model'] == 'ffm' else
                   'For J1, member and mean RMSE coincide, while stochastic variance is unavailable.')
    add_page(pages, fig, folder, f'{lane["model"]}_epoch{e}_field_retention',
             'Each field uses its declared physical mask and decoded dataset units. Blue and orange intervals denote paired-condition and ten-block 95% intervals, respectively; dashed red denotes the 5% pooled-member-RMSE allowance. Member and mean ratios use their own SOURCE denominators. ' + member_note)


def scale_leaf_page(lane, endpoint, folder, pages):
    a = endpoint['assessment']; leaves = a['summary']['scale_leaves']
    signed = [('Self signed: ' + ' / '.join(item['fields']), item['expanded_contribution'])
              for item in leaves['self']]
    signed += [('Mutual signed: ' + ' / '.join(item['fields']), item['expanded_contribution'])
               for item in leaves['pair_signed']]
    rho = [('Mutual rho: ' + ' / '.join(item['fields']), item['expanded_contribution'])
           for item in leaves['pair_rho']]
    fig, axes = plt.subplots(1, 2, figsize=(13, max(5.2, .45 * max(len(signed), len(rho)) + 1.5)),
                             constrained_layout=True)
    for ax, items, title in zip(axes, (signed, rho), ('Signed self and mutual', 'Mutual rho'), strict=True):
        for i, (_, value) in enumerate(items):
            errbar(ax, i, value)
        ax.axvline(0, color='.4', lw=.8)
        ax.set_yticks(range(len(items)), [name for name, _ in items], fontsize=8)
        ax.invert_yaxis(); ax.grid(axis='x', alpha=.16)
        ax.set_xlabel('Child - own SOURCE / frozen Scale unit'); ax.set_title(title, fontsize=10)
    fig.suptitle(f'{lane["model"]} | VALIDATION epoch {a["epoch"]} | expanded Scale leaf contributions', fontsize=10)
    add_page(pages, fig, folder, f'{lane["model"]}_epoch{a["epoch"]}_scale_leaves',
             'Every signed self, signed mutual and rho mutual leaf is named by its actual field or field pair. Dots are child-minus-own-SOURCE differences in the weighted expanded contribution divided by the frozen Scale unit; blue and orange intervals are paired-condition and ten-block 95% intervals. Signed and rho leaves reconstruct their respective weighted blocks. Joint, log-power and third-order blocks remain separate; the nonadditive joint anchor is not apportioned among these leaves.')


def tradeoff_page(lane, folder, pages):
    eps = lane['endpoints']; fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), constrained_layout=True)
    for i, (key, title) in enumerate((('shape', 'PH'), ('scale_complete_expanded', 'Complete expanded Scale'))):
        for entry in eps:
            a = entry['assessment']; item = a['summary']['coherence'][key]['paired_delta_frozen_unit']
            x = max(a['summary']['fields']['pooled_member_rmse_ratio']['point'])
            axes[i].plot(x, item['mean'], 'o', color=COLORS[0]); axes[i].annotate(str(a['epoch']), (x,item['mean']), xytext=(4,4), textcoords='offset points', fontsize=8)
        axes[i].axvline(1.05, color='red', ls='--', lw=.8); axes[i].axhline(0, color='.4', lw=.8)
        axes[i].set(xlabel='Worst field pooled-member RMSE / own SOURCE', ylabel='Child - SOURCE fair score / frozen unit', title=title)
        axes[i].grid(alpha=.18)
    fig.suptitle(f'{lane["model"]} | assessed epochs', fontsize=11)
    add_page(pages, fig, folder, f'{lane["model"]}_tradeoff',
             'Each point is an actually assessed age, with its own SOURCE denominator. Lower fair score favors the child. Results are development-panel evidence and the two architectures are not ranked against each other.', pad_inches=.3)


def comparison_page(lane, folder, pages):
    c = lane['comparison']; fields = c['field_order']; f = c['fields']; fig, axes = plt.subplots(1,2,figsize=(11,4.6),constrained_layout=True)
    for i,name in enumerate(fields):
        errbar(axes[0], i, {'mean':f['pooled_member_rmse_ratio_2000_over_1500'][i],
            'interval_95':[f['ratio_interval_95'][0][i],f['ratio_interval_95'][1][i]],
            'ten_block_interval_95':[f['ratio_ten_block_interval_95'][0][i],f['ratio_ten_block_interval_95'][1][i]]})
    axes[0].axvline(1,color='.4'); axes[0].set_yticks(range(len(fields)),fields); axes[0].invert_yaxis(); axes[0].set_xlabel('Pooled-member RMSE 2000 / 1500')
    names = [(key,label) for key,label in FAMILIES] + [('event','Event task'),('regional','Regional task')]
    for i,(key,_) in enumerate(names):
        item = (c['coherence'] if key in c['coherence'] else c['tasks'])[key]['delta_over_frozen_unit']
        errbar(axes[1],i,item)
    axes[1].axvline(0,color='.4'); axes[1].set_yticks(range(len(names)),[v for _,v in names]);axes[1].invert_yaxis();axes[1].set_xlabel('Epoch 2000 - 1500 / frozen unit')
    for ax in axes: ax.grid(axis='x',alpha=.18)
    fig.suptitle('FFM | direct comparison with the accepted epoch 1500',fontsize=11)
    add_page(pages,fig,folder,'ffm_2000_minus_accepted1500',
             'Matched epoch 2000 versus accepted epoch 1500; blue and orange show paired-condition and ten-block 95% intervals. Pooled-member field RMSE ratios and score changes use the same saved conditions, with no additional inference. Lower scores favor epoch 2000.')


def example_endpoint(lane):
    selected = lane.get('decision', {}).get('selected_epoch')
    endpoint = next((e for e in lane['endpoints'] if e['assessment']['epoch'] == selected), None)
    if endpoint is not None:
        return endpoint, 'selected checkpoint'
    return lane['endpoints'][-1], 'terminal diagnostic'


def example_cases(lane):
    endpoint, role = example_endpoint(lane); a = endpoint['assessment']; p = endpoint['position']
    selection = lane['selection']; cases = []
    source_path = checked_ref(a['source_banks']['native']); child_path = checked_ref(a['child_banks']['native'])
    source_bank = load(source_path); child_bank = load(child_path)
    for policy in ('typical', 'hard'):
        selected = selection['selection'][policy]; ordinal = selected['ordinal']; sid = selected['sample_id']
        if a['sample_ids'][ordinal] != sid:
            raise ValueError('frozen SOURCE-only selected case is not on the assessment panel')
        source_row = read_row(source_path, source_bank, ordinal); child_row = read_row(child_path, child_bank, ordinal)
        matched_rows(source_row, child_row)
        truth, source = grids.physical_native(source_row); child_truth, child = grids.physical_native(child_row)
        if not np.array_equal(truth, child_truth):
            raise ValueError('source and child plot references differ')
        order, shape, extent = grids.native_grid(source_row)
        cases.append({'policy': policy, 'sample_id': sid, 'epoch': a['epoch'], 'checkpoint_role': role,
            'truth': truth, 'models': [('SOURCE', source.mean(0)), ('Child', child.mean(0))],
            'member_models': [('SOURCE',source),('Child',child)], 'mass': source_row['native_masses'].double().numpy(),
            'coordinates': source_row['coordinates_raw'].numpy(), 'order':order, 'shape':shape, 'extent':extent,
            'position':p['records'][ordinal], 'records':{side:a['per_condition'][side][ordinal] for side in ('SOURCE','child')}})
    return cases


def reconstruction_figures(lane, cases, fields, units, folder, pages):
    examples = []
    for case in cases:
        truth, models, mass = case['truth'], case['models'], case['mass']
        mask = mass > 0
        if len(fields) != len(units) or truth.shape != models[0][1].shape or truth.shape != models[1][1].shape:
            raise ValueError('physical fields, units or predictions differ')
        if not mask.any():
            raise ValueError('physical mask has no positive-mass sites')
        result = {'policy':case['policy'], 'sample_id':case['sample_id'], 'epoch':case['epoch'],
                  'checkpoint_role':case.get('checkpoint_role', 'terminal diagnostic'), 'rmse':{}}
        for start in range(0, len(fields), 2):
            indices = range(start,min(start+2,len(fields)))
            fig, axes = plt.subplots(len(indices),5,figsize=(13,2.85*len(indices)),squeeze=False,constrained_layout=True)
            for row, i in enumerate(indices):
                true = truth[:,i]; first = models[0][1][:,i]; second = models[1][1][:,i]
                errors = [grids.physical_rmse(x,true,mass) for x in (first,second)]
                for name,error in zip(('SOURCE','Child'),errors,strict=True): result['rmse'].setdefault(name,{})[fields[i]] = error
                vals = (true, first, second, first-true, second-true)
                lo = min(x[mask].min() for x in vals[:3]); hi = max(x[mask].max() for x in vals[:3])
                if lo == hi: lo, hi = lo-.5, hi+.5
                limit = max(float(np.max(np.abs(vals[3][mask]))),float(np.max(np.abs(vals[4][mask]))),1e-20)
                unit = units[i] if units[i] and units[i] != 'unknown' else 'dataset units'
                name = 'J4 ensemble mean' if lane['model']=='ffm' else 'J1 prediction'
                titles = ('Reference',f'SOURCE {name}',f'Child {name}',
                          f'SOURCE error\nRMSE {errors[0]:.4g} [{unit}]',f'Child error\nRMSE {errors[1]:.4g} [{unit}]')
                images=[]
                for col,(ax,value,title) in enumerate(zip(axes[row],vals,titles,strict=True)):
                    image = np.ma.array(value[case['order']].reshape(case['shape']),mask=(~mask[case['order']]).reshape(case['shape']))
                    im=ax.imshow(image,origin='lower',extent=case['extent'],aspect='auto',
                         cmap='viridis' if col<3 else 'coolwarm',vmin=lo if col<3 else -limit,vmax=hi if col<3 else limit)
                    images.append(im); ax.set_title(title,fontsize=8); ax.set_xticks([]);ax.set_yticks([])
                axes[row,0].set_ylabel(fields[i],fontsize=9)
                fig.colorbar(images[0],ax=axes[row,:3].tolist(),fraction=.025,pad=.01,label=unit)
                fig.colorbar(images[3],ax=axes[row,3:].tolist(),fraction=.035,pad=.01,label=unit)
            fig.suptitle(f'{lane["model"]} | {case["policy"]} SOURCE-selected | {case["sample_id"]} | epoch {case["epoch"]} ({case.get("checkpoint_role", "terminal diagnostic")})',fontsize=10)
            add_page(pages,fig,folder,f'{lane["model"]}_{case["policy"]}_fields_{start//2+1:02d}',
                     'The condition was selected before child outcomes using own-SOURCE field errors. Displayed error-panel RMSE is recomputed from the displayed prediction and reference with native positive physical masses, in the shown decoded field units. FFM panels show J4 ensemble means; Senseiver panels show its genuine J1 prediction.')
        examples.append(result)
        if 'position' not in case:
            continue
        position=case['position'];records=case['records']
        fig, axes = plt.subplots(2,3,figsize=(12,6.5),constrained_layout=True)
        for j,(kind,key,title) in enumerate((('self','ph_ARS','PH self'),('mutual','ph_ARS','PH mutual'),
                                           ('self','location_unit_matched_ARS','Location self'),('mutual','location_unit_matched_ARS','Location mutual'))):
            ax=axes.flat[j]; width=.34; x=np.arange(3)
            for k,side in enumerate(('SOURCE','child')):
                values=position[side][kind][key]
                ax.bar(x+(k-.5)*width,values,width,label=side,color=COLORS[k])
            ax.set_xticks(x,('A','R','S'));ax.set_title(title);ax.grid(axis='y',alpha=.18)
        axes.flat[0].legend(fontsize=8)
        ax=axes.flat[4]
        for j,side in enumerate(('SOURCE','child')):
            values=records[side]['expanded_scale'];ax.bar(np.arange(3)+(j-.5)*.34,[values[t] for t in TERMS],.34,color=COLORS[j],label=side)
        ax.set_xticks(range(3),('A','R','S'));ax.set_title('Complete expanded Scale');ax.grid(axis='y',alpha=.18)
        ax=axes.flat[5];task_names=('event_score','regional_score')
        for j,side in enumerate(('SOURCE','child')):
            vals=[records[side]['tasks'][k] for k in task_names];ax.bar(np.arange(2)+(j-.5)*.34,vals,.34,color=COLORS[j],label=side)
        ax.set_xticks(range(2),('Event','Regional'));ax.set_title('Frozen task scores (raw units)');ax.grid(axis='y',alpha=.18)
        fig.suptitle(f'{lane["model"]} | {case["policy"]}: {case["sample_id"]} | epoch {case["epoch"]} ({case.get("checkpoint_role", "terminal diagnostic")})',fontsize=10)
        add_page(pages,fig,folder,f'{lane["model"]}_{case["policy"]}_relation_task',
                 'Same-condition saved PH, position, complete expanded Scale and frozen event/regional task diagnostics from the same predictions. A/R/S are attraction, positive separation and fair score. Task scores have different raw definitions and units; compare SOURCE and child within each task.')
    return examples


def task_overlay_figures(lane, cases, fields, units, event, regional, folder, pages):
    """Show frozen event and covariance-region support from saved native fields."""
    if event.get('field_names') != fields or regional.get('schema') != 'car_round2_reserved_task_v1':
        raise ValueError('frozen task definitions differ from the plotted fields')
    definition = event['definition']
    if [definition[k]['operator'] for k in ('T', 'CO', 'CH4')] != ['>', '>', '<']:
        raise ValueError('unexpected frozen event operators')
    ids = np.asarray(regional['region_point_indices'], dtype='<i8')
    if hashlib.sha256(ids.tobytes()).hexdigest() != regional['region_indices_sha256']:
        raise ValueError('frozen covariance-region indices changed')
    for case in cases:
        mask = case['mass'] > 0
        if not len(ids) or ids.min() < 0 or ids.max() >= len(mask) or not mask[ids].all():
            raise ValueError('frozen covariance region is outside the physical support')
        region = np.zeros(len(mask), dtype=float); region[ids] = 1
        def event_mask(values):
            return ((values[..., fields.index('T')] > definition['T']['threshold'])
                    & (values[..., fields.index('CO')] > definition['CO']['threshold'])
                    & (values[..., fields.index('CH4')] < definition['CH4']['threshold']))
        truth = event_mask(case['truth']).astype(float)
        predictions = [(name,event_mask(values).mean(axis=0)) for name,values in case['member_models']]
        fig, axes = plt.subplots(1,3,figsize=(11,3.8),constrained_layout=True)
        for ax, (name, value) in zip(axes, [('Reference',truth), *predictions], strict=True):
            error = grids.physical_rmse(value, truth, case['mass'])
            title = name if name == 'Reference' else f'{name} event map\nRMSE {error:.4g} [dimensionless]'
            grid = np.ma.array(value[case['order']].reshape(case['shape']),mask=(~mask[case['order']]).reshape(case['shape']))
            image = ax.imshow(grid,origin='lower',extent=case['extent'],aspect='auto',vmin=0,vmax=1,cmap='magma')
            region_grid = region[case['order']].reshape(case['shape'])
            if region_grid.min() < .5 < region_grid.max():
                ax.contour(region_grid, levels=[.5], colors=['cyan'], linestyles=['--'], linewidths=[1],
                           origin='lower', extent=case['extent'])
            ax.set_title(title,fontsize=9);ax.set_xticks([]);ax.set_yticks([])
        fig.colorbar(image,ax=axes.tolist(),fraction=.025,pad=.02,label='fraction of members satisfying event')
        fig.suptitle(f'{lane["model"]} | {case["policy"]} SOURCE-selected | {case["sample_id"]} | epoch {case["epoch"]} ({case.get("checkpoint_role", "terminal diagnostic")})',fontsize=10)
        captions=[]
        for key in ('T','CO','CH4'):
            unit=units[fields.index(key)]
            unit=unit if unit and unit!='unknown' else 'dataset units'
            captions.append(f'{key} {definition[key]["operator"]} {num(definition[key]["threshold"])} [{unit}]')
        add_page(pages,fig,folder,f'{lane["model"]}_{case["policy"]}_task_overlay',
            'Frozen event cuts are '+', '.join(captions)+'. SOURCE and child maps show the fraction of their saved members satisfying all cuts at each native site; J1 is a binary deterministic map. Cyan dashed contours mark the frozen CO/U1 regional-covariance support. Displayed dimensionless RMSE compares each event map with the reference on positive native physical masses; it is a map diagnostic, not the frozen event fair score. PH and location scores are nonlocal observer summaries and are shown as same-condition A/R/S bars rather than attributed to map pixels.')


def scale_leaf_table(a):
    leaves = a['summary']['scale_leaves']; rows = []
    for group, title in (('self','Self signed'),('pair_signed','Mutual signed'),('pair_rho','Mutual rho')):
        for index, entry in enumerate(leaves[group]):
            values=[]
            for side in ('SOURCE','child'):
                records=a['per_condition'][side]
                if any(row['scale_leaves'][group][index]['fields'] != entry['fields'] for row in records):
                    raise ValueError('Scale leaf fields differ across per-condition evidence')
                values.append(np.mean([row['scale_leaves'][group][index]['expanded_contribution'] for row in records]))
            delta=entry['expanded_contribution']
            rows.append([title,' / '.join(entry['fields']),num(values[0]),num(values[1]),num(delta['mean']),
                         interval(delta['interval_95']),interval(delta['ten_block_interval_95'])])
    return table(['Scale leaf','Fields','SOURCE weighted raw','Child weighted raw','Delta / Scale unit','Paired 95%','Ten-block 95%'],rows)


def shape_component_table(a):
    components=a['summary']['shape_components'];rows=[]
    for kind,label in (('self','Self'),('mutual','Mutual')):
        keys=[(f'shape.{kind}', f'{label} total score')]
        keys += [(f'shape.{kind}.{category}.{term}', f'{label} {category} {term}')
                 for category in ('finite','essential') for term in ('attraction','separation')]
        for key,title in keys:
            item=components[key]
            rows.append([title,num(item['mean']),interval(item['interval_95']),interval(item['ten_block_interval_95'])])
    return table(['PH component','Child - SOURCE / frozen PH unit','Paired 95%','Ten-block 95%'],rows)


def field_readout(a):
    fs=a['summary']['fields'];fields=a['field_order'];units=a['field_units']
    text=''
    rows=[]
    for i,(field,unit) in enumerate(zip(fields,units,strict=True)):
        r=fs['pooled_member_rmse_ratio']; pair=r['interval_95']; block=r['ten_block_interval_95']
        rows.append([field, unit if unit and unit!='unknown' else 'dataset units',num(fs['pooled_member_rmse']['source'][i]),
            num(fs['pooled_member_rmse']['child'][i]),num(r['point'][i]),interval(pair,i),interval(block,i),
            'pass' if r['field_pass'][i] else 'above'])
    text+=table(['Field','Units','SOURCE member RMSE','Child member RMSE','RMSE ratio','Paired 95%','Ten-block 95%','1.05'],rows)
    rows=[]
    for i,field in enumerate(fields):
        member=fs['member_mse']; mean=fs['ensemble_mean_mse']
        rows.append([field,num(member['source'][i]),num(member['child'][i]),num(mean['source'][i]),num(mean['child'][i])])
    text+=table(['Field','SOURCE member MSE','Child member MSE','SOURCE mean MSE','Child mean MSE'],rows)
    rows=[]
    for i,field in enumerate(fields):
        spread=fs['unbiased_member_variance'];mean=fs['ensemble_mean_mse']
        rows.append([field,num(math.sqrt(mean['source'][i])),num(math.sqrt(mean['child'][i])),
                     num(spread['source'][i]) if spread else 'unavailable',num(spread['child'][i]) if spread else 'unavailable'])
    text+=table(['Field','SOURCE mean RMSE','Child mean RMSE','SOURCE unbiased variance','Child unbiased variance'],rows)
    rows=[]
    for i,field in enumerate(fields):
        sensor=fs['sensor_mse']
        counts=[sum(row['fields']['sensor_counts'][i] for row in a['per_condition'][side]) for side in ('SOURCE','child')]
        rows.append([field,num(sensor['source'][i]) if counts[0] else 'unavailable',
                     num(sensor['child'][i]) if counts[1] else 'unavailable'])
    text+=table(['Field','SOURCE sensor MSE','Child sensor MSE'],rows)
    text+='Pooled-member RMSE averages squared field errors over conditions, members and declared physical mass before taking the square root. The 1.05 point limit is equivalent to a member-MSE ratio of 1.1025 on the same panel; intervals are not additional pass criteria. Mean MSE and RMSE evaluate the ensemble-mean prediction separately; for genuine J1, mean and member errors coincide and stochastic spread and signed finite-ensemble risk are unavailable. MSE, sensor MSE and variance use squared decoded field units. Near-zero observed-T sensor error reflects the shared final-clamp operator.\n\n'
    return text


def endpoint_text(lane, endpoint):
    a=endpoint['assessment'];s=a['summary']
    text=f'### {lane["name"]}, epoch {a["epoch"]}\n\n'
    text+=f'VALIDATION uses {len(a["sample_ids"])} matched conditions and J{a["members"]}; physical support: {a["physical_mask"]}. Each value below compares the child with its own SOURCE.\n\n'
    text+=field_readout(a)
    rows=[]
    for key,title in FAMILIES:
        item=s['coherence'][key];d=item['paired_delta_frozen_unit']
        rows.append([title,num(item['source']),num(item['child']),num(d['mean']),interval(d['interval_95']),interval(d['ten_block_interval_95'])])
    for key,title in (('event','Event task'),('regional','Regional task')):
        item=s['tasks'][key];d=item['paired_delta_frozen_unit']
        rows.append([title,num(item['source']),num(item['child']),num(d['mean']),interval(d['interval_95']),interval(d['ten_block_interval_95'])])
    text+=table(['Measure','SOURCE raw','Child raw','Delta / frozen unit','Paired 95%','Ten-block 95%'],rows)
    text+='PH finite and essential rows are weighted attraction and positive separation contributions. Each self or mutual total is attraction minus separation, summed over its finite and essential parts. The intervals are the saved paired-condition and ten-block intervals for each displayed component.\n\n'
    text+=shape_component_table(a)
    text+='Lower fair and task scores favor the child. Complete expanded Scale is the primary Scale readout; raw core Scale remains a diagnostic. Signed and rho field and field-pair contributions are shown below. Joint, log-power and third-order blocks remain separate; the nonadditive joint anchor is not apportioned to individual leaves. Paired-condition and ten-block intervals summarize sensitivity for this development panel, which is drawn from one trajectory.\n\n'
    text+=scale_leaf_table(a)
    return text


def senseiver_age_comparison(lane):
    """Display matched cached age points without inventing contrast intervals."""
    endpoints = {e['assessment']['epoch']: e for e in lane['endpoints']
                 if e['assessment']['epoch'] in (500, 1000, 2000)}
    ages = sorted(endpoints)
    if len(ages) < 2:
        return ''
    first = endpoints[ages[0]]['assessment']
    if any(e['assessment']['field_order'] != first['field_order'] for e in endpoints.values()):
        raise ValueError('Senseiver age comparison field identities differ')
    pairs = [(left, right) for left, right in ((500, 1000), (1000, 2000), (500, 2000))
             if left in endpoints and right in endpoints]
    measurements = []
    for i, field in enumerate(first['field_order']):
        measurements.append((f'{field} pooled-member RMSE ratio',
                             [endpoints[age]['assessment']['summary']['fields']['pooled_member_rmse_ratio']['point'][i]
                              for age in ages]))
    for key, title in (*FAMILIES, ('event', 'Event task'), ('regional', 'Regional task')):
        group = 'coherence' if key in ('state', 'scale_complete_expanded', 'shape') else 'tasks'
        values = []
        for age in ages:
            item = endpoints[age]['assessment']['summary'][group][key]
            source, child = item['source'], item['child']
            values.append(100 * (child / source - 1) if source else None)
        measurements.append((f'{title} score change (%)', values))
    for kind in ('self', 'mutual'):
        measurements.append((f'{kind.capitalize()} location fair-score delta',
                             [endpoints[age]['position']['paired'][kind]['location_unit_matched_ARS']['mean'][2]
                              for age in ages]))
    measurements.append(('Self essential PH attraction delta',
                         [endpoints[age]['assessment']['summary']['shape_components']
                          ['shape.self.essential.attraction']['mean'] for age in ages]))
    rows = []
    for label, points in measurements:
        by_age = dict(zip(ages, points, strict=True))
        differences = [by_age[right] - by_age[left]
                       if by_age[left] is not None and by_age[right] is not None else None
                       for left, right in pairs]
        rows.append([label, *[num(point) for point in points], *[num(delta) for delta in differences]])
    text = '### Senseiver: matched checkpoint ages\n\n'
    text += ('Each age is compared with the same own SOURCE on the matched VALIDATION conditions. '
             'Field rows are pooled-member RMSE ratios (the separate point allowance is 1.05). '
             'Score change (%) is 100 × (child / SOURCE − 1), so a negative value is a lower score and '
             'the age differences on those rows are percentage points relative to SOURCE. '
             'Location fair-score deltas use the frozen location unit; self essential PH attraction '
             'uses the frozen PH unit. The age-difference columns are descriptive point differences, '
             'with no direct age-contrast intervals. The saved own-SOURCE paired-condition and ten-block '
             'intervals are reported for each age below.\n\n')
    return text + table(['Measure', *[str(age) for age in ages],
                         *[f'{right} - {left}' for left, right in pairs]], rows)


def comparison_text(c):
    f=c['fields'];rows=[]
    for i,name in enumerate(c['field_order']):
        rows.append([name,num(f['rmse_ratio_1500_over_source'][i]),num(f['rmse_ratio_2000_over_source'][i]),
                     num(f['pooled_member_rmse_ratio_2000_over_1500'][i]),num(f['pooled_member_rmse_delta_2000_minus_1500'][i]),
                     interval(f['ratio_interval_95'],i),interval(f['ratio_ten_block_interval_95'],i)])
    text='## FFM epoch 2000 compared directly with accepted epoch 1500\n\nThe first table reports pooled-member RMSE ratios and differences.\n\n'+table(
        ['Field','1500 / SOURCE','2000 / SOURCE','2000 / 1500','RMSE 2000 - 1500','Paired ratio 95%','Ten-block ratio 95%'],rows)
    old=bound(c['accepted_assessment']);current=bound(c['current_assessment'])
    if (old['sample_ids'] != c['sample_ids'] or current['sample_ids'] != c['sample_ids']
            or old['field_order'] != c['field_order'] or current['field_order'] != c['field_order']
            or [row['sample_id'] for row in current['per_condition']['child']] != c['sample_ids']
            or len(old['per_condition_fields']['candidate']) != len(c['sample_ids'])):
        raise ValueError('accepted 1500 and current 2000 field readouts do not match')
    points=[]
    for key in ('ensemble_mean_mse','unbiased_member_variance'):
        before=np.asarray([row[key] for row in old['per_condition_fields']['candidate']],dtype=float).mean(axis=0)
        after=np.asarray([row['fields'][key] for row in current['per_condition']['child']],dtype=float).mean(axis=0)
        if before.shape != (len(c['field_order']),) or after.shape != before.shape:
            raise ValueError('accepted 1500 and current 2000 field shapes differ')
        points.append([num(math.sqrt(y/x) if key == 'ensemble_mean_mse' else y/x) if x > 0 and y >= 0 else 'unavailable'
                       for x,y in zip(before,after,strict=True)])
    text+='The following descriptive ratios compare ensemble-mean RMSE and unbiased member variance on the same conditions, using condition-averaged squared errors or variance before forming each ratio. No intervals are calculated for these additional points.\n\n'
    text+=table(['Field','Mean RMSE 2000 / 1500','Unbiased variance 2000 / 1500'],
                [[field,points[0][i],points[1][i]] for i,field in enumerate(c['field_order'])])
    rows=[]
    for key,title in FAMILIES:
        item=c['coherence'][key];d=item['delta_over_frozen_unit']
        rows.append([title,num(item['epoch1500_mean']),num(item['epoch2000_mean']),num(d['mean']),interval(d['interval_95']),interval(d['ten_block_interval_95'])])
    for key,title in (('event','Event task'),('regional','Regional task')):
        item=c['tasks'][key];d=item['delta_over_frozen_unit']
        rows.append([title,num(item['epoch1500_mean']),num(item['epoch2000_mean']),num(d['mean']),interval(d['interval_95']),interval(d['ten_block_interval_95'])])
    text+=table(['Measure','1500 raw','2000 raw','Difference / frozen unit','Paired 95%','Ten-block 95%'],rows)
    rows=[]
    for kind in ('self','mutual'):
        for metric,title in (('ph_ARS','PH'),('location_unit_matched_ARS','Location')):
            d=c['location'][kind][metric]
            for i,term in enumerate(('Attraction','Positive separation','Fair score')):
                rows.append([f'{title} {kind}',term,num(d['mean'][i]),interval(d['interval_95'],i),interval(d['ten_block_interval_95'],i)])
    text+=table(['Measure','Component','2000 - 1500','Paired 95%','Ten-block 95%'],rows)
    return text


def diagnostic_text(lane):
    a=lane['diagnostic']
    rows=[]
    for key,title in FAMILIES:
        item=a['summary']['coherence'][key];d=item['paired_delta_frozen_unit']
        rows.append([title,num(item['source']),num(item['child']),num(d['mean']),interval(d['interval_95'])])
    text=f'### {lane["name"]}: epoch {a["epoch"]} TRAIN800 terminal diagnostic\n\nMatched terminal diagnostic on {len(a["sample_ids"])} training conditions; coherence deltas use the frozen unit and field ratios use own SOURCE. Ten-block intervals are unavailable for these cached TRAIN800 diagnostics.\n\n'
    text+=table(['Measure','SOURCE raw','Child raw','Delta / frozen unit','Paired 95%'],rows)
    text+=field_readout(a)
    return text


def write_report(manifest, lanes, pages):
    out='# Round 12: field-constrained coherence repair across two source models\n\n'+manifest['decisions']['summary'].strip()+'\n\n'
    rows=[]
    for lane in lanes:
        d=lane['decision'];rows.append([lane['name'],d['decision'],d['selected_epoch'],d['terminal_epoch'],d['reason']])
    out+=table(['Application','Decision','Selected epoch','Trained terminal','Evidence and material costs'],rows)
    senseiver = next(lane for lane in lanes if lane['model'] == 'senseiver')
    if senseiver.get('prior_decision'):
        prior = senseiver['prior_decision']; current = senseiver['decision']
        out += (f'The original Senseiver epoch-500 decision was to {text_value(prior["decision"])}. '
                f'The later continuation was user-requested; the final decision above selects epoch '
                f'{current["selected_epoch"]}, while training and the terminal TRAIN800 diagnostic '
                f'reach epoch {current["terminal_epoch"]}. The original decision is bound in the evidence index.\n\n')
    out+='Retain SOURCE/C8 and the accepted FFM epoch 1500 regardless of the two application decisions. The shared frozen observer was fitted from FFM SOURCE; each architecture is compared with its own SOURCE, with no cross-architecture ranking. The FFM 1500 baseline predates this extension. VALIDATION informed development and selection; no new TEST inference or scoring was performed. The old TEST comparison was already exposed and is not independent confirmation of Round 12.\n\n'
    out+='FFM reuses its preserved Round 3 SOURCE C0 and Round 7 training-law field-risk reference, fitted on distinct TRAIN800 panels. Senseiver fits its own SOURCE field risks and C0 from its matched TRAIN800. The transferred procedural controller settings are gamma 11.621005062848388, tau 1 epoch and horizon 10 epochs; they are fixed settings, not newly fitted gains. Genuine J1 has A = S and R = 0 in the deterministic score limit; stochastic spread and signed finite-ensemble correction are unavailable.\n\n'
    out+='The retained update combines three fresh parameter-space ConFIG family rows for State, Scale and PH, divided by the application’s own C0, with the multiplier-weighted gradient of the 3% member-MSE PI field constraint. Clipping and AdamW remain unchanged; there is no native backbone loss. Dense paired ground truth still supplies coherence and active field gradients. The 5% pooled-member-RMSE reporting allowance is a separate held-out decision criterion; the training objective and common frozen held-out observer have distinct roles.\n\n'
    out+='## Figure index\n\n'+''.join(f'- [Figure {i}: {text_value(page["alt"])}](#figure-{i})\n' for i,page in enumerate(pages,1))+'\n'
    out+='## Matched held-out measurements\n\n'
    out+=senseiver_age_comparison(senseiver)
    for lane in lanes:
        for endpoint in lane['endpoints']:
            out+=endpoint_text(lane,endpoint)
    out+=comparison_text(next(x['comparison'] for x in lanes if x['model']=='ffm'))
    out+='## Terminal TRAIN diagnostics\n\n'+''.join(diagnostic_text(lane) for lane in lanes)
    out+='## Training, engineering and cost\n\n'+manifest['decisions']['engineering'].strip()+'\n\n'
    out+=table(['Application','Saved family VJP executor'],[[lane['name'],lane['executor']] for lane in lanes])
    out+='Executor names come from each completed lane’s saved training configuration. The engineering disposition explains qualification and rejected attempts; their occupied-GPU costs are reported below when available.\n\n'
    rows=[]
    for lane in lanes:
        h=lane['history'];times=[x['wall_seconds'] for x in h['complete_epoch_times']]
        rows.append([lane['name'],h['raw_epochs'][-1]['epoch'],h['objective_condition_visits'],num(h['dataset_pass_equivalents']),
                     len(times),num(np.median(times)) if times else 'unavailable',num(h['complete_epoch_wall_seconds']) if times else 'unavailable'])
    out+=table(['Application','Terminal epoch','Objective visits','TRAIN8000 pass equivalents','Timed epochs','Median complete epoch (s)','Complete-epoch wall (s)'],rows)
    out+='Complete-epoch timing includes data wait and callbacks where recorded; device occupation and assessment CPU work are separate. The table includes inherited FFM history, and is not the newly occupied campaign GPU time.\n\n'
    rows=[]
    for lane in lanes:
        start = 1500 if lane['model'] == 'ffm' else 0
        timings = [x['wall_seconds'] for x in lane['history']['complete_epoch_times'] if x['epoch'] > start]
        rows.append([lane['name'], f'{start} to {lane["history"]["raw_epochs"][-1]["epoch"]}', len(timings),
                     num(np.median(timings)) if timings else 'unavailable', num(sum(timings)) if timings else 'unavailable'])
    out+=table(['Application','Round 12 epoch span','Timed complete epochs','Median complete epoch (s)','Complete-epoch wall (s)'],rows)
    out+='The Round 12 timing rows include only completed recorded epochs after the campaign boundaries; they exclude partial epochs, preparation, assessment and any lease overhead. Occupied GPU-hours, including failures, are reported separately below.\n\n'
    out+=table(['Recorded scope','Value','Evidence and interpretation'],[[r['measure'],num(r['value']) if isinstance(r.get('value'),(float,int)) else (r.get('value') or 'unavailable'),r['explanation']] for r in manifest['costs']])
    out+='## Figures\n\n'
    out+='Example panels use the selected checkpoint when its matched assessment is present; if the selected checkpoint is SOURCE or the retained FFM 1500 without a matching Round 12 assessment, they instead show the labeled terminal diagnostic. Conditions were selected from SOURCE before examining child outcomes.\n\n'
    for i,page in enumerate(pages,1):
        out+=f'### Figure {i}\n\n![{page["alt"]}]({page["png"]})\n\nFigure {i}. {page["caption"]} [PDF master]({page["pdf"]}).\n\n'
    out+='## Evidence and limits\n\n'
    if manifest.get('implementation_checks'):
        out+='The [implementation and checks note](evidence/Implementation_and_Checks.md) describes the executed command patterns, qualified configurations and completed checks, with local receipt locators.\n\n'
    for line in manifest.get('limitations',[]):out+=text_value(line)+'\n\n'
    out+='The [compact evidence index](evidence/index.json) binds artifact identities; DATA2 paths identify local evidence.\n'
    return out


def pdf_typesetting_round12(text):
    """Keep figures with captions and allocate room to the actual table contents."""
    lines = legacy._pdf_typesetting_markdown(text).splitlines(keepends=True)
    widths = {
        ('Application', 'Decision', 'Selected epoch', 'Trained terminal', 'Evidence and material costs'): (22, 14, 8, 8, 48),
        ('Field', 'Units', 'SOURCE member RMSE', 'Child member RMSE', 'RMSE ratio', 'Paired 95%', 'Ten-block 95%', '1.05'): (9, 11, 14, 14, 11, 17, 17, 7),
        ('Scale leaf', 'Fields', 'SOURCE weighted raw', 'Child weighted raw', 'Delta / Scale unit', 'Paired 95%', 'Ten-block 95%'): (14, 12, 13, 13, 12, 18, 18),
        ('PH component', 'Child - SOURCE / frozen PH unit', 'Paired 95%', 'Ten-block 95%'): (25, 20, 27, 28),
        ('Measure', '500', '1000', '2000', '1000 - 500', '2000 - 1000', '2000 - 500'): (30, 8, 8, 8, 15, 15, 16),
        ('Field', '1500 / SOURCE', '2000 / SOURCE', '2000 / 1500', 'RMSE 2000 - 1500', 'Paired ratio 95%', 'Ten-block ratio 95%'): (8, 11, 11, 11, 15, 22, 22),
        ('Recorded scope', 'Value', 'Evidence and interpretation'): (28, 14, 58),
    }
    for index, line in enumerate(lines[:-1]):
        if not line.strip().startswith('|'):
            continue
        header = tuple(cell.strip() for cell in line.strip().strip('|').split('|'))
        if header not in widths:
            continue
        separator = lines[index + 1].strip()
        cells = [cell.strip().strip(':') for cell in separator.strip('|').split('|')]
        if len(cells) != len(header) or any(not cell or set(cell) != {'-'} for cell in cells):
            raise ValueError('expected Markdown table separator after report header')
        lines[index + 1] = '|' + '|'.join('-' * width for width in widths[header]) + '|\n'
    return ''.join(lines)


def render(args):
    campaign=campaign_path(args.campaign);manifest=load(args.inputs)
    lanes=validate_manifest(manifest,campaign)
    output=args.output_dir.resolve(); scratch=args.scratch_dir.resolve()
    if not output.is_relative_to(campaign/'reports') or not scratch.is_relative_to(campaign/'cache'):
        raise ValueError('raw report belongs under campaign reports and render scratch under campaign cache')
    output.mkdir(parents=True,exist_ok=False);scratch.mkdir(parents=True,exist_ok=False)
    figures=output/'figures';evidence=output/'evidence';figures.mkdir();evidence.mkdir()
    checks_copy=copy_implementation_checks(manifest.get('implementation_checks'),evidence)
    pages=[];example_evidence={}
    for lane in lanes:
        tradeoff_page(lane,figures,pages)
        for endpoint in lane['endpoints']:
            field_page(lane,endpoint,figures,pages);ars_page(lane,endpoint,figures,pages)
            scale_leaf_page(lane,endpoint,figures,pages)
        if lane['comparison']:comparison_page(lane,figures,pages)
        history_figures(lane,figures,pages)
        example, _ = example_endpoint(lane); a=example['assessment']
        cases=example_cases(lane)
        example_evidence[lane['model']]=reconstruction_figures(lane,cases,a['field_order'],a['field_units'],figures,pages)
        donor=bound(example['baseline']['donor_spec'])
        task_overlay_figures(lane,cases,a['field_order'],a['field_units'],bound(donor['event']),
                             bound(donor['regional_task']),figures,pages)
    (output/'report.md').write_text(write_report(manifest,lanes,pages),encoding='utf-8')
    index={'schema':'car_round12_report_evidence_v1','status':'rendered_pending_visual_inspection',
        'manifest':ref(args.inputs),'renderer':ref(Path(__file__)),'test_locked':True,'additional_inference':False,
        'decisions':manifest['decisions'],'costs':manifest['costs'],'examples':example_evidence,'lanes':[],
        'implementation_checks':checks_copy,
        'figures':[{**page,'png_sha256':ref(output/page['png'])['sha256'],'pdf_sha256':ref(output/page['pdf'])['sha256']} for page in pages]}
    for lane in lanes:
        h=lane['history']
        index['lanes'].append({'model':lane['model'],'name':lane['name'],'training_result':lane['training_ref'],
            'saved_config':lane['training']['saved_config'],'family_vjp_executor':lane['executor'],
            'history_epoch':h['raw_epochs'][-1]['epoch'],'history':h['history'],'pi_journal':h['pi_journal'],
            'coupling':h['coupling'],'recording_definitions':h['recording_definitions'],
            'component_journal':h['component_journal'],'component_recording_definitions':h['component_recording_definitions'],
            'figure_selection':lane['selection_ref'],'assessments':[{'assessment':e['ref'],'position':e['position_ref'],
                'epoch':e['assessment']['epoch'],'source_checkpoint':e['assessment']['source_checkpoint'],
                'child_checkpoint':e['assessment']['child_checkpoint'],'source_banks':e['assessment']['source_banks'],
                'child_banks':e['assessment']['child_banks']} for e in lane['endpoints']],
            'accepted1500_comparison':lane['comparison_ref'],'train_diagnostic':lane['diagnostic_ref'],
            'prior_decision':lane['prior_decision_ref']})
    (evidence/'index.json').write_text(json.dumps(index,indent=2,allow_nan=False)+'\n')
    pdf_export.export_main_pdf(output/'report.md',cache_dir=scratch/'pdf',typesetting_transform=pdf_typesetting_round12,
                               markdown_format='markdown-implicit_figures')
    (output/'pdf_render_receipt.json').rename(scratch/'pdf_render_receipt.json')
    preview=scratch/'main_pdf_pages';preview.mkdir()
    old_report._preview_main(output/'report.pdf',output,preview)
    preview_index = output/'PAGE_PREVIEWS.md'
    preview_index.write_text(preview_index.read_text().replace('Round 11', 'Round 12'))
    index['report_markdown'] = ref(output/'report.md')
    index['report_pdf'] = ref(output/'report.pdf')
    (evidence/'index.json').write_text(json.dumps(index,indent=2,allow_nan=False)+'\n')
    old_report._validate_outputs(output)
    print(output/'report.pdf',flush=True)


def historical_triplet(item, block):
    result={}
    for i,term in enumerate(TERMS):
        d=item['candidate_minus_source']; b=block['candidate_minus_source']
        result[term]={'mean':d['mean'][i], 'interval_95':[d['interval_95'][0][i],d['interval_95'][1][i]],
                      'ten_block_interval_95':[b['interval_95'][0][i],b['interval_95'][1][i]]}
    return result


def smoke(args):
    """Exercise new plotters against only the actual, completed R11 evidence."""
    campaign=campaign_path(args.campaign);output=args.output_dir.resolve()
    if not output.is_relative_to(campaign/'cache'):
        raise ValueError('historical smoke must stay under campaign cache')
    data=load(args.historical_readout)
    if (data.get('schema')!='car_round11_learning_readout_v1' or data.get('status')!='completed'
            or data.get('test_locked') is not True):
        raise ValueError('completed R11 historical receipt required')
    chosen=next(x for x in data['endpoints'] if x['arm']=='Progressive100_MemberMSE03_BaseShape' and x['epoch']==1500)
    training=bound(chosen['training_result']);history=histories.training_history({'training':training,'epoch':1500})
    m=chosen['metrics'];b=chosen['block_sensitivity'];old_fields=m['field']
    def hist_arr(key,side):return [v[side][key] for v in old_fields]
    ratio={'point':[math.sqrt(v['member_ratio']) for v in old_fields],
        'interval_95':[[math.sqrt(v['member_ratio_interval_95'][j]) for v in old_fields] for j in range(2)],
        'ten_block_interval_95':[[math.sqrt(v['temporal_block_member_ratio_interval_95'][j]) for v in old_fields] for j in range(2)]}
    fs={'pooled_member_rmse_ratio':ratio}
    for key in ('member_mse','ensemble_mean_mse'):
        fs[key]={'source':hist_arr(key,'source'),'child':hist_arr(key,'candidate')}
    coherent={}
    for key,title in FAMILIES:
        if key == 'shape':
            title = 'PH Shape'
        d=m['families'][title]['candidate_minus_source'];bb=b['families'][title]['candidate_minus_source']
        coherent[key]={'paired_delta_frozen_unit':{'mean':d['mean'][2],
            'interval_95':[d['interval_95'][0][2],d['interval_95'][1][2]],
            'ten_block_interval_95':[bb['interval_95'][0][2],bb['interval_95'][1][2]]}}
    state=historical_triplet(m['families']['State'],b['families']['State'])
    expanded=historical_triplet(m['families']['Complete expanded Scale'],b['families']['Complete expanded Scale'])
    blocks={key:historical_triplet(value,b['components']['Scale blocks'][key]) for key,value in m['components']['Scale blocks'].items()}
    paired={}
    for kind in ('self','mutual'):
        paired[kind]={}
        for key,section in (('ph_ARS','PH Shape components'),('location_unit_matched_ARS',None)):
            item=m['components'][section][kind+'.total'] if section else m['position_by_kind'][kind]
            block=b['components'][section][kind+'.total'] if section else b['position_by_kind'][kind]
            d=item['candidate_minus_source'];bb=block['candidate_minus_source']
            paired[kind][key]={'mean':d['mean'],'interval_95':d['interval_95'],'ten_block_interval_95':bb['interval_95']}
    endpoint={'assessment':{'field_order':data['validation']['field_order'],'field_units':data['validation']['field_units'],
        'epoch':1500,'summary':{'fields':fs,'coherence':coherent,'state_components':state,
                                'complete_expanded_scale':expanded,'scale_blocks':blocks}},'position':{'paired':paired}}
    lane={'model':'ffm','name':'Historical R11 FFM epoch 1500 renderer qualification','history':history,'endpoints':[endpoint]}
    output.mkdir(parents=True,exist_ok=False);folder=output/'figures';folder.mkdir();pages=[]
    tradeoff_page(lane,folder,pages);field_page(lane,endpoint,folder,pages);ars_page(lane,endpoint,folder,pages)
    history_figures(lane,folder,pages)
    cases=old_report.example_cases(data,{'arm':chosen['arm'],'epoch':1500},extension_authorization=data['inputs']['extension_authorization'])
    for case in cases:case['epoch']=case['age']
    reconstruction_figures(lane,cases,data['validation']['field_order'],data['validation']['field_units'],folder,pages)
    task_overlay_figures(lane,cases,data['validation']['field_order'],data['validation']['field_units'],
                         bound(chosen['tasks']['definitions']['event']),bound(chosen['tasks']['definitions']['regional_task']),folder,pages)
    # Historical plots retain original unnormalized observer units; make this explicit in every caption and title.
    text='# Historical Round 11 renderer qualification\n\nThis is a CPU-only rendering test using the completed historical R11 FFM epoch 1500 receipt and prediction banks. It is not a Round 12 result or decision. Observer differences below use the historical receipt units. No model inference or new metric scoring was performed.\n\n'
    for i,page in enumerate(pages,1):
        text+=f'### Figure {i}\n\n![Historical {page["alt"]}]({page["png"]})\n\nFigure {i}. Historical R11 data only. {page["caption"]} [PDF master]({page["pdf"]}).\n\n'
    (output/'report.md').write_text(text,encoding='utf-8')
    scratch = output.parent / (output.name + '_render_scratch')
    scratch.mkdir(parents=True, exist_ok=False)
    pdf_export.export_main_pdf(output/'report.md',cache_dir=scratch/'pdf_cache',typesetting_transform=legacy._pdf_typesetting_markdown,
                               markdown_format='markdown-implicit_figures')
    preview=scratch/'pdf_pages';preview.mkdir();old_report._preview_main(output/'report.pdf',output,preview)
    old_report._validate_outputs(output)
    (output/'smoke_receipt.json').write_text(json.dumps({'schema':'car_round12_historical_renderer_smoke_v1',
        'status':'completed_pending_visual_inspection','historical_readout':ref(args.historical_readout),
        'historical_endpoint':chosen['receipt'],'figure_count':len(pages),'additional_inference':False,
        'publication':False,'created_unix':time.time()},indent=2)+'\n')
    print(output/'report.pdf',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='command',required=True)
    draft_parser=sub.add_parser('draft');draft_parser.add_argument('--campaign',type=Path,required=True);draft_parser.add_argument('--output',type=Path,required=True)
    render_parser=sub.add_parser('render')
    for name in ('campaign','inputs','output-dir','scratch-dir'):render_parser.add_argument('--'+name,type=Path,required=True)
    smoke_parser=sub.add_parser('smoke')
    for name in ('campaign','historical-readout','output-dir'):smoke_parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args();{'draft':draft,'render':render,'smoke':smoke}[args.command](args)


if __name__=='__main__':main()
