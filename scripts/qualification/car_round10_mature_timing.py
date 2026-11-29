#!/usr/bin/env python3
"""Measure a real one-epoch PH and full-location action on the same device.

Only the Shape evaluation cursor is shifted to age 100 for this disposable
fixture. The model, Adam, sampler and PI start fresh at SOURCE: this is timing,
not a learned mature checkpoint or scientific efficacy evidence.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

CODE = Path(__file__).resolve().parents[2]
ROOT = Path(os.environ.get('CAR_REPO_ROOT', CODE)).resolve()
sys.path[:0] = [str(CODE/'src'), str(CODE)]
from phycoflow_reconstruction.evaluation.adaptive_campaign import atomic_json, digest


def worker(args):
    import torch
    import yaml

    from phycoflow_reconstruction.coherence.shape_compute import resolve_shape_mixture
    from phycoflow_reconstruction.training.post_training import run_post_training
    from phycoflow_reconstruction.training.run_store import load_project_checkpoint
    from phycoflow_reconstruction.training.scalable_runtime import ScalableRuntime
    from scripts.qualification.car_round10_production_resume import validate_recipe

    cfg = yaml.safe_load(args.config.read_text())
    validate_recipe(cfg)
    cfg['runtime']['device'] = args.device
    cfg['output']['experiment_name'] = f'coherence_adaptive_repair/round_10/runs/qualification/{args.name}'
    mixture = cfg['coherence']['scalable_anchored_coherence']['shape_mixture']
    original = ScalableRuntime._score
    resolved = []
    def shifted(self, name, family, prediction, reference, coordinates, context, batch):
        if name != 'topology':
            return original(self, name, family, prediction, reference, coordinates, context, batch)
        before = self.step
        try:
            self.step = before + 100*self.steps_per_epoch
            selected = resolve_shape_mixture(self.shape_mixture, step=self.step,
                                             steps_per_epoch=self.steps_per_epoch)
            if selected['effective_location_coefficient'] != float(mixture['location_coefficient']):
                raise ValueError('cursor shift did not reach the full location mixture')
            resolved.append({'actual_action': before, 'evaluated_shape_age': self.step/self.steps_per_epoch,
                             'effective_location_coefficient': selected['effective_location_coefficient']})
            return original(self, name, family, prediction, reference, coordinates, context, batch)
        finally:
            self.step = before
    ScalableRuntime._score = shifted
    torch.set_num_threads(4)
    started = time.time()
    stop_at = float(os.environ['CAR_ROUND10_LEASE_STOP_AT'])
    try:
        run = run_post_training(cfg, case_dir=ROOT/'cases/turbulent_combustion', resume=None,
            budget_stop_requested=lambda step, _: step >= 12 or time.time() >= stop_at,
            capture_score_components=False)
    finally:
        ScalableRuntime._score = original
    checkpoint = load_project_checkpoint(run/'checkpoints/last.pt')
    timing_rows = [json.loads(row) for row in (run/'logs/epoch_timing.jsonl').read_text().splitlines() if row.strip()]
    timing = next((row for row in timing_rows if row.get('epoch') == 1 and row.get('complete_epoch_duration')), None)
    action_rows = [json.loads(row) for row in (run/'metrics/lr_warmup_updates.jsonl').read_text().splitlines() if row.strip()]
    journal = [json.loads(row) for row in (run/'logs/epoch_calibrated_pi_updates.jsonl').read_text().splitlines() if row.strip()]
    if (checkpoint['global_step'] != 12 or len(journal) != 12 or len(action_rows) != 12 or timing is None
            or not set(range(12)).issubset({entry['actual_action'] for entry in resolved})):
        raise ValueError('one completely timed reporting epoch and PI feedback records required')
    active_constraints = sum(float(row.get('constraint_gradient_norm') or 0) > 0 for row in action_rows)
    atomic_json(args.output, {'schema': 'car_round10_full_location_timing_v1', 'status': 'completed',
        'qualified_active_feedback': active_constraints > 0,
        'name': args.name, 'config': {'path': str(args.config.resolve()), 'sha256': digest(args.config)},
        'run_dir': str(run), 'scope': 'fresh SOURCE reset; only Shape cursor shifted by 100 epochs; not mature learned efficacy',
        'declared_location_coefficient': mixture['location_coefficient'], 'shape_score_calls': resolved,
        'completed_epochs': 1, 'accepted_actions': checkpoint['global_step'],
        'epoch_wall_seconds': timing['wall_seconds'], 'epoch_train_seconds': timing['train_seconds'],
        'epoch_timing': timing, 'actions_with_nonzero_constraint_gradient': active_constraints,
        'constraint_scope': 'actual nonzero feedback actions; zero initial multipliers need not engage the first action',
        'whole_worker_seconds': time.time()-started, 'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
        'peak_reserved_bytes': torch.cuda.max_memory_reserved(), 'device': args.device,
        'pi_journal': {'path': str((run/'logs/epoch_calibrated_pi_updates.jsonl').resolve()),
                       'sha256': digest(run/'logs/epoch_calibrated_pi_updates.jsonl'), 'rows': len(journal)},
        'test_locked': True})


def orchestrate(args):
    if not os.environ.get('CAR_ROUND10_LEASE_TOKEN'):
        raise ValueError('timing requires a Round 10 preparation lease')
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.time()
    receipt = {'schema': 'car_round10_matched_timing_v1', 'status': 'failed',
               'device': args.device, 'lease_token': os.environ['CAR_ROUND10_LEASE_TOKEN'],
               'start_unix': started, 'test_locked': True, 'workers': []}
    try:
        for label, config in (('BaseShape_FullMixture', args.base_config),
                              ('SpatialShape_FullMixture', args.spatial_config)):
            output = args.output/f'{label}.json'
            command = [sys.executable, str(Path(__file__).resolve()), '--worker', '--config', str(config),
                '--output', str(output), '--name', f'{args.name}_{label}', '--device', args.device]
            with (args.output/f'{label}.log').open('x') as log:
                subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
            result = json.loads(output.read_text())
            if result.get('status') != 'completed' or not result.get('qualified_active_feedback'):
                raise ValueError('timing worker did not establish active field feedback')
            receipt['workers'].append({'path': str(output.resolve()), 'sha256': digest(output)})
        receipt['status'] = 'completed'
    except BaseException as exc:
        receipt.update(error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        receipt.update(end_unix=time.time(), wall_seconds=time.time()-started)
        atomic_json(args.output/'receipt.json', receipt)
    print(args.output/'receipt.json', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-config', type=Path)
    parser.add_argument('--spatial-config', type=Path)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--name', required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--worker', action='store_true')
    args = parser.parse_args()
    if args.worker and args.config is None:
        parser.error('worker requires --config')
    if not args.worker and (args.base_config is None or args.spatial_config is None):
        parser.error('matched timing requires --base-config and --spatial-config')
    (worker if args.worker else orchestrate)(args)


if __name__ == '__main__':
    main()
