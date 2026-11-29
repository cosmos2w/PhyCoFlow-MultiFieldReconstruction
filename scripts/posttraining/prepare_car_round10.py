#!/usr/bin/env python3
"""Prepare the two Round 10 recipes from immutable Round 9 configurations.

The Base recipe can be frozen independently; the Spatial recipe is frozen only
from a completed TRAIN800 alpha calibration. This command never uses a GPU.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(CODE / 'src'), str(CODE)]
import yaml

from phycoflow_reconstruction.config.validate import validate_config
from phycoflow_reconstruction.evaluation.adaptive_campaign import atomic_json, digest
from phycoflow_reconstruction.training.source import source_checkpoint_path

BASE = 'Progressive100_BaseShape'
SPATIAL = 'Progressive100_PH_Preserving_SpatialShape'


def ref(path):
    path = Path(path).resolve(strict=True)
    return {'path': str(path), 'sha256': digest(path)}


def check(item):
    if ref(item['path']) != item:
        raise ValueError(f"immutable input changed: {item['path']}")
    return Path(item['path'])


def scientific_refs(cfg):
    scalable = cfg['coherence']['scalable_anchored_coherence']
    refs = {'source_checkpoint': ref(source_checkpoint_path(cfg)),
            'source_snapshot': ref(cfg['source']['snapshot_receipt']),
            'training_law': cfg['optimization']['multitask']['fidelity_budget']['reference_artifact'],
            'common_prefit': scalable['common_prefit'], 'bank': scalable['adaptive']['bank_artifact'],
            'common_core': {'path': scalable['common_core']['path'], 'sha256': scalable['common_core']['sha256']},
            'source_panel': {'path': scalable['common_core']['source_panel_path'],
                             'sha256': scalable['common_core']['source_panel_sha256']},
            **{f'family_{k}': v for k, v in cfg['coherence']['frozen_family_artifacts'].items()}}
    if 'position_artifact' in scalable:
        refs['position_artifact'] = scalable['position_artifact']
    for item in refs.values():
        check(item)
    return refs


def configured(campaign, kind, *, alpha=None):
    matrix_path = campaign.parent.parent / 'round_9/configs/run_matrix.json'
    matrix = json.loads(matrix_path.read_text())
    previous = 'ProgressiveBudget_BaseShape' if kind == BASE else 'ProgressiveBudget_SpatialShape'
    old = check(matrix['arms'][previous]['config'])
    cfg = yaml.safe_load(old.read_text())
    budget = cfg['optimization']['multitask']['fidelity_budget']
    if (budget['metric'] != 'physical_member_mse_model_units' or budget['relative_increase'] != .1
            or cfg['optimization']['batch_size'] != 64 or cfg['optimization']['steps_per_epoch'] != 12
            or cfg['optimization']['train_fraction'] != 1.0 or cfg['optimization']['sampling'] != 'full_pass'
            or cfg['coherence']['compute_budget']['batch_size'] != 64
            or cfg['optimization']['lr_warmup']['epochs'] != 50):
        raise ValueError('historical training contract does not match Round 10')
    control = cfg['optimization']['multitask']['external_policy']['lagrangian']
    control['control_schedule'] = 'epoch_smoothstep'
    control['control_release_epochs'] = 100
    cfg['runtime']['plot_every_steps'] = 10
    cfg['checkpointing'].update(every_epochs=25, epochs=[50, 100, 300, 500], panel_milestones_only=True)
    cfg['output']['experiment_name'] = f'coherence_adaptive_repair/round_10/runs/formal/{kind}'
    cfg['coherence']['scalable_anchored_coherence']['reference_seed'] = 47
    if kind == SPATIAL and (alpha is None or not math.isfinite(alpha) or not 0 < alpha <= 1):
        raise ValueError('positive finite TRAIN-calibrated alpha required')
    cfg['coherence']['scalable_anchored_coherence']['shape_mixture'] = {
        'version': 'ph_location_epoch_smoothstep_v1', 'ph_coefficient': 1.0,
        'location_coefficient': float(alpha) if kind == SPATIAL else 0.0, 'ramp_epochs': 100.0}
    validate_config(cfg)
    return cfg, old, matrix_path


def write_recipe(campaign, kind, cfg, old, matrix, calibration=None):
    path = campaign / 'configs' / f'{kind}.yaml'
    with path.open('x') as stream:
        yaml.safe_dump(cfg, stream, sort_keys=False)
    receipt = {'schema': 'car_round10_recipe_v1', 'name': kind, 'config': ref(path),
        'historical_config': ref(old), 'historical_matrix': ref(matrix), 'scientific_inputs': scientific_refs(cfg),
        'initial_age': 0, 'planned_endpoint_epoch': 500, 'maximum_authorized_endpoint_epoch': 1000,
        'training_seed': 47, 'reference_seed': 47, 'steps_per_epoch': 12,
        'condition_visits_per_epoch': 768, 'dataset_pass_equivalents_per_epoch': .096,
        'calibration': calibration, 'test_locked': True}
    atomic_json(campaign / 'configs' / f'{kind}.json', receipt)
    # Separate immutable matrices allow Base to qualify and run while Spatial
    # calibration finishes, without mutating a training-result identity.
    shape = 'BaseShape' if kind == BASE else 'SpatialShape'
    matrix = {'schema': 'car_round10_run_matrix_v1', 'arms': {kind: {
        'config': ref(path), 'shape': shape, 'initial_age': 0, 'final_age': 500}},
        'steps_per_epoch': 12, 'validation_count': 100, 'validation_members': 4,
        'checkpoint_ages': [100, 300, 500], 'test_locked': True}
    atomic_json(campaign / 'configs' / ('run_matrix_base.json' if kind == BASE else 'run_matrix_spatial.json'), matrix)
    print(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign', type=Path, required=True)
    sub = parser.add_subparsers(dest='action', required=True)
    sub.add_parser('base')
    sub.add_parser('calibration-config')
    spatial = sub.add_parser('spatial')
    spatial.add_argument('--calibration', type=Path, required=True)
    args = parser.parse_args()
    campaign = args.campaign.resolve(strict=True)
    if not campaign.is_relative_to(Path('/data2/wanglz/PhyCoFlow-MultiFieldReconstruction').resolve(strict=True)):
        raise ValueError('campaign must be under DATA2')
    if args.action == 'base':
        cfg, old, matrix = configured(campaign, BASE)
        write_recipe(campaign, BASE, cfg, old, matrix)
    elif args.action == 'calibration-config':
        cfg, old, matrix = configured(campaign, SPATIAL, alpha=1.0)
        cfg['output']['experiment_name'] = 'coherence_adaptive_repair/round_10/runs/qualification/AlphaCalibration'
        path = campaign / 'configs/AlphaCalibration.yaml'
        with path.open('x') as stream:
            yaml.safe_dump(cfg, stream, sort_keys=False)
        atomic_json(campaign / 'configs/AlphaCalibration.json', {'schema': 'car_round10_calibration_config_v1',
            'config': ref(path), 'historical_config': ref(old), 'historical_matrix': ref(matrix),
            'scientific_inputs': scientific_refs(cfg), 'test_locked': True})
        print(path)
    else:
        calibration = json.loads(args.calibration.read_text())
        if (calibration.get('schema') != 'car_round10_alpha_calibration_v1'
                or calibration.get('status') != 'completed' or calibration.get('test_locked') is not True
                or calibration.get('sample_count') != 800 or calibration.get('batch_sizes') != [64]*12+[32]
                or calibration.get('parameter_vjp_count') != 26
                or calibration.get('config') != ref(campaign / 'configs/AlphaCalibration.yaml')):
            raise ValueError('complete bound TRAIN800 alpha calibration is required')
        cfg, old, matrix = configured(campaign, SPATIAL, alpha=float(calibration['alpha']))
        write_recipe(campaign, SPATIAL, cfg, old, matrix, calibration=ref(args.calibration))


if __name__ == '__main__':
    main()
