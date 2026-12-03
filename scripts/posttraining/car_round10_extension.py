#!/usr/bin/env python3
"""Bind the authorized Round 10 continuations to their immutable 500 states.

The original recipe and matrix stay intact.  A separate execution declaration
and matrix extend only the runtime endpoint; device choice remains external.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from copy import deepcopy
from pathlib import Path

import yaml

CODE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(CODE / 'src'), str(CODE)]
from phycoflow_reconstruction.evaluation.adaptive_campaign import (
    _capsule_inventory,
    digest,
    immutable_json,
)


def ref(path):
    path = Path(path).resolve(strict=True)
    return {'path': str(path), 'sha256': digest(path)}


def checked(item):
    path = Path(item['path']).resolve(strict=True)
    if ref(path) != item:
        raise ValueError(f'bound extension input changed: {path}')
    return path


def _inside(path, parent, label):
    path = Path(path).resolve(strict=True)
    if not path.is_relative_to(parent):
        raise ValueError(f'{label} is outside the campaign')
    return path


def _preservation(path, arm, parent, run):
    value = json.loads(Path(path).read_text())
    if (value.get('schema') != 'car_round10_epoch500_preresume_preservation_v1'
            or value.get('status') != 'completed' or value.get('test_locked') is not True
            or value.get('arm') != arm or value.get('run_dir') != str(run)
            or value.get('training_result') != parent['training_result']
            or value.get('literal_checkpoint') != parent['checkpoint']
            or value.get('saved_config') != parent['saved_config']
            or value.get('last_checkpoint_before_resume', {}).get('sha256') != parent['checkpoint']['sha256']):
        raise ValueError('500 preservation bundle does not match the authorized parent')
    checked(value['closed_500_history'])
    expected = {'run_manifest.json', 'resolved_config.yaml', 'artifacts/global_distribution_family.pt',
                'artifacts/multiscale_spectrum_family.pt', 'artifacts/topology_family.pt'}
    copies = value.get('copies', [])
    if len(copies) != len(expected) or {entry.get('relative_path') for entry in copies} != expected:
        raise ValueError('500 preservation bundle lacks the manifest, config or family artifacts')
    for entry in copies:
        preserved = checked(entry['preserved'])
        if (entry['source']['path'] != str(run / entry['relative_path'])
                or entry['source']['sha256'] != entry['preserved']['sha256']
                or not preserved.is_relative_to(Path(path).parent)):
            raise ValueError('500 preservation copy differs from its recorded source')
    return value


def _parent(campaign, arm, authorization_path, trajectory_path):
    """Validate the closed original matrix, recipe and 500-state lineage."""
    authorization_path = _inside(authorization_path, campaign / 'operations', 'authorization')
    authorization = json.loads(authorization_path.read_text())
    parent = authorization.get('parents', {}).get(arm, {})
    if (authorization.get('schema') != 'car_round10_user_authorized_dual_extension_v1'
            or authorization.get('test_locked') is not True
            or authorization.get('scientific_definitions_changed') is not False
            or authorization.get('inclusive_gpu_hour_cap') != 64
            or parent.get('start_epoch') != 500 or parent.get('target_epoch') != 1000
            or parent.get('start_global_step') != 6000 or parent.get('target_global_step') != 12000):
        raise ValueError('authorized exact 500 to 1000 continuation required')
    checked(authorization['authorization'])
    trajectory_path = _inside(trajectory_path, campaign / 'operations/trajectories' / arm, 'trajectory')
    trajectory = json.loads(trajectory_path.read_text())
    matrix_path = checked(parent['original_matrix'])
    if matrix_path.parent != campaign / 'configs':
        raise ValueError('original matrix is outside campaign configs')
    matrix = json.loads(matrix_path.read_text())
    if (matrix.get('schema') != 'car_round10_run_matrix_v1' or matrix.get('test_locked') is not True
            or matrix.get('steps_per_epoch') != 12 or matrix.get('validation_count') != 100
            or matrix.get('validation_members') != 4 or set(matrix.get('arms', {})) != {arm}
            or matrix['arms'][arm].get('initial_age') != 0
            or matrix['arms'][arm].get('final_age') != 500
            or matrix.get('checkpoint_ages') != [100, 300, 500]):
        raise ValueError('original 500 matrix differs from the authorized parent')
    config_ref = matrix['arms'][arm]['config']
    config_path = checked(config_ref)
    if config_path.parent != campaign / 'configs':
        raise ValueError('original scientific configuration is outside campaign configs')
    recipe_path = campaign / 'configs' / f'{arm}.json'
    recipe = json.loads(recipe_path.read_text())
    if (recipe.get('schema') != 'car_round10_recipe_v1' or recipe.get('name') != arm
            or recipe.get('config') != config_ref or recipe.get('test_locked') is not True
            or recipe.get('maximum_authorized_endpoint_epoch') != 1000):
        raise ValueError('original recipe does not bind this continuation')
    result_path = checked(parent['training_result'])
    result = json.loads(result_path.read_text())
    checkpoint = checked(parent['checkpoint'])
    saved_config = checked(parent['saved_config'])
    run = _inside(parent['run_dir'], campaign / 'runs/formal' / arm, 'parent run')
    if (result.get('schema') != 'car_round10_training_result_v1' or result.get('arm') != arm
            or result.get('target_epoch') != 500 or result.get('global_step') != 6000
            or result.get('target_reached') is not True or result.get('test_locked') is not True
            or result.get('run_dir') != str(run) or result.get('matrix') != parent['original_matrix']
            or result.get('prepared_config') != config_ref or result.get('checkpoint') != parent['checkpoint']
            or result.get('saved_config') != parent['saved_config']
            or saved_config != run / 'resolved_config.yaml'
            or not checkpoint.is_relative_to(run / 'checkpoints')):
        raise ValueError('terminal 500 training result differs from authorized parent')
    milestone = trajectory.get('milestones', {}).get('500', {})
    if (trajectory.get('schema') != 'car_round10_trajectory_v1'
            or trajectory.get('arm') != arm or trajectory.get('status') != 'completed'
            or trajectory.get('completed_age') != 500 or trajectory.get('test_locked') is not True
            or trajectory.get('run_dir') != str(run) or trajectory.get('matrix') != parent['original_matrix']
            or milestone.get('checkpoint') != parent['checkpoint']
            or milestone.get('training_result') != parent['training_result']
            or trajectory.get('latest_checkpoint', {}).get('sha256') != parent['checkpoint']['sha256']):
        raise ValueError('completed 500 trajectory differs from authorized parent')
    saved, prepared = yaml.safe_load(saved_config.read_text()), yaml.safe_load(config_path.read_text())
    expected, actual = deepcopy(prepared), deepcopy(saved)
    expected['runtime'].pop('device', None)
    actual['runtime'].pop('device', None)
    if (expected != actual or saved['optimization'].get('epochs') != 500
            or saved['runtime'].get('plot_every_steps') != 10):
        raise ValueError('saved original science or 10-epoch recording cadence changed')
    return authorization, parent, matrix, recipe_path, run


def prepare(campaign, arm, authorization_path, trajectory_path, preservation_path, code_root):
    """Create immutable artifacts after the execution capsule has been frozen."""
    campaign = Path(campaign).resolve(strict=True)
    if not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]+', arm):
        raise ValueError('a descriptive arm name is required')
    _authorization, parent, matrix, recipe_path, run = _parent(
        campaign, arm, authorization_path, trajectory_path)
    preservation_path = _inside(preservation_path, campaign / 'operations', '500 preservation')
    _preservation(preservation_path, arm, parent, run)
    code_root = _inside(code_root, campaign / 'sources/code', 'code capsule')
    inventory = _capsule_inventory(code_root)
    for name in ('scripts/posttraining/run_car_round10.py', 'scripts/posttraining/car_round10_extension.py',
                 'scripts/posttraining/lease_car_round10.py', 'scripts/posttraining/assess_car_round10.py',
                 'src/phycoflow_reconstruction/training/post_training.py'):
        if name not in inventory:
            raise ValueError(f'execution capsule does not contain {name}')
    if ref(run / 'checkpoints/last.pt')['sha256'] != parent['checkpoint']['sha256']:
        raise ValueError('initial rolling checkpoint differs from the immutable 500 endpoint')
    execution_path = campaign / 'configs' / f'Extension1000_{arm}.json'
    matrix_path = campaign / 'configs' / f'run_matrix_Extension1000_{arm}.json'
    receipt_path = campaign / 'operations' / f'Extension1000_{arm}.json'
    execution = {'schema': 'car_round10_extension_config_v1', 'arm': arm,
        'original_scientific_config': matrix['arms'][arm]['config'],
        'start_epoch': 500, 'execution_end_epoch': 1000, 'steps_per_epoch': 12,
        'loss_curve_interval_epochs': 10, 'test_locked': True}
    extended = deepcopy(matrix)
    extended['arms'][arm]['final_age'] = 1000
    extended['checkpoint_ages'] = [100, 300, 500, 1000]
    immutable_json(execution_path, execution)
    immutable_json(matrix_path, extended)
    receipt = {'schema': 'car_round10_extension_v1', 'arm': arm,
        'authorization': ref(authorization_path), 'original_matrix': parent['original_matrix'],
        'original_recipe': ref(recipe_path), 'original_trajectory': ref(trajectory_path),
        'original_training_result': parent['training_result'], 'original_checkpoint': parent['checkpoint'],
        'original_saved_config': parent['saved_config'], 'preservation': ref(preservation_path),
        'extension_config': ref(execution_path), 'extension_matrix': ref(matrix_path),
        'execution_code': ref(code_root / 'execution_receipt.json'), 'run_dir': str(run),
        'initial_age': 500, 'final_age': 1000, 'steps_per_epoch': 12, 'test_locked': True}
    immutable_json(receipt_path, receipt)
    validate(campaign, arm, matrix_path, receipt_path, code_root=code_root)
    return receipt_path


def validate(campaign, arm, matrix_path, receipt_path, *, code_root=CODE):
    """Validate immutable bindings without requiring the rolling cursor to stay at 500."""
    campaign = Path(campaign).resolve(strict=True)
    receipt_path = _inside(receipt_path, campaign / 'operations', 'extension receipt')
    receipt = json.loads(receipt_path.read_text())
    if (receipt.get('schema') != 'car_round10_extension_v1' or receipt.get('arm') != arm
            or receipt.get('initial_age') != 500 or receipt.get('final_age') != 1000
            or receipt.get('steps_per_epoch') != 12 or receipt.get('test_locked') is not True):
        raise ValueError('invalid extension receipt')
    authorization_path = checked(receipt['authorization'])
    trajectory_path = checked(receipt['original_trajectory'])
    _, parent, original, recipe_path, run = _parent(campaign, arm, authorization_path, trajectory_path)
    if (receipt.get('original_matrix') != parent['original_matrix']
            or receipt.get('original_training_result') != parent['training_result']
            or receipt.get('original_checkpoint') != parent['checkpoint']
            or receipt.get('original_saved_config') != parent['saved_config']
            or receipt.get('original_recipe') != ref(recipe_path) or receipt.get('run_dir') != str(run)):
        raise ValueError('extension does not bind the authorized parent')
    _preservation(checked(receipt['preservation']), arm, parent, run)
    execution = json.loads(checked(receipt['extension_config']).read_text())
    expected_execution = {'schema': 'car_round10_extension_config_v1', 'arm': arm,
        'original_scientific_config': original['arms'][arm]['config'],
        'start_epoch': 500, 'execution_end_epoch': 1000, 'steps_per_epoch': 12,
        'loss_curve_interval_epochs': 10, 'test_locked': True}
    if execution != expected_execution:
        raise ValueError('runtime extension declaration changed scientific content')
    matrix_path = Path(matrix_path).resolve(strict=True)
    if ref(matrix_path) != receipt['extension_matrix'] or matrix_path.parent != campaign / 'configs':
        raise ValueError('extension matrix differs from the receipt')
    extended = deepcopy(original)
    extended['arms'][arm]['final_age'] = 1000
    extended['checkpoint_ages'] = [100, 300, 500, 1000]
    if json.loads(matrix_path.read_text()) != extended:
        raise ValueError('extension matrix differs beyond its declared endpoint')
    code_root = Path(code_root).resolve(strict=True)
    if ref(code_root / 'execution_receipt.json') != receipt['execution_code']:
        raise ValueError('worker does not use the extension execution capsule')
    _capsule_inventory(code_root)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign', type=Path, required=True)
    parser.add_argument('--arm', required=True)
    parser.add_argument('--authorization', type=Path, required=True)
    parser.add_argument('--trajectory', type=Path, required=True)
    parser.add_argument('--preservation', type=Path, required=True)
    parser.add_argument('--code-root', type=Path, required=True)
    args = parser.parse_args()
    print(prepare(args.campaign, args.arm, args.authorization, args.trajectory,
                  args.preservation, args.code_root), flush=True)


if __name__ == '__main__':
    main()
