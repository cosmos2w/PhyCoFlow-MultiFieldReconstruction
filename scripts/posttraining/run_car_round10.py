#!/usr/bin/env python3
"""Train or resume one Round 10 arm to a declared review or recovery age.

Run under an inclusive Round 10 GPU lease. A resume reloads the run's saved
configuration and full state; it never rewrites old logs or refits alpha.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import sys
import time
from copy import deepcopy
from pathlib import Path

CODE = Path(__file__).resolve().parents[2]
ROOT = Path(os.environ.get('CAR_REPO_ROOT', CODE)).resolve()
sys.path[:0] = [str(CODE / 'src'), str(CODE)]
from phycoflow_reconstruction.evaluation.adaptive_campaign import atomic_json, digest
from scripts.posttraining.run_car_round9 import (
    arm_writer,
    execution_environment,
    preserve_checkpoint,
)
from scripts.posttraining.car_round10_extension import validate as validate_extension


def ref(path):
    path = Path(path).resolve(strict=True)
    return {'path': str(path), 'sha256': digest(path)}


def extension_start(campaign, arm, extension_path, matrix_path, resume, recovery_path, checkpoint_step):
    """Admit the literal 500 state or a recorded paused extension state."""
    extension = validate_extension(campaign, arm, matrix_path, extension_path)
    if resume is None or str(resume) != extension['run_dir']:
        raise ValueError('extension must resume the authorized original run')
    if recovery_path is None:
        parent_checkpoint = extension['original_checkpoint']
        expected_step = 6000
        prior_result = None
    else:
        recovery_path = recovery_path.resolve(strict=True)
        if not recovery_path.is_relative_to(campaign / 'operations'):
            raise ValueError('recovery result must belong to campaign operations')
        prior_result = json.loads(recovery_path.read_text())
        original_matrix = json.loads(Path(extension['original_matrix']['path']).read_text())
        if (prior_result.get('schema') != 'car_round10_training_result_v1'
                or prior_result.get('arm') != arm or prior_result.get('run_dir') != str(resume)
                or prior_result.get('target_epoch') != 1000 or prior_result.get('target_reached') is not False
                or prior_result.get('disposition') != 'budget_paused'
                or prior_result.get('matrix') != ref(matrix_path)
                or prior_result.get('extension_receipt') != ref(extension_path)
                or prior_result.get('prepared_config') != original_matrix['arms'][arm]['config']
                or prior_result.get('saved_config') != extension['original_saved_config']
                or prior_result.get('test_locked') is not True):
            raise ValueError('recovery result does not bind this paused extension')
        expected_step = prior_result.get('global_step')
        if type(expected_step) is not int or not 6000 < expected_step < 12000:
            raise ValueError('recovery result must contain a partial extension cursor')
        parent_checkpoint = prior_result['checkpoint']
        checkpoint_path = Path(parent_checkpoint['path']).resolve(strict=True)
        if not checkpoint_path.is_relative_to(resume / 'checkpoints') or ref(checkpoint_path) != parent_checkpoint:
            raise ValueError('preserved partial checkpoint changed or is outside the run')
    if checkpoint_step != expected_step or ref(resume / 'checkpoints/last.pt')['sha256'] != parent_checkpoint['sha256']:
        raise ValueError('rolling checkpoint differs from the declared extension start; inspect recovery state')
    return extension, parent_checkpoint, ref(recovery_path) if recovery_path else None


def run(args):
    import torch
    import yaml

    from phycoflow_reconstruction.training.post_training import run_post_training
    from phycoflow_reconstruction.training.run_store import config_digest, load_project_checkpoint

    campaign = args.campaign.resolve(strict=True)
    token = os.environ.get('CAR_ROUND10_LEASE_TOKEN')
    if not token:
        raise ValueError('training requires an inclusive Round 10 lease')
    matrix_path = args.matrix.resolve(strict=True)
    if matrix_path.parent != campaign / 'configs':
        raise ValueError('matrix must reside in this campaign configs directory')
    matrix = json.loads(matrix_path.read_text())
    if (matrix.get('schema') != 'car_round10_run_matrix_v1' or matrix.get('test_locked') is not True
            or matrix.get('steps_per_epoch') != 12 or args.arm not in matrix.get('arms', {})):
        raise ValueError('Round 10 immutable matrix and declared arm required')
    declaration = matrix['arms'][args.arm]
    cfg_path = Path(declaration['config']['path']).resolve(strict=True)
    if ref(cfg_path) != declaration['config']:
        raise ValueError('prepared configuration changed')
    cfg = yaml.safe_load(cfg_path.read_text())
    extension_path = args.extension_receipt.resolve(strict=True) if args.extension_receipt else None
    if extension_path:
        if args.stop_epoch != 1000 or declaration['final_age'] != 1000:
            raise ValueError('authorized extension requires the declared epoch 1000 endpoint')
    elif args.stop_epoch not in (50, 100, 300, 500) or args.stop_epoch > declaration['final_age']:
        raise ValueError('a declared Round 10 milestone through 500 is required')
    if args.recovery_result and not extension_path:
        raise ValueError('an extension recovery result requires its extension receipt')
    if args.result.exists() or not args.result.resolve().is_relative_to(campaign / 'operations'):
        raise ValueError('training result must be a new file inside campaign operations')
    with arm_writer(campaign, args.arm):
        start_step = 0
        if args.resume is not None:
            resume = args.resume.resolve(strict=True)
            if not resume.is_relative_to(campaign / 'runs/formal' / args.arm):
                raise ValueError('resume must use the same campaign-owned arm')
            saved = yaml.safe_load((resume/'resolved_config.yaml').read_text())
            expected, actual = deepcopy(cfg), deepcopy(saved)
            expected['runtime'].pop('device', None)
            actual['runtime'].pop('device', None)
            if expected != actual:
                raise ValueError('saved scientific configuration differs from frozen recipe')
            cfg = saved
            start_step = int(load_project_checkpoint(resume/'checkpoints/last.pt')['global_step'])
        else:
            resume = None
            name = cfg['output']['experiment_name']
            output = (ROOT/'cases/turbulent_combustion/runs'/name).resolve()
            if not output.is_relative_to(campaign/'runs/formal'/args.arm):
                raise ValueError('configured output is outside the declared campaign arm')
            if output.exists() and any(output.iterdir()):
                raise ValueError('arm already has a run; resume its saved state')
        extension = start_checkpoint = recovery_result = None
        if extension_path:
            extension, start_checkpoint, recovery_result = extension_start(
                campaign, args.arm, extension_path, matrix_path, resume, args.recovery_result, start_step)
        elif declaration['final_age'] > 500:
            raise ValueError('a beyond-500 matrix requires its immutable extension receipt')
        if start_step >= args.stop_epoch*12:
            raise ValueError('requested milestone has already been reached')
        original_config = ref(resume/'resolved_config.yaml') if extension else None
        manifest_config_hash = (json.loads((resume/'run_manifest.json').read_text())['config_sha256']
                                if extension else None)
        if extension and (original_config != extension['original_saved_config']
                          or config_digest(cfg) != manifest_config_hash):
            raise ValueError('extension must preserve saved config bytes and manifest config identity')
        cfg['runtime']['device'] = args.device
        requested = False
        def stop_signal(_sig, _frame):
            nonlocal requested
            requested = True
        signal.signal(signal.SIGTERM, stop_signal)
        signal.signal(signal.SIGINT, stop_signal)
        stop_at = float(os.environ['CAR_ROUND10_LEASE_STOP_AT'])
        def should_stop(step, _run):
            return requested or step >= args.stop_epoch*12 or time.time() >= stop_at
        torch.set_num_threads(4)
        started = time.time()
        extra = {'execution_end_epoch': 1000} if extension else {}
        run_dir = run_post_training(cfg, case_dir=ROOT/'cases/turbulent_combustion', resume=resume,
            budget_stop_requested=should_stop, capture_score_components=True, **extra)
        if extension and (ref(run_dir/'resolved_config.yaml') != original_config
                or json.loads((run_dir/'run_manifest.json').read_text())['config_sha256'] != manifest_config_hash):
            raise ValueError('extension modified the original saved scientific configuration identity')
        rolling = run_dir/'checkpoints/last.pt'
        final_step = int(load_project_checkpoint(rolling)['global_step'])
        reached = final_step == args.stop_epoch*12
        suffix = f'epoch_{args.stop_epoch:03d}' if reached else (
            f'paused_{hashlib.sha256(token.encode()).hexdigest()[:16]}_step_{final_step:08d}')
        checkpoint = preserve_checkpoint(rolling, run_dir/f'checkpoints/round10_{suffix}_rolling.pt')
        code_receipt = CODE/'execution_receipt.json'
        extension_fields = ({'extension_receipt': ref(extension_path), 'start_checkpoint': start_checkpoint,
            'previous_extension_result': recovery_result, 'execution_end_epoch': 1000} if extension else {})
        atomic_json(args.result, {'schema': 'car_round10_training_result_v1', 'arm': args.arm,
            'run_dir': str(run_dir), 'target_epoch': args.stop_epoch, 'start_step': start_step,
            'global_step': final_step, 'reporting_epoch': final_step/12,
            'new_epoch_exposures': (final_step-start_step)/12,
            'condition_visits': (final_step-start_step)*64,
            'dataset_pass_equivalents': (final_step-start_step)*64/8000,
            'target_reached': reached, 'disposition': 'target_reached' if reached else 'budget_paused',
            'checkpoint': ref(checkpoint), 'saved_config': ref(run_dir/'resolved_config.yaml'),
            'prepared_config': declaration['config'], 'matrix': ref(matrix_path), 'lease_token': token,
            'start_unix': started, 'end_unix': time.time(), 'test_locked': True,
            'code_receipt': ref(code_receipt) if code_receipt.is_file() else None,
            'execution_environment': execution_environment(torch, args.device),
            'memory': {'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
                       'peak_reserved_bytes': torch.cuda.max_memory_reserved()} if torch.cuda.is_available() else {},
            **extension_fields})
        print(args.result, flush=True)
        if not reached:
            raise RuntimeError('trajectory paused before milestone; preserve its recovery state')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign', type=Path, required=True)
    parser.add_argument('--matrix', type=Path, required=True)
    parser.add_argument('--arm', required=True)
    parser.add_argument('--stop-epoch', type=int, required=True)
    parser.add_argument('--result', type=Path, required=True)
    parser.add_argument('--device', required=True)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--extension-receipt', type=Path)
    parser.add_argument('--recovery-result', type=Path,
                        help='previous paused extension result for the current rolling checkpoint')
    run(parser.parse_args())


if __name__ == '__main__':
    main()
