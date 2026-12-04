#!/usr/bin/env python3
"""Run one Round 10 primary through scheduled learning and assessment stages.

Use the shared SOURCE TRAIN800/J2 baseline, preserve each fresh-process segment,
and resume only the same saved run. The enclosing GPU lease includes all time,
including enclosed CPU scores. Milestone receipts are written for the monitor.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from copy import deepcopy
from pathlib import Path

CODE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(CODE/'src'), str(CODE)]
from phycoflow_reconstruction.evaluation.adaptive_campaign import atomic_json, digest
from scripts.posttraining.run_car_round9 import arm_writer


def ref(path):
    path = Path(path).resolve(strict=True)
    return {'path': str(path), 'sha256': digest(path)}


def check(item):
    if ref(item['path']) != item:
        raise ValueError('bound artifact changed: '+item['path'])
    return Path(item['path'])


def run(args):
    from phycoflow_reconstruction.training.run_store import load_project_checkpoint

    campaign = args.campaign.resolve(strict=True)
    if not os.environ.get('CAR_ROUND10_LEASE_TOKEN'):
        raise ValueError('trajectory requires an inclusive Round 10 GPU lease')
    matrix = json.loads(args.matrix.read_text())
    if (matrix.get('schema') != 'car_round10_run_matrix_v1' or matrix.get('test_locked') is not True
            or matrix.get('steps_per_epoch') != 12 or args.arm not in matrix.get('arms', {})
            or args.stop_epoch not in (100, 300, 500) or args.stop_epoch > matrix['arms'][args.arm]['final_age']):
        raise ValueError('declared Round 10 primary, milestone and matrix required')
    if not args.name or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in args.name):
        raise ValueError('use a descriptive trajectory attempt name')
    matrix_ref, baseline_ref = ref(args.matrix), ref(args.source_baseline)
    baseline = json.loads(args.source_baseline.read_text())
    if (baseline.get('schema') != 'car_round10_train800_field_probe_v1'
            or baseline.get('status') != 'completed' or baseline.get('members') != 2
            or baseline.get('test_locked') is not True or len(baseline.get('binding', {}).get('sample_ids', [])) != 800
            or not baseline.get('SOURCE')):
        raise ValueError('the completed matched TRAIN800/J2 SOURCE baseline is required')
    previous = None
    if args.continue_from:
        prior_path = args.continue_from.resolve(strict=True)
        if not prior_path.is_relative_to(campaign/'operations/trajectories'/args.arm):
            raise ValueError('continuation receipt is outside this arm')
        previous = json.loads(prior_path.read_text())
        if (previous.get('schema') != 'car_round10_trajectory_v1' or previous.get('arm') != args.arm
                or previous.get('matrix') != matrix_ref or previous.get('source_baseline') != baseline_ref
                or previous.get('test_locked') is not True):
            raise ValueError('continuation receipt differs from the matched arm contract')
    resume = args.resume.resolve(strict=True) if args.resume else (
        Path(previous['run_dir']).resolve(strict=True) if previous and previous.get('run_dir') else None)
    if resume and not resume.is_relative_to(campaign/'runs/formal'/args.arm):
        raise ValueError('resume must belong to this campaign arm')
    if resume and previous is None:
        raise ValueError('resumption requires its saved preceding trajectory receipt')
    if resume and previous and previous.get('run_dir') and str(resume) != previous['run_dir']:
        raise ValueError('resume differs from the recorded trajectory')
    if (resume and previous and previous.get('latest_checkpoint')
            and ref(resume/'checkpoints/last.pt') != previous['latest_checkpoint']):
        raise ValueError('latest checkpoint differs from the prior trajectory receipt; inspect recovery state')
    start_step = int(load_project_checkpoint(resume/'checkpoints/last.pt')['global_step']) if resume else 0
    if start_step > args.stop_epoch*12:
        raise ValueError('requested target precedes the saved model state')
    output = campaign/'operations/trajectories'/args.arm/args.name
    output.mkdir(parents=True, exist_ok=False)
    start = time.time()
    receipt = {'schema': 'car_round10_trajectory_v1', 'arm': args.arm, 'name': args.name,
        'status': 'running', 'test_locked': True, 'lease_token': os.environ['CAR_ROUND10_LEASE_TOKEN'],
        'matrix': matrix_ref, 'source_baseline': baseline_ref, 'start_unix': start,
        'start_step': start_step, 'target_epoch': args.stop_epoch, 'steps_per_epoch': 12,
        'previous_trajectory': ref(args.continue_from) if previous else None,
        'milestones': deepcopy(previous.get('milestones', {})) if previous else {},
        'run_dir': str(resume) if resume else None, 'stages': []}
    requested, child = False, None
    def stop_signal(_sig, _frame):
        nonlocal requested
        requested = True
        if child is not None and child.poll() is None:
            child.send_signal(signal.SIGTERM)
    old = {sig: signal.signal(sig, stop_signal) for sig in (signal.SIGINT, signal.SIGTERM)}
    def save():
        atomic_json(output/'receipt.json', receipt)
    def invoke(command, label, lock_fd, *, cpu=False):
        nonlocal child
        if requested or time.time() >= float(os.environ['CAR_ROUND10_LEASE_STOP_AT']):
            raise RuntimeError('trajectory stopped at a saved stage boundary')
        env = dict(os.environ, CAR_ROUND9_ARM_LOCK_FD=str(lock_fd))
        if cpu:
            env.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2')
        log = output/f'{label}.log'
        before, code = time.time(), None
        try:
            with log.open('x') as stream:
                child = subprocess.Popen([sys.executable, *map(str, command)], stdout=stream,
                    stderr=subprocess.STDOUT, env=env, pass_fds=(lock_fd,))
                code = child.wait()
        finally:
            if child is not None and child.poll() is None:
                child.send_signal(signal.SIGTERM)
                child.wait()
            receipt['stages'].append({'label': label, 'command': list(map(str, command)),
                'log': str(log), 'start_unix': before, 'end_unix': time.time(),
                'seconds': time.time()-before, 'cpu_inside_gpu_lease': cpu, 'exit_code': code})
            child = None
            save()
        if code:
            raise subprocess.CalledProcessError(code, command)
    try:
        with arm_writer(campaign, args.arm) as lock_fd:
            save()
            for age in (50, 100, 300, 500):
                if age > args.stop_epoch or age*12 < start_step:
                    continue
                record = receipt['milestones'].setdefault(str(age), {})
                if not record.get('training_result'):
                    if age*12 <= start_step:
                        raise ValueError('saved milestone lacks its completed training receipt')
                    result_path = output/f'training_epoch_{age:03d}.json'
                    command = [CODE/'scripts/posttraining/run_car_round10.py', '--campaign', campaign,
                        '--matrix', args.matrix, '--arm', args.arm, '--stop-epoch', age,
                        '--result', result_path, '--device', args.device]
                    if resume:
                        command += ['--resume', resume]
                    try:
                        invoke(command, f'training_epoch_{age:03d}', lock_fd)
                    finally:
                        if result_path.is_file():
                            trained = json.loads(result_path.read_text())
                            if (trained.get('schema') != 'car_round10_training_result_v1'
                                    or trained.get('arm') != args.arm or trained.get('matrix') != matrix_ref
                                    or trained.get('lease_token') != receipt['lease_token']):
                                raise ValueError('training result does not bind this segment')
                            resume = Path(trained['run_dir']).resolve(strict=True)
                            receipt.update(run_dir=str(resume), last_training_result=ref(result_path),
                                           latest_checkpoint=ref(resume/'checkpoints/last.pt'))
                            if trained.get('target_reached'):
                                record.update(training_result=ref(result_path), checkpoint=trained['checkpoint'])
                            save()
                    if not record.get('training_result'):
                        raise RuntimeError('training stopped before the milestone; preserve and resume')
                checkpoint = check(record['checkpoint'])
                if age in (50, 100) and not record.get('train800_probe'):
                    probe = campaign/'assessment'/f'{args.arm}_TRAIN800_Epoch{age:03d}_{args.name}'
                    invoke([CODE/'scripts/posttraining/car_round10_train800_fields.py', '--run', resume,
                        '--checkpoint', checkpoint, '--source-baseline', args.source_baseline,
                        '--device', args.device, '--output', probe], f'train800_epoch_{age:03d}', lock_fd)
                    probe_ref = ref(probe/'result.json')
                    result = json.loads(check(probe_ref).read_text())
                    if result.get('status') != 'completed' or result.get('reporting_epoch') != age:
                        raise ValueError('TRAIN800 field probe is incomplete or has the wrong age')
                    record['train800_probe'] = probe_ref
                    save()
                if age in (100, 300, 500) and not record.get('assessment'):
                    driver = CODE/'scripts/posttraining/assess_car_round10.py'
                    attempt = Path(record['assessment_attempt']) if record.get('assessment_attempt') else None
                    interrupted = False
                    if attempt:
                        generation_path = attempt/'generation_result.json'
                        if generation_path.exists():
                            prior_gen = json.loads(generation_path.read_text())
                            interrupted = prior_gen.get('status') != 'completed'
                        elif any((attempt/f'{support}_bank').exists() for support in ('native', 'selected')):
                            interrupted = True
                    if interrupted:
                        recovery = campaign/'assessment'/f'{args.arm}_Epoch{age:03d}_Recovery_{args.name}'
                        try:
                            invoke([driver, 'recover-generation', '--attempt', attempt,
                                '--recovery-attempt', recovery, '--device', args.device],
                                f'assessment_recover_epoch_{age:03d}', lock_fd)
                        finally:
                            if (recovery/'plan.json').is_file():
                                record['assessment_attempt'] = str(recovery)
                                save()
                        attempt = recovery
                    if attempt is None:
                        attempt = campaign/'assessment'/f'{args.arm}_Epoch{age:03d}_{args.name}'
                        invoke([driver, 'prepare', '--campaign', campaign, '--training-result',
                            check(record['training_result']), '--attempt', attempt],
                            f'assessment_prepare_epoch_{age:03d}', lock_fd, cpu=True)
                        record['assessment_attempt'] = str(attempt)
                        save()
                    if not (attempt/'generation_result.json').exists():
                        invoke([driver, 'generate', '--attempt', attempt, '--device', args.device],
                            f'assessment_generate_epoch_{age:03d}', lock_fd)
                    generation = json.loads((attempt/'generation_result.json').read_text())
                    if generation.get('status') != 'completed':
                        raise ValueError('endpoint generation did not complete')
                    record['generation'] = ref(attempt/'generation_result.json')
                    save()
                    if not (attempt/'round10_assessment.json').exists():
                        invoke([driver, 'score', '--attempt', attempt, '--threads', 2, '--allow-enclosed-cpu'],
                            f'assessment_score_epoch_{age:03d}', lock_fd, cpu=True)
                    record['assessment'] = ref(attempt/'round10_assessment.json')
                    save()
                if age in (300, 500) and not record.get('tasks'):
                    attempt = Path(record['assessment_attempt'])
                    invoke([CODE/'scripts/posttraining/assess_car_round10.py', 'tasks', '--attempt', attempt,
                        '--threads', 2, '--allow-enclosed-cpu'], f'tasks_epoch_{age:03d}', lock_fd, cpu=True)
                    record['tasks'] = ref(attempt/'round10_tasks.json')
                    save()
                receipt['completed_age'] = age
                save()
            receipt['status'] = 'completed'
    except BaseException as exc:
        receipt.update(status='failed_or_paused', error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        for sig, handler in old.items():
            signal.signal(sig, handler)
        receipt.update(end_unix=time.time(), wall_seconds=time.time()-start)
        save()
    print(output/'receipt.json', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign', type=Path, required=True)
    parser.add_argument('--matrix', type=Path, required=True)
    parser.add_argument('--arm', required=True)
    parser.add_argument('--source-baseline', type=Path, required=True)
    parser.add_argument('--name', required=True)
    parser.add_argument('--device', required=True)
    parser.add_argument('--stop-epoch', type=int, choices=(100, 300, 500), default=500)
    parser.add_argument('--continue-from', type=Path)
    parser.add_argument('--resume', type=Path)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
