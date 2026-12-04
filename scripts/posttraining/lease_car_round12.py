#!/usr/bin/env python3
"""Run one Round 12 worker under the shared 48 occupied-GPU-hour ceiling.

A lease reserves its full maximum while active and charges actual elapsed time,
including failed attempts and CPU work held within the lease. Device selection
is runtime-only. The child receives SIGTERM before the deadline for a safe save.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import resource
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path

CODE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(CODE / 'src'), str(CODE)]
from phycoflow_reconstruction.evaluation.adaptive_campaign import atomic_json, digest, locked_ledger
from scripts.posttraining.lease_car_round9 import _live_group, _signal_group
from scripts.posttraining.prepare_car_round4 import device_identity

CAP_SECONDS = 48 * 3600


def acquire(state, *, token, device, phase, duration, now):
    if not math.isfinite(duration) or not 60 <= duration <= CAP_SECONDS:
        raise ValueError('lease duration must be between 60 seconds and the round cap')
    rows = [*state['closed'], *state['active'].values()]
    if phase == 'preparation' and sum(float(row.get('seconds', row.get('max_seconds', 0))) for row in rows if row.get('phase') == 'preparation') + duration > 6 * 3600:
        raise ValueError('preparation reservation exceeds its inclusive six-hour cap')
    if sum(float(row.get('seconds', row.get('max_seconds', 0))) for row in rows) + duration > CAP_SECONDS:
        raise ValueError('requested reservation exceeds the inclusive 48-hour round cap')
    if any(row['gpu_uuid'] == device['uuid'] for row in state['active'].values()):
        raise ValueError('selected device already has a Round 12 lease')
    state['active'][token] = {'token': token, 'gpu_uuid': device['uuid'], 'phase': phase,
        'start_unix': now, 'max_seconds': duration, 'pid': os.getpid()}


def run(args):
    campaign = args.campaign.resolve(strict=True)
    storage = Path('/data2/wanglz/PhyCoFlow-MultiFieldReconstruction').resolve(strict=True)
    if not campaign.is_relative_to(storage):
        raise ValueError('Round 12 payload must be under DATA2')
    runtime = json.loads(args.runtime.read_text())
    selected = str(runtime['cuda_visible_devices'])
    policy = json.loads((campaign / 'operations/runtime_policy.json').read_text())
    if selected not in policy['allowed_cuda_visible_devices']:
        raise ValueError('device denied by current runtime policy')
    if not selected or ',' in selected:
        raise ValueError('one runtime-selected device is required')
    command = args.command[1:] if args.command[:1] == ['--'] else args.command
    if not command:
        raise ValueError('a child command is required')
    os.environ['CUDA_VISIBLE_DEVICES'] = selected
    device = device_identity()
    cache = campaign / 'cache/keops'
    os.environ['KEOPS_CACHE_FOLDER'] = str(cache)
    build = '_'.join(platform.uname()[:3]) + '_p' + sys.version.split(' ')[0]
    (cache / (build + '_CUDA_VISIBLE_DEVICES_' + selected)).mkdir(parents=True, exist_ok=True)
    started, token = time.time(), uuid.uuid4().hex
    deadline = started + args.max_seconds
    grace = min(180.0, max(10.0, args.max_seconds * .2))
    stop_at = deadline - grace
    ledger = campaign / 'operations/gpu_ledger.json'
    with locked_ledger(ledger) as state:
        acquire(state, token=token, device=device, phase=args.phase, duration=args.max_seconds, now=started)
    receipt = {'schema': 'car_round12_gpu_lease_v1', 'token': token, 'label': args.label,
        'pid': os.getpid(), 'phase': args.phase, 'status': 'running', 'start_unix': started,
        'max_seconds': args.max_seconds, 'device': device, 'round_cap_seconds': CAP_SECONDS,
        'deadline_unix': deadline, 'checkpoint_grace_seconds': grace, 'command': command,
        'runtime': {'path': str(args.runtime.resolve()), 'sha256': digest(args.runtime)},
        'python': sys.executable, 'script_sha256': digest(Path(__file__))}
    atomic_json(campaign / 'operations/launches' / f'{token}.json', receipt)
    print(json.dumps({'token': token, 'label': args.label, 'device': device}), flush=True)
    child = None
    requested = False
    def stop(_sig, _frame):
        nonlocal requested
        requested = True
        if child is not None:
            _signal_group(child.pid, signal.SIGTERM)
    old = {sig: signal.signal(sig, stop) for sig in (signal.SIGTERM, signal.SIGINT)}
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    try:
        env = dict(os.environ, CAR_ROUND12_LEASE_TOKEN=token,
                   CAR_ROUND12_LEASE_DEADLINE=str(deadline), CAR_ROUND12_LEASE_STOP_AT=str(stop_at))
        child = subprocess.Popen(command, env=env, start_new_session=True)
        while child.poll() is None and not requested and time.time() < stop_at:
            time.sleep(min(1.0, max(.05, stop_at - time.time())))
        if child.poll() is None:
            _signal_group(child.pid, signal.SIGTERM)
        try:
            child.wait(timeout=max(0.1, deadline - time.time() - 1))
        except subprocess.TimeoutExpired:
            _signal_group(child.pid, signal.SIGKILL)
            child.wait(timeout=max(.1, deadline - time.time()))
        if _live_group(child.pid):
            _signal_group(child.pid, signal.SIGKILL)
            if _live_group(child.pid):
                raise RuntimeError('owned child descendants remain live; reservation remains active')
        receipt.update(status='completed' if child.returncode == 0 and not requested else 'failed_or_paused',
                       exit_code=child.returncode, signal_requested=requested)
    except BaseException as exc:
        receipt.update(status='failed', error_type=type(exc).__name__, error=str(exc))
        if child is not None and _live_group(child.pid):
            _signal_group(child.pid, signal.SIGKILL)
        raise
    finally:
        for sig, previous in old.items():
            signal.signal(sig, previous)
        ended = time.time()
        after = resource.getrusage(resource.RUSAGE_CHILDREN)
        receipt.update(end_unix=ended, seconds=ended-started,
            child_user_cpu_seconds=after.ru_utime-usage.ru_utime,
            child_system_cpu_seconds=after.ru_stime-usage.ru_stime,
            cpu_accounting='inside lease, not charged twice')
        if child is None or not _live_group(child.pid):
            with locked_ledger(ledger) as state:
                row = state['active'].pop(token)
                state['closed'].append({**row, 'label': args.label, 'end_unix': ended,
                    'seconds': ended-started, 'status': receipt['status']})
        else:
            receipt['cleanup_unresolved'] = True
        atomic_json(campaign / 'operations/completions' / f'{token}.json', receipt)
    if receipt['status'] != 'completed':
        raise RuntimeError('worker did not complete; inspect the saved receipt and recovery state')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign', type=Path, required=True)
    parser.add_argument('--runtime', type=Path, required=True)
    parser.add_argument('--phase', choices=('preparation', 'learning', 'assessment'), required=True)
    parser.add_argument('--label', required=True)
    parser.add_argument('--max-seconds', type=float, required=True)
    parser.add_argument('command', nargs=argparse.REMAINDER)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
