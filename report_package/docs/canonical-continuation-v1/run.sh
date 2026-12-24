#!/bin/bash
set -euo pipefail
exec /home/zituoc/PhyCoFlow/.venv/bin/python - <<'PY'
import fcntl, hashlib, json, os, signal, subprocess, time
from pathlib import Path

manifest_path=Path('/home/zituoc/PhyCoFlow/docs/canonical-continuation-v1/manifest.json')
expected='8bacc32efc08f04760bb6be22b75d8db8a3dbc03b0dd098d5378f110268abe37'
if hashlib.sha256(manifest_path.read_bytes()).hexdigest()!=expected:
    raise RuntimeError('continuation manifest changed')
manifest=json.loads(manifest_path.read_text())
for path,digest in manifest['release_hashes'].items():
    if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=digest:
        raise RuntimeError('residual release changed: '+path)
for name,item in manifest['legacy'].items():
    identity=hashlib.sha256(json.dumps([item['command'],item['cwd']]).encode()).hexdigest()
    if identity!=item['original_identity']:
        raise RuntimeError('legacy command identity changed: '+name)
if os.environ.get('PHYCOFLOW_CONTINUATION_VALIDATE_ONLY')=='1':
    print('Validated five unchanged legacy commands and two pinned residual phase commands; no workers launched.')
    raise SystemExit(0)

old=manifest['predecessor_allocation']
job=os.environ.get('SLURM_JOB_ID','')
if not job.isdecimal() or job==old:
    raise RuntimeError('a distinct scheduled continuation allocation is required')
active_ids=subprocess.check_output(['squeue','-h','-u','zituoc','-o','%A'],text=True).split()
if old in active_ids:
    raise RuntimeError('predecessor allocation is still active: '+old)
accounting=subprocess.check_output(['sacct','-n','-X','-j',old,'--format=JobIDRaw,State','--parsable2'],text=True)
states=[line.split('|')[1].split()[0].rstrip('+') for line in accounting.splitlines() if line.split('|')[0]==old]
terminal={'COMPLETED','TIMEOUT','CANCELLED','FAILED','NODE_FAIL','OUT_OF_MEMORY','PREEMPTED','BOOT_FAIL','DEADLINE'}
if len(states)!=1 or states[0] not in terminal:
    raise RuntimeError('predecessor termination is not independently verified: '+accounting)
root=Path('/scratch/zituoc/phycoflow-scaleup.lG3n7e')
base=root/'canonical_continuation_v1'
base.mkdir(exist_ok=True)
lock=(base/'execution.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
output=base/job
output.mkdir()
def receipt(value):
    p=output/'status.json'
    t=output/'status.tmp'
    t.write_text(json.dumps(value,indent=2)+'\n')
    t.replace(p)
metadata={'allocation':job,'predecessor':old,'predecessor_state':states[0],
          'manifest_sha256':expected,'host':os.uname().nodename}
receipt({**metadata,'complete':False,'state':'starting'})
processes={}; logs={}; finished={}
try:
    for name,item in manifest['legacy'].items():
        logs[name]=(output/(name+'.log')).open('ab')
        processes[name]=subprocess.Popen(item['command'],cwd=item['cwd'],
            stdin=subprocess.DEVNULL,stdout=logs[name],stderr=subprocess.STDOUT,start_new_session=True)
    while len(finished)<len(processes):
        for name,process in processes.items():
            if name in finished: continue
            code=process.poll()
            if code is None: continue
            finished[name]=code
            if code: raise RuntimeError(name+' failed with exit '+str(code))
            if name.startswith('canonical_extension_post_'):
                case='ks' if '_ks_' in name else 'brusselator'
                for seed in range(142,147):
                    status=root/'canonical_extension_sources_v1'/case/f'seed{seed}'/'development_v1/status.json'
                    if not status.exists() or json.loads(status.read_text()).get('complete') is not True:
                        raise RuntimeError('post-training cohort not complete; preserve scientific gate: '+str(status))
        receipt({**metadata,'complete':False,'state':'legacy','finished':finished})
        if len(finished)<len(processes): time.sleep(30)
    for name in ('residual_native','residual_base'):
        item=manifest[name]
        logs[name]=(output/(name+'.log')).open('ab')
        process=subprocess.Popen(item['command'],cwd=item['cwd'],stdin=subprocess.DEVNULL,
            stdout=logs[name],stderr=subprocess.STDOUT,start_new_session=True)
        processes[name]=process
        code=process.wait()
        finished[name]=code
        if code: raise RuntimeError(name+' failed with exit '+str(code))
        receipt({**metadata,'complete':False,'state':name,'finished':finished})
    receipt({**metadata,'complete':True,'state':'complete','finished':finished,
             'confirmation_claim':False,'goal_complete':False})
except BaseException as error:
    for process in processes.values():
        if process.poll() is None:
            try:
                os.killpg(process.pid,signal.SIGTERM)
            except ProcessLookupError:
                pass  # This owned child exited between poll and signal.
    receipt({**metadata,'complete':False,'state':'failed','error':repr(error),'finished':finished})
    raise
finally:
    for log in logs.values(): log.close()
PY
