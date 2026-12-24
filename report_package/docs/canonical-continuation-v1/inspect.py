"""Read-only scheduler and artifact snapshot; does not launch or restart workers."""
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

DOCS = Path(__file__).resolve().parents[1]
ROOT = Path('/scratch/zituoc/phycoflow-scaleup.lG3n7e')
JOB = '18104837'
DRIVER_PID = '1031232'


def read(path):
    return json.loads(path.read_text()) if path.exists() else None


def phase(path, budget):
    complete = read(path / 'complete.json')
    history = read(path / 'history.json')
    return {'complete_record': bool(complete and complete.get('complete') is True),
            'configured_updates': budget,
            'last_recorded_validation_step': history[-1]['step'] if history else None}


def main():
    live = subprocess.check_output(['squeue', '-h', '-j', JOB, '-o', '%i|%T|%M|%N'], text=True).strip()
    processes = subprocess.run(['ps', '-p', '1031241,1031242,1031243,1031244,1031246',
                                '-o', 'pid=,stat=,etimes=,comm='], text=True, capture_output=True)
    driver_processes = subprocess.run(
        ['ps', '-p', DRIVER_PID, '--ppid', DRIVER_PID,
         '-o', 'pid=,ppid=,stat=,etimes=,comm='], text=True, capture_output=True)
    result = {'checked_at_utc': datetime.now(timezone.utc).isoformat(),
              'scheduler_live_query': live, 'local_worker_process_query': processes.stdout.strip(),
              'local_driver_and_direct_children_query': driver_processes.stdout.strip(),
              'driver_record_note': 'The driver writes phase status after exit; a live child may be executing the next phase.',
              'driver_record': read(ROOT / 'canonical_continuation_v1' / JOB / 'status.json'),
              'cases': {}}
    if not live:
        result['scheduler_accounting_query'] = subprocess.check_output(
            ['sacct', '-n', '-X', '-j', JOB, '--format=JobIDRaw,State,ExitCode', '--parsable2'], text=True).strip()
    for case in ('ks', 'brusselator'):
        result['cases'][case] = {}
        for seed in range(142, 147):
            cfg = read(DOCS / 'canonical-extension-source-v1' / f'{case}_seed{seed}.json')
            run = ROOT / 'canonical_extension_sources_v1' / case / f'seed{seed}'
            entry = {name: phase(run / name, cfg['training'][key])
                     for name, key in [('Native', 'native_steps'), ('Base', 'alignment_steps')]}
            for name in ('development_v1', 'supplement_v1'):
                status = read(run / name / 'status.json')
                entry[name + '_complete_record'] = bool(status and status.get('complete') is True)
            result['cases'][case][seed] = entry
    cfg = read(DOCS / 'ks-residual-source-v1/seed142.json')
    result['KS_residual'] = {name: phase(Path(cfg['output']) / name, cfg['training'][key])
                             for name, key in [('Native', 'native_steps'), ('Base', 'alignment_steps')]}
    result['five_source_report_exists'] = (DOCS / 'canonical-extension-development-results/five-source-v1/manuscript.pdf').exists()
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
