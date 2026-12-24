"""Archive final scheduler occupancy for four named completed allocations."""
import csv
import hashlib
import io
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

def main():
    out = Path(__file__).resolve().parent / 'allocation-v3'
    if out.exists():
        raise FileExistsError(out)
    command = ['sacct', '-X', '-P', '-j', '18037781,18104837,18146153,18146188', '--format=JobIDRaw,JobName,Account,Partition,State,ExitCode,Start,End,ElapsedRaw,TimelimitRaw,AllocCPUS,ReqMem,AllocTRES,NodeList']
    before = datetime.now(timezone.utc).isoformat()
    raw = subprocess.check_output(command, text=True)
    after = datetime.now(timezone.utc).isoformat()
    rows = list(csv.DictReader(io.StringIO(raw), delimiter='|'))
    assert {r['JobIDRaw'] for r in rows} == {'18037781', '18104837', '18146153', '18146188'} and len(rows) == 4
    for row in rows:
        assert row['State'] == 'COMPLETED' and row['ExitCode'] == '0:0'
        tres = dict(item.split('=') for item in row['AllocTRES'].split(','))
        assert tres['gres/gpu:h100'] == tres['gres/gpu'] == '1'
        assert row['Account'] == 'cnteef' and row['AllocCPUS'] == '12' and row['ReqMem'] == '125G'
        elapsed = int(row['ElapsedRaw'])
        assert (datetime.fromisoformat(row['End']) - datetime.fromisoformat(row['Start'])).total_seconds() == elapsed
        row.update(elapsed_seconds=elapsed, h100_count=1, allocated_h100_hours=elapsed / 3600, final_elapsed=True)
    result = {'scope': 'Final scheduler occupancy of four named authorized allocations; not exclusive campaign attribution',
              'observed_before_utc': before, 'observed_after_utc': after,
              'scheduler_timestamp_zone': 'MDT -0600', 'command': command, 'jobs': rows,
              'total_allocated_h100_hours': sum(r['allocated_h100_hours'] for r in rows),
              'limitations': ['Includes idle time and all work within each allocation.',
                              'Typed and generic GPU TRES refer to the same GPU; counted once.',
                              'Do not add these hours to overlapping phase timers.',
                              'Not active GPU compute, monetary charges, or complete historical campaign costs.']}
    out.mkdir()
    (out / 'sacct.psv').write_text(raw)
    (out / 'analysis.json').write_text(json.dumps(result, indent=2) + '\n')
    (out / 'receipt.json').write_text(json.dumps({p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (out / 'sacct.psv', out / 'analysis.json', Path(__file__))}, indent=2) + '\n')
    print(json.dumps(result, indent=2))

if __name__ == '__main__':
    main()
