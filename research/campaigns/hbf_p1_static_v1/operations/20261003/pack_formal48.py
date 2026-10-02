"""Four full cases per Slurm allocation; immutable input/config and dynamic refill."""
from pathlib import Path
import fcntl
import json
import os
import subprocess
import time

ROOT = Path('/public/home/scnpaqqpka/HBFidea')
CAMPAIGN = ROOT / 'formal48_20261003'
cases = json.loads((CAMPAIGN / 'MANIFEST_M2_K3.json').read_text())['cases']
granted = sorted(os.sched_getaffinity(0))
assert len(granted) >= 32
pools = [granted[i * 8:(i + 1) * 8] for i in range(4)]
lock = (CAMPAIGN / 'PACK.lock').open('a')
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
pending = []
for trace in ['thinking', 'tracea', 'coder', 'traceb']:
    for model in ['M2', 'M6_KIMI_K3']:
        for architecture in ['A1', 'A3']:
            pending.extend(c for c in cases if c['trace'] == trace
                           and c['model'] == model and c['architecture'] == architecture
                           and not Path(c['output']).exists())
active = {}
terminal = []
while pending or active:
    for slot, item in list(active.items()):
        status = item['process'].poll()
        if status is not None:
            terminal.append({'case': item['case']['case_id'], 'returncode': status})
            del active[slot]
    for slot in range(4):
        if slot in active or not pending:
            continue
        case = pending.pop(0)
        with (CAMPAIGN / (case['case_id'] + '.log')).open('ab') as log:
            process = subprocess.Popen(
                [str(ROOT / 'envs/cpu310/bin/python'), str(ROOT / 'jobs/run_formal48_case.py'),
                 str(cases.index(case))],
                stdout=log, stderr=subprocess.STDOUT,
                preexec_fn=lambda pool=pools[slot]: os.sched_setaffinity(0, set(pool)),
            )
        active[slot] = {'case': case, 'process': process}
        (CAMPAIGN / (case['case_id'] + '.ownership.json')).write_text(json.dumps({
            'pid': process.pid, 'cpu_pool': pools[slot],
            'job': os.environ.get('SLURM_JOB_ID'), 'full_official': True,
        }) + '\n')
    temporary = CAMPAIGN / 'STATE.json.tmp'
    temporary.write_text(json.dumps({
        'active': [{'case': item['case']['case_id'], 'pid': item['process'].pid, 'slot': slot}
                   for slot, item in active.items()],
        'pending': [case['case_id'] for case in pending],
        'terminal': terminal, 'cpu_pools': pools, 'full_only': True,
    }, indent=2) + '\n')
    temporary.replace(CAMPAIGN / 'STATE.json')
    time.sleep(15)
(CAMPAIGN / 'ALL_TERMINAL.json').write_text(json.dumps({
    'cases': terminal, 'partial_is_not_success': True,
}, indent=2) + '\n')
