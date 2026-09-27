import json,subprocess,time,concurrent.futures,os
from pathlib import Path
from compare import diff
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'parallel_dp';OUT.mkdir(exist_ok=False)
SCRIPT=ROOT/'dp_independence.py'
PY='/home/kyb/HBFidea/.venv/bin/python'
def child(model,arch,shard,cpu):
    out=OUT/f'{model}_{arch}_{shard}.json'
    with out.with_suffix('.log').open('w') as log:
        subprocess.run(['taskset','-c',str(cpu),PY,str(SCRIPT),'--worker',model,arch,str(shard),str(out)],check=True,stdout=log,stderr=subprocess.STDOUT)
    return json.loads(out.read_text())
rows=[]
for model,arch in [('M1','A2'),('M3','A3')]:
    start=time.perf_counter();base=child(model,arch,'all',0);serial=time.perf_counter()-start
    start=time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futures=[ex.submit(child,model,arch,i,cpu) for i,cpu in enumerate([0,2,4,6])]
        parts=[f.result() for f in futures]
    parallel=time.perf_counter()-start
    merged={key:{k:v for p in parts for k,v in p[key].items()} for key in ['requests','workers']}
    errors=diff({k:base[k] for k in merged},merged)
    row=dict(model=model,arch=arch,requests=len(base['requests']),serial_wall_s=serial,parallel_wall_s=parallel,wall_speedup=serial/parallel,science_pass=not errors,errors=errors[:5],host='local WSL CPUs 0,2,4,6 with existing background simulations; initialization included',scope='non-formal 12 complete synthetic requests; not full trace speed guarantee')
    rows.append(row);(OUT/'results.json').write_text(json.dumps(rows,indent=2));print(json.dumps(row),flush=True)
    if errors:raise SystemExit(1)
