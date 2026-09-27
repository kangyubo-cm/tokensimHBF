import json,subprocess,os,sys
from pathlib import Path
D=Path(__file__).resolve().parent;ROOT=D.parents[5];sys.path.insert(0,str(D.parent))
from compare import diff
rows=[]
for model,arch in [('m1','a2'),('m3','a3')]:
    results=[]
    for flag in [0,1]:
        out=D/(f'{model}_{arch}_v0' if flag==0 else f'{model}_{arch}_serial_fixed')
        env=os.environ.copy();env.update(TOKENSIM_COMPILED_WAVES=str(flag),TOKENSIM_CPU_SERVICE_PACKETS='0')
        if not (out/'summary.json').exists():
          with out.with_suffix('.log').open('w') as log:
            subprocess.run(['/home/kyb/HBFidea/.venv/bin/python',str(D/'probe.py'),'--repo',str(ROOT),'--case',str(D/f'static-p1-{model}-{arch}-traceb-b200-off-q4.json'),'--out',str(out),'--native','--count','32'],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        results.append(json.loads((out/'summary.json').read_text()))
    errors=diff(json.loads((D/f'{model}_{arch}_v0/science.json').read_text()),json.loads((D/f'{model}_{arch}_serial_fixed/science.json').read_text()))
    # Compare all production window records, sorted by their identity to ignore file interleaving.
    window_errors=[]
    for name in ['requests','dynamic_batch_windows','operator_windows','memory_link_windows','counter_windows']:
        aa=[json.loads(s) for s in (D/f'{model}_{arch}_v0'/f'{name}.jsonl').read_text().splitlines()]
        bb=[json.loads(s) for s in (D/f'{model}_{arch}_serial_fixed'/f'{name}.jsonl').read_text().splitlines()]
        order=lambda q:tuple(str(q.get(k,'')) for k in ['window','replica_id','rank_id','kind','resource_kind','tensor_class','phase','id'])
        window_errors+=diff(sorted(aa,key=order),sorted(bb,key=order),name)
    raw_window_errors = list(window_errors)
    # Only additive busy-time observations may reassociate their floating sums.
    # 1e-10 s = 0.1 ns; request clocks, bytes, LRU, counts and other fields keep
    # the original strict comparison. Preserve every raw discrepancy.
    roundoff=[e for e in window_errors if e[0].startswith('memory_link_windows') and e[0].endswith('.service_busy_s') and len(e)==3 and isinstance(e[1],(int,float)) and isinstance(e[2],(int,float)) and abs(e[1]-e[2])<=1e-10]
    window_errors=[e for e in window_errors if e not in roundoff]
    row={'model':model,'arch':arch,'requests':32,'cpu_s':[x['cpu_s'] for x in results],'wall_s':[x['wall_s'] for x in results],'speedup':results[0]['cpu_s']/results[1]['cpu_s'],'science_pass':not errors,'window_pass':not window_errors,'errors':errors[:4],'window_errors':window_errors[:4],'raw_window_errors':raw_window_errors,'busy_roundoff_max_s':max([abs(e[1]-e[2]) for e in roundoff] or [0.]),'busy_roundoff_abs_tolerance_s':1e-10,'output_tokens':results[0]['output_tokens']}
    rows.append(row);(D/'results_verified.json').write_text(json.dumps(rows,indent=2));print(json.dumps(row),flush=True)
    if errors or window_errors:raise SystemExit(1)
