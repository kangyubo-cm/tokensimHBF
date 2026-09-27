import json,math,os,subprocess,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[5]
OUT=Path(__file__).resolve().parent / os.environ.get("HBF_PROBE_LABEL", ".")
OUT.mkdir(exist_ok=True)
PROBE=Path(__file__).resolve().parent/'probe.py'
def diff(a,b,path="",errors=None):
    if errors is None:errors=[]
    if isinstance(a,dict):
        if a.keys()!=b.keys():errors.append((path,"keys"));return errors
        for k in a:
            if k not in {"resource_wave_template_hits","resource_wave_template_misses","resource_wave_busy_fallbacks"}:diff(a[k],b[k],path+"."+k,errors)
    elif isinstance(a,list):
        if len(a)!=len(b):errors.append((path,"length"));return errors
        for i,(x,y) in enumerate(zip(a,b)):diff(x,y,path+str(i),errors)
    elif isinstance(a,float) or isinstance(b,float):
        if not math.isclose(a,b,rel_tol=1e-9,abs_tol=1e-12):errors.append((path,a,b))
    elif a!=b:errors.append((path,a,b))
    return errors
if __name__=='__main__':
    cases=[('M1','A2',8,8192,64),('M3','A2',8,8192,64),('M1','A3',1,16384,128),('M3','A3',1,16384,128),('M1','A1',1,4096,32),('M3','A1',1,4096,32)]
    results=[]
    for model,arch,batch,prompt,steps in cases:
        rows=[]
        for flag in [0,1]:
            name=f'{model}_{arch}_b{batch}_p{prompt}_s{steps}_v{flag}'
            out=OUT/name
            env=os.environ.copy();env.update(TOKENSIM_CPU_LAYOUTS='1',TOKENSIM_CPU_KERNELS='1',TOKENSIM_CPU_SERVICE_PACKETS='0',TOKENSIM_COMPILED_WAVES=str(flag))
            argv=['/home/kyb/HBFidea/.venv/bin/python',str(PROBE),'--repo',str(ROOT),'--model',model,'--arch',arch,'--batch',str(batch),'--prompt',str(prompt),'--steps',str(steps),'--out',str(out)]
            with (OUT/(name+'.log')).open('w') as log:
                subprocess.run(argv,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
            rows.append(json.loads((out/'summary.json').read_text()))
        aa=OUT/f'{model}_{arch}_b{batch}_p{prompt}_s{steps}_v0/science.json';bb=OUT/f'{model}_{arch}_b{batch}_p{prompt}_s{steps}_v1/science.json'
        errors=diff(json.loads(aa.read_text()),json.loads(bb.read_text()))
        cpu=[sum(t['cpu_s'] for t in x['times']) for x in rows];decode=[sum(t['cpu_s'] for t in x['times'] if t['phase']=='decode') for x in rows]
        row=dict(model=model,arch=arch,batch=batch,prompt=prompt,steps=steps,cpu_s=cpu,decode_cpu_s=decode,speedup=cpu[0]/cpu[1],decode_speedup=decode[0]/decode[1],science_pass=not errors,errors=errors[:10],compiled_hits=rows[1]['compiled_wave_hits'],compiled_misses=rows[1]['compiled_wave_misses'])
        results.append(row);(OUT/'paired_results.json').write_text(json.dumps(results,indent=2));print(json.dumps(row),flush=True)
        if errors:raise SystemExit(1)
