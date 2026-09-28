import json,os,subprocess,sys
from pathlib import Path
D=Path(__file__).resolve().parent;R=D.parents[4];sys.path.insert(0,str(D.parent/'compiled_waves_v3'))
from compare import diff
rows=[]
for model,arch,batch,prompt in [('M3','A2',128,64),('M3','A3',32,256)]:
    summary=[]
    for parallel in [False,True]:
        out=D/f'{model}_{arch}_shared_route_rank_{int(parallel)}'
        env=os.environ.copy();env.update(TOKENSIM_CPU_LAYOUTS='1',TOKENSIM_CPU_KERNELS='1',TOKENSIM_COMPILED_WAVES='1',TOKENSIM_CPU_SERVICE_PACKETS='0')
        cmd=['/home/kyb/HBFidea/.venv/bin/python',str(D/'probe.py'),'--repo',str(R),'--model',model,'--arch',arch,'--batch',str(batch),'--prompt',str(prompt),'--steps','32','--out',str(out)]
        if parallel:cmd+=['--host-parallel']
        with (D/f'{model}_{arch}_shared_route_rank_{int(parallel)}.log').open('w') as log:subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        summary.append(json.loads((out/'summary.json').read_text()))
    a=json.loads((D/f'{model}_{arch}_shared_route_rank_0/science.json').read_text());b=json.loads((D/f'{model}_{arch}_shared_route_rank_1/science.json').read_text());errors=diff(a,b)
    wall=[sum(x['wall_s'] for x in y['times']) for y in summary]
    row={'model':model,'arch':arch,'science_pass':not errors,'errors':errors[:8],'step_wall_s':wall,'wall_speedup':wall[0]/wall[1],'scope':'bounded step wall only; parallel child CPU excluded from parent cpu metric'};rows.append(row);print(json.dumps(row),flush=True);(D/'shared_route_rank_results.json').write_text(json.dumps(rows,indent=2))
    if errors:raise SystemExit(1)
