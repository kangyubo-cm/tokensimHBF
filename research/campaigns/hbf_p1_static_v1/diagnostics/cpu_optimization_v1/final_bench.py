"""Run bounded paired CPU probes on one temporarily isolated background core."""
from pathlib import Path
import os,json,subprocess,datetime,math,traceback
root=Path('/home/kyb/HBFidea/campaigns/hbf_p1_static_v1');out=root/'diagnostics/cpu_optimization_v1/timing_final';out.mkdir(parents=True,exist_ok=True)
py='/home/kyb/HBFidea/envs/hbf_arch_v1_cpu310/bin/python';repos={'reference':root/'releases/99a65e23de1a340fd4a2ef69ef70764a746d80a6','native':root/'releases/76ad286f42b6fb27a80105d2521a89c75df63c22'}
state=json.loads((root/'queue_state.json').read_text());saved={};records=[];failures=[]
def compare(a,b,path=''):
 if isinstance(a,dict):
  if a.keys()!=b.keys():raise AssertionError(path+' keys')
  for k in a:
   if k not in {'resource_wave_template_hits','resource_wave_template_misses','resource_wave_busy_fallbacks'}:compare(a[k],b[k],path+'.'+str(k))
 elif isinstance(a,list):
  if len(a)!=len(b):raise AssertionError(path+' length')
  for i,(x,y) in enumerate(zip(a,b)):compare(x,y,path+'['+str(i)+']')
 elif isinstance(a,float) or isinstance(b,float):
  if not math.isclose(a,b,rel_tol=1e-9,abs_tol=1e-12):raise AssertionError(f'{path}: {a} != {b}')
 elif a!=b:raise AssertionError(f'{path}: {a} != {b}')
subprocess.run(['systemctl','--user','stop','hbf-static-p1.service'],check=True)
try:
 for e in state['entries'].values():
  if e['state']!='running':continue
  pid=e['pid'];assert e['case_id'] in Path('/proc/'+str(pid)+'/cmdline').read_text();mask=set(os.sched_getaffinity(pid));saved[pid]=sorted(mask)
  if mask&{25,51}:os.sched_setaffinity(pid,mask-{25,51})
 for batch,prompt,steps in [(8,128,16),(2,4096,8),(8,1024,64)]:
  for model in ['M1','M3']:
   for arch in ['A1','A2','A3']:
    for rep in range(1):
     pair={}
     for mode in (['reference','native'] if rep==0 else ['native','reference']):
      env=os.environ.copy();env.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',TOKENSIM_CPU_LAYOUTS='1' if mode=='native' else '0',TOKENSIM_CPU_KERNELS='1' if mode=='native' else '0',TMPDIR=str(out),PYTHONPYCACHEPREFIX=str(out/'pycache'))
      folder=out/f'{model}_{arch}_b{batch}_p{prompt}_r{rep}_{mode}'
      with folder.with_suffix('.log').open('w') as log:subprocess.run(['taskset','-c','25',py,'/home/kyb/HBFidea/cpu_opt_probe.py','--repo',str(repos[mode]),'--model',model,'--arch',arch,'--batch',str(batch),'--prompt',str(prompt),'--steps',str(steps),'--out',str(folder)],env=env,check=True,stdout=log,stderr=subprocess.STDOUT,timeout=240)
      d=json.loads((folder/'summary.json').read_text());pair[mode]={'data':d,'folder':folder};records.append({'model':model,'arch':arch,'batch':batch,'prompt':prompt,'rep':rep,'mode':mode,'prefill_cpu_s':sum(x['cpu_s'] for x in d['times'] if x['phase']=='prefill'),'decode_cpu_s':sum(x['cpu_s'] for x in d['times'] if x['phase']=='decode'),'cpu_s':sum(x['cpu_s'] for x in d['times']),'wall_s':sum(x['wall_s'] for x in d['times']),'rss_kib':d['maxrss_kib'],'native_cache_batches':d.get('native_cache_batches'),'native_kv_batches':d.get('native_kv_batches'),'science_sha256':d['science_sha256']})
     compare(json.loads((pair['reference']['folder']/'science.json').read_text()),json.loads((pair['native']['folder']/'science.json').read_text()))
     a,b=records[-2:];rate=next(x['cpu_s'] for x in [a,b] if x['mode']=='reference')/next(x['cpu_s'] for x in [a,b] if x['mode']=='native')
     print(json.dumps({'model':model,'arch':arch,'batch':batch,'prompt':prompt,'rep':rep,'cpu_speedup':rate,'science':'pass'}),flush=True)
 for model in ['M1','M3']:
  for arch in ['A1','A2','A3']:
   source=root/'cases'/f'static-p1-{model.lower()}-{arch.lower()}-tracea-b200-off-q4.json'
   if arch=='A1':source=root/'additions/ssd20_4db010287e4f24ecf4c99fdd4ca759577a2b6068/cases'/source.name
   pair={}
   for mode in ['reference','native']:
    env=os.environ.copy();env.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',TMPDIR=str(out),PYTHONPYCACHEPREFIX=str(out/'pycache'))
    folder=out/f'e2e_{model}_{arch}_{mode}'
    command=['taskset','-c','25',py,'/home/kyb/HBFidea/cpu_opt_e2e.py','--repo',str(repos[mode]),'--case',str(source),'--out',str(folder)]+(['--native'] if mode=='native' else [])
    with folder.with_suffix('.log').open('w') as log:subprocess.run(command,env=env,check=True,stdout=log,stderr=subprocess.STDOUT,timeout=600)
    data=json.loads((folder/'summary.json').read_text());pair[mode]={'folder':folder,'data':data};records.append({'model':model,'arch':arch,'mode':mode,'scope':'e2e4',**data})
   compare(json.loads((pair['reference']['folder']/'science.json').read_text()),json.loads((pair['native']['folder']/'science.json').read_text()))
   print(json.dumps({'scope':'e2e4','model':model,'arch':arch,'speedup':pair['reference']['data']['cpu_s']/pair['native']['data']['cpu_s'],'science':'pass'}),flush=True)
except BaseException:
 failures.append(traceback.format_exc());raise
finally:
 for pid,mask in saved.items():
  try:os.sched_setaffinity(pid,set(mask))
  except ProcessLookupError:pass
 subprocess.run(['systemctl','--user','start','hbf-static-p1.service'],check=True)
 (out/'comparison.json').write_text(json.dumps({'scope':'non_formal_fixed_core_steps','utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'relative_tolerance':1e-9,'absolute_tolerance':1e-12,'records':records,'failures':failures,'production_affinities_restored':len(saved)},indent=2)+'\n')
 print('restored',len(saved),flush=True)
