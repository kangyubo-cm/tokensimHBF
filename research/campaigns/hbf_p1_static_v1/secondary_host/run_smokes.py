"""Focused 128 complete-request equivalence smoke for new CPU host."""
import os,subprocess,json,pathlib,traceback
root=pathlib.Path('/home/weipa/HBFidea');repo=root/'code';campaign=root/'campaign';runroot=root/'runs/smoke';runroot.mkdir(parents=True,exist_ok=True)
from research.hbf_campaign.static_p1.queue import postcheck
jobs=[]
jobs.append(('m1','a3','bundle','/home/weipa/HBFidea/campaign/cases/static-p1-m1-a3-traceb-b200-off-q4-cpu-native-v1-secondary-dpbundle-v1.json',[0, 1, 2, 3]))
jobs.append(('m1','a3','baseline','/home/weipa/HBFidea/campaign/smoke_configs/m1_a3_baseline.json',[4]))
jobs.append(('m3','a1','bundle','/home/weipa/HBFidea/campaign/cases/static-p1-m3-a1-traceb-b200-off-q4-cpu-native-v1-secondary-dpbundle-v1.json',[26, 27, 28, 29]))
jobs.append(('m3','a1','baseline','/home/weipa/HBFidea/campaign/smoke_configs/m3_a1_baseline.json',[30]))
env=os.environ.copy();env.update(PYTHONPATH=str(repo),TMPDIR=str(root/'tmp'),XDG_CACHE_HOME=str(root/'cache'),GIT_EXEC_PATH=str(root/'tools/git/usr/lib/git-core'),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
env['PATH']=str(root/'tools/git/usr/bin')+':'+env.get('PATH','')
processes=[]
for model,arch,mode,case,cpus in jobs:
    output=runroot/(model+'_'+arch+'_'+mode)
    if output.exists():raise FileExistsError(output)
    cmd=['taskset','-c',','.join(map(str,cpus)),str(root/'envs/cpu310/bin/python'),'-m','research.hbf_campaign.static_p1.run','--case',case,'--output',str(output),'--repo',str(repo),'--smoke']
    log=(runroot/(output.name+'.launcher.log')).open('w')
    proc=subprocess.Popen(cmd,cwd=repo,env=env,stdout=log,stderr=subprocess.STDOUT)
    processes.append((model,arch,mode,output,proc,log))
print(json.dumps({'started':[(m,a,b,p.pid) for m,a,b,_,p,_ in processes]}),flush=True)
results=[]
for model,arch,mode,output,proc,log in processes:
    rc=proc.wait();log.close();row={'model':model,'arch':arch,'mode':mode,'pid':proc.pid,'rc':rc,'output':str(output)}
    try:
        if rc:raise RuntimeError('runner failed')
        row['postcheck']=postcheck({'output':str(output),'smoke':True})
        row['summary']=json.loads((output/'summary.json').read_text())
    except Exception as exc:row['error']=repr(exc);row['detail']=traceback.format_exc()
    results.append(row)
    (runroot/'smoke_results.json').write_text(json.dumps([{k:v for k,v in row.items() if k!='summary'} for row in results],indent=2))
    print(json.dumps({'model':model,'arch':arch,'mode':mode,'rc':rc,'ok':'error' not in row,'error':row.get('error'),'wall_s':row.get('summary',{}).get('wall_s')}),flush=True)
if any('error' in r for r in results):raise SystemExit(1)
