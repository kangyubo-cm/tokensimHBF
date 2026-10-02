"""Adopt existing healthy bundle; three disjoint physical pools, one queue."""
from pathlib import Path
import os,json,time,subprocess,fcntl,copy,hashlib
from review_complete import review
R=Path('/home/kyb/HBFidea/campaigns/hbf_p1_static_v1/m5_hbm_first_20261002')
REPO='/home/kyb/HBFidea/releases/hbm_first_frozen_c7f7de9'
PY='/home/kyb/HBFidea/envs/hbf_arch_v1_cpu310/bin/python'
POOLS=[[0,2,4,6,8,10,12,14],[1,3,5,7,9,11,13,15],[16,17,18,19,20,21,22,25]]
assert len(set(sum(POOLS,[])))==24 and not ({23,24}&set(sum(POOLS,[])))
lock=(R/'queue.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
os.sched_setaffinity(0,set(sum(POOLS,[])))
ENV={**os.environ,**{x:'1' for x in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']},'TMPDIR':str(R/'tmp')}
rows=json.loads((R/'MANIFEST.json').read_text())['cases'];adopt=json.loads((R/'ADOPTION.json').read_text())
active={0:{'row':rows[0],'pid':adopt['preserved_bundle_pid'],'process':None,'case':rows[0]['case']}}
order=[6,3,4,2,5,1,7]
pending=[rows[i] for i in order if not (R/'results'/rows[i]['id']).exists()]
archive=Path('/mnt/n0n1/kyb/tokensimHBF_hbm_first_repair_20261002/completed');archive.mkdir(parents=True,exist_ok=True)
def live(pid):
    try:return Path('/proc/'+str(pid)+'/stat').read_text().split()[2]!='Z'
    except FileNotFoundError:return False
def atomic(path,obj):
    temp=path.with_suffix(path.suffix+'.tmp');temp.write_text(json.dumps(obj,indent=2)+'\n');temp.replace(path)
def finish(item):
    out=R/'results'/item['row']['id']
    try:
        passed=review(out)
        dest=archive/(out.name+'.tar.gz')
        if not dest.exists():
            part=dest.with_suffix('.gz.partial')
            subprocess.run(['tar','-I','gzip -1','-cf',str(part),'-C',str(out.parent),out.name],check=True)
            h=hashlib.sha256()
            with part.open('rb') as f:
                for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
            part.replace(dest);dest.with_suffix('.sha256').write_text(h.hexdigest()+'  '+dest.name+'\n')
        atomic(out/'ARCHIVE_RECEIPT.json',{'path':str(dest),'independent_review':passed['independent_review'],'source_outputs_retained':True})
        return 'reviewed_archived'
    except Exception as e:
        atomic(out/'MANAGER_FAILURE.json',{'reason':repr(e),'partial_outputs_preserved':True,'performance':None})
        return 'failed_preserved'
finished=[]
while active or pending:
    for slot,item in list(active.items()):
        if not live(item['pid']):
            if item['process'] is not None:item['process'].wait()
            finished.append({'id':item['row']['id'],'state':finish(item)})
            del active[slot]
    mem=int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))
    for slot in range(3):
        if slot in active or not pending or mem<48*1024*1024:continue
        row=pending.pop(0);case=json.loads(Path(row['case']).read_text());old=copy.deepcopy(case)
        case['runtime']['host_execution']['cpu_affinity']=[POOLS[slot][:4],POOLS[slot][4:]]
        old.pop('configuration_sha256',None);comparison=copy.deepcopy(case);comparison.pop('configuration_sha256',None)
        comparison['runtime']['host_execution']['cpu_affinity']=old['runtime']['host_execution']['cpu_affinity']
        assert comparison==old,'science configuration changed'
        case.pop('configuration_sha256',None);case['configuration_sha256']=hashlib.sha256(json.dumps(case,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        path=R/'cases'/(Path(row['case']).stem+'.host_slot'+str(slot)+'.json');atomic(path,case)
        log=(R/(path.stem+'.log')).open('ab')
        p=subprocess.Popen([PY,'-m','research.hbf_campaign.static_p1.run','--case',str(path),'--output',str(R/'results'/row['id']),'--repo',REPO],cwd=REPO,env=ENV,stdout=log,stderr=subprocess.STDOUT,start_new_session=True);log.close()
        active[slot]={'row':row,'pid':p.pid,'process':p,'case':str(path)}
        atomic(R/(path.stem+'.ownership.json'),{'pid':p.pid,'physical_pool':POOLS[slot],'code_commit':case['code']['commit'],'configuration_sha256':case['configuration_sha256'],'science_identical_to_original_manifest':True})
    atomic(R/'PARALLEL_STATE.json',{'active':[{'slot':k,'id':v['row']['id'],'pid':v['pid'],'case':v['case']} for k,v in active.items()],'pending':[v['id'] for v in pending],'finished':finished,'physical_pools':POOLS,'reserved_physical_cores':[23,24],'reserved_smt_siblings':[49,50]})
    time.sleep(20)
atomic(R/'PARALLEL_COMPLETE.json',{'finished':finished,'all_terminal':True})
