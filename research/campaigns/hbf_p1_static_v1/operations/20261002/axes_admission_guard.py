"""Admit own array work against live shared allocations; never alter repair jobs."""
from pathlib import Path
import json,time,subprocess
R=Path('/public/home/scnpaqqpka/HBFidea');ARRAY='123498203';POST='123498359'
for _ in range(239):
    q=subprocess.run(['squeue','-u','scnpaqqpka','-h','-o','%i|%T|%C|%j'],capture_output=True,text=True,timeout=20)
    rows=[x.split('|') for x in q.stdout.splitlines() if x.count('|')==3]
    owned=[x for x in rows if x[0].startswith(ARRAY) or x[0]==POST]
    if not owned:break
    external=sum(int(x[2]) for x in rows if x[1]=='RUNNING' and not x[0].startswith(ARRAY) and x[0]!=POST and int(x[2])>=4)
    target=min(6,max(1,(128-external)//8))
    if any(x[0].startswith(ARRAY) for x in rows):
        subprocess.run(['scontrol','update','JobId='+ARRAY,'ArrayTaskThrottle='+str(target)],capture_output=True,text=True,timeout=20)
    running_own=sum(int(x[2]) for x in owned if x[1]=='RUNNING')
    (R/'expanded_axis/ADMISSION_STATE.json').write_text(json.dumps({'protected_external_running_science_cores':external,'own_running_science_cores':running_own,'next_array_max_concurrency':target,'shared_science_target':128,'existing_active_attempts_preserved':True,'external_jobs_never_modified':True,'note':'Running allocations are not stopped if another owner admits work; new admissions shrink until headroom returns.','timestamp':time.time()},indent=2)+'\n')
    a=subprocess.run(['sacct','-X','-u','scnpaqqpka','-S','2026-10-02T00:00:00','-n','-P','-o','JobID,CPUTimeRAW'],capture_output=True,text=True,timeout=20)
    charges={}
    for line in a.stdout.splitlines():
        fields=line.split('|')
        if len(fields)>=2 and fields[1].isdigit() and '[' not in fields[0]:charges[fields[0]]=int(fields[1])
    hours=sum(charges.values())/3600
    (R/'ACCOUNT_CORE_HOURS.json').write_text(json.dumps({'account_allocated_core_hours_today':hours,'authorized_limit':2000,'own_halt_threshold':1900,'includes_other_sessions_account_jobs':True,'timestamp':time.time()},indent=2)+'\n')
    if hours>=1900:
        ids=[x[0] for x in owned if '[' not in x[0]]
        (R/'expanded_axis/BUDGET_HALT.json').write_text(json.dumps({'allocated_account_hours':hours,'own_job_ids_only':ids,'external_jobs_untouched':True})+'\n')
        subprocess.run(['scancel','--signal=INT','--full']+ids,capture_output=True,text=True)
        time.sleep(30);subprocess.run(['scancel']+ids,capture_output=True,text=True);break
    time.sleep(60)
