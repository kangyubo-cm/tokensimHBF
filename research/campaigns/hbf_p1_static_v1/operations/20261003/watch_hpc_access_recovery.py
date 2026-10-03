"""Read-only access recovery; preserve running jobs, no new paid allocations."""
import json,time,subprocess,fcntl,os
from pathlib import Path
R=Path('/home/kyb/HBFidea/manager/cleanup_20261003');R.mkdir(exist_ok=True)
lock=(R/'access-recovery.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
H=['ssh','-i','/home/kyb/.ssh/hbfidea_hpccube_20261002.pem','-p','65023','-o','BatchMode=yes','-o','ConnectTimeout=8','-o','HostName=58.240.173.20','-o','HostKeyAlias=[cancon.hpccube.com]:65023','scnpaqqpka@cancon.hpccube.com']
for attempt in range(90):
 t=time.time()
 try:
  q=subprocess.run(H+['/bin/true'],capture_output=True,text=True,timeout=20)
  state={'time':t,'attempt':attempt+1,'access_restored':q.returncode==0,'stderr':q.stderr[-800:],'no_job_stop_or_restart':True,'no_new_allocations':True}
 except Exception as e:state={'time':t,'attempt':attempt+1,'access_restored':False,'error':repr(e)}
 (R/'HPC_ACCESS_RECOVERY.json').write_text(json.dumps(state,indent=2)+'\n')
 if state['access_restored']:
  collector=Path('/home/kyb/HBFidea/manager/code/research/campaigns/hbf_p1_static_v1/operations/20261003/transport_full_results.py')
  log=R/'restored-collector.log'
  with log.open('ab') as out:proc=subprocess.Popen(['taskset','-c','0','python3',str(collector)],stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
  (R/'RESTORED_COLLECTOR_PID').write_text(str(proc.pid)+'\n');break
 time.sleep(120)
