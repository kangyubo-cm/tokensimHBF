"""Archive before retiring exact user-authorized obsolete and duplicate jobs."""
import subprocess,json,hashlib,gzip,shutil
from pathlib import Path
D=Path('/home/kyb/HBFidea/manager/cleanup_20261003');D.mkdir(exist_ok=True)
L=['ssh','-i','/home/kyb/.ssh/hbfidea_server_ed25519','-p','13222','-o','BatchMode=yes','-o','ConnectTimeout=8','kyb@39.104.72.129']
H=['ssh','-i','/home/kyb/.ssh/hbfidea_hpccube_20261002.pem','-p','65023','-o','BatchMode=yes','-o','ConnectTimeout=8','-o','HostName=58.240.173.20','-o','HostKeyAlias=[cancon.hpccube.com]:65023','scnpaqqpka@cancon.hpccube.com']
def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8388608),b''):h.update(b)
 return h.hexdigest()
ready=json.loads(subprocess.check_output(L+['cat','/home/kyb/HBFidea/diagnostics/process_cleanup_20261003/LAB_ARCHIVE_READY.json']))
f=D/'lab_obsolete_and_duplicate_all_files.tar.gz'
subprocess.run(['scp','-q','-i','/home/kyb/.ssh/hbfidea_server_ed25519','-P','13222','-o','BatchMode=yes','kyb@39.104.72.129:'+ready['archive'],str(f)],check=True)
assert digest(f)==ready['sha256'];print('LAB complete archive verified in WSL',ready['bytes'],flush=True)
arc=D/'hpc_duplicate_all_files.tar.gz';part=arc.with_suffix('.part')
proc=subprocess.Popen(H+['tar','-C','/public/home/scnpaqqpka/HBFidea/diagnostics/process_cleanup_20261003','-cf','-','duplicate_hpc'],stdout=subprocess.PIPE)
with gzip.open(part,'wb',compresslevel=1) as out:shutil.copyfileobj(proc.stdout,out,8388608)
assert proc.wait()==0;part.rename(arc);sha=digest(arc)
lab_dir='/mnt/n0n1/kyb/tokensimHBF_hbm_first_repair_20261002/completed/process_cleanup_20261003'
subprocess.run(['scp','-q','-i','/home/kyb/.ssh/hbfidea_server_ed25519','-P','13222','-o','BatchMode=yes',str(arc),'kyb@39.104.72.129:'+lab_dir+'/'],check=True)
assert subprocess.check_output(L+['sha256sum',lab_dir+'/'+arc.name]).decode().split()[0]==sha
receipt={'lab_archive':ready,'local_lab_archive':str(f),'hpc_duplicate_local':str(arc),'hpc_duplicate_lab':lab_dir+'/'+arc.name,'hpc_duplicate_sha256':sha,'hpc_duplicate_bytes':arc.stat().st_size,'complete_existing_disk_outputs_two_copies_verified':True,'only_confirmed_duplicates_or_retired_invalid_science':True}
(D/'TWO_COPY_PROTECTION.json').write_text(json.dumps(receipt,indent=2)+'\n');print('HPC duplicate complete archive verified in WSL + lab',arc.stat().st_size,flush=True)
# Only cancel the three proven slower HPC duplicates, never their winner.
remote=r"""import json,subprocess
from pathlib import Path
D=Path('/public/home/scnpaqqpka/HBFidea/diagnostics/process_cleanup_20261003')
jobs=['123498933','123498935','123498625']
for j in jobs:
 d=json.loads((D/'duplicate_hpc'/j/'COPY_VERIFIED.json').read_text());assert d['all_files_verified']
subprocess.run(['scancel',*jobs],check=True)
(D/'HPC_CLEANUP_EXECUTED.json').write_text(json.dumps({'cancelled_jobs':jobs,'winner_job_preserved':'123498627','reason':'user-authorized proven same-science lower-progress duplicate cleanup','persistent_raw_outputs_retained':True},indent=2)+'\n')
print('Cancelled three verified HPC duplicates; winner retained')
"""
subprocess.run(H+['/public/home/scnpaqqpka/HBFidea/envs/cpu310/bin/python','-'],input=remote.encode(),check=True)
lab=r"""import json,os,signal,time
from pathlib import Path
D=Path('/home/kyb/HBFidea/diagnostics/process_cleanup_20261003');m=json.loads((D/'LAB_RETIREMENT_MANIFEST.json').read_text())
def state(pid):
 try:
  p=Path('/proc')/str(pid);st=p.joinpath('stat').read_text().split(') ')[1].split();return p,st
 except FileNotFoundError:return None,None
killed=[]
for r in reversed(m['processes']):
 p,st=state(r['pid'])
 if p is None:continue
 assert p.stat().st_uid==os.getuid() and int(st[19])==r['start_ticks']
 if st[0] not in ['T','Z']:raise ValueError('selected process unexpectedly resumed; do not kill blindly')
 if st[0]=='T':os.kill(r['pid'],signal.SIGKILL);killed.append(r['pid'])
# Discard only old queue/control processes, and protect any live science descendants.
controllers=[122422,276615,1057929,1131269,1380458,1432466,1940266,2123635,2123639,3587978,1168202]
removed=[];protected=[]
for pid in controllers:
 p,st=state(pid)
 if p is None:continue
 if p.stat().st_uid!=os.getuid():continue
 cmd=p.joinpath('cmdline').read_bytes().decode(errors='replace')
 if 'HBFidea' not in cmd and pid!=1168202:continue
 children=[]
 for c in Path('/proc').iterdir():
  try:
   if c.name.isdigit() and int(c.joinpath('stat').read_text().split(') ')[1].split()[1])==pid:children.append(int(c.name))
  except FileNotFoundError:pass
 live_children=[q for q in children if q not in killed and (state(q)[1] or ['Z'])[0]!='Z']
 if live_children:protected.append({'pid':pid,'live_children':live_children});continue
 os.kill(pid,signal.SIGKILL);removed.append(pid)
for out in m['output_roots']:
 p=Path(out)/'RETIRED_BY_USER_CLEANUP_20261003.json'
 if not p.exists():p.write_text(json.dumps({'reason':'superseded invalid deployment or confirmed slower duplicate','existing_output_archive':str(D/'LAB_ARCHIVE_READY.json'),'formal_performance_valid':False,'winning_cases_preserved':True},indent=2)+'\n')
time.sleep(1)
remaining=[r['pid'] for r in m['processes'] if state(r['pid'])[1] is not None and state(r['pid'])[1][0]!='Z']
zombies=[]
for p in Path('/proc').iterdir():
 try:
  if p.name.isdigit() and p.stat().st_uid==os.getuid() and p.joinpath('stat').read_text().split(') ')[1].split()[0]=='Z':zombies.append(int(p.name))
 except FileNotFoundError:pass
result={'retired_science_processes':killed,'retired_controller_pids':removed,'protected_controllers_with_live_children':protected,'selected_still_alive_non_zombie':remaining,'remaining_uid_zombies':zombies,'memory_after':{l.split(':')[0]:l.split(':')[1].strip() for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith(('MemAvailable:','SwapFree:'))},'user_authorized':True}
(D/'LAB_CLEANUP_EXECUTED.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
"""
subprocess.run(L+['python3','-'],input=lab.encode(),check=True)
print('retirement completed with all archived evidence retained',flush=True)
