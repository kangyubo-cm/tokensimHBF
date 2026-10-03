"""Protect all files from interrupted formal attempts; never promote partial metrics."""
import hashlib,json,subprocess,time,gzip,shutil
from pathlib import Path
R='/public/home/scnpaqqpka/HBFidea'
S=['ssh','-i','/home/kyb/.ssh/hbfidea_hpccube_20261002.pem','-p','65023','-o','BatchMode=yes','-o','ConnectTimeout=8','-o','HostName=58.240.173.20','-o','HostKeyAlias=[cancon.hpccube.com]:65023','scnpaqqpka@cancon.hpccube.com']
L=['ssh','-i','/home/kyb/.ssh/hbfidea_server_ed25519','-p','13222','-o','BatchMode=yes','-o','ConnectTimeout=8','kyb@39.104.72.129']
D=Path('/home/kyb/HBFidea/manager/hpccube_20261002/results/formal_budget_halt_20261003');D.mkdir(parents=True,exist_ok=True)
remote=r"""import json,subprocess,datetime
from pathlib import Path
r=Path('/public/home/scnpaqqpka/HBFidea')
s=subprocess.check_output(['sacct','-X','-j','123508871,123511644','-n','-P','-o','JobID,State,ExitCode,Elapsed,AllocCPUS'],universal_newlines=True)
if 'RUNNING' in s or 'PENDING' in s: raise RuntimeError('attempts still active; do not freeze')
receipt={'reason':'authorized_original_2000_core_hour_budget_guard','guard':json.loads((r/'FORMAL_BUDGET_HALT.json').read_text()),'sacct':s,'captured_utc':datetime.datetime.utcnow().isoformat()+'Z','scientific_success':False,'performance':None,'raw_status_and_streams_unchanged':True}
for root in [r/'formal48_20261003/results',r/'m5_full_pending_20261003/results']:
 for out in root.iterdir():
  p=out/'status.json'
  if not p.exists(): continue
  d=json.loads(p.read_text())
  if d.get('state')!='succeeded':
   side=out/'EXTERNAL_TERMINATION.json'
   if not side.exists():side.write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(receipt))
"""
result=subprocess.check_output(S+[R+'/envs/cpu310/bin/python','-'],input=remote.encode()).decode();(D/'TERMINATION_RECEIPT.json').write_text(result)
print('termination receipt protected',flush=True)
f=D/'formal_interrupted_all_files.tar.gz'
if not f.exists():
 partial=f.with_suffix('.part')
 proc=subprocess.Popen(S+['tar','-C',R,'-cf','-','formal48_20261003','m5_full_pending_20261003','FORMAL_BUDGET_HALT.json'],stdout=subprocess.PIPE)
 with gzip.open(partial,'wb',compresslevel=1) as out: shutil.copyfileobj(proc.stdout,out,8*1024*1024)
 if proc.wait()!=0: raise RuntimeError('archive transfer failed; partial retained')
 partial.rename(f)
h=hashlib.sha256()
with f.open('rb') as stream:
 for b in iter(lambda:stream.read(8*1024*1024),b''):h.update(b)
digest=h.hexdigest();print('local full archive',f.stat().st_size,digest,flush=True)
remote_dir='/mnt/n0n1/kyb/tokensimHBF_hbm_first_repair_20261002/completed/formal_budget_halt_20261003'
subprocess.run(L+['mkdir','-p',remote_dir],check=True)
scp=['scp','-i','/home/kyb/.ssh/hbfidea_server_ed25519','-P','13222','-o','BatchMode=yes','-o','ConnectTimeout=8',str(f),'kyb@39.104.72.129:'+remote_dir+'/'];subprocess.run(scp,check=True)
remote_digest=subprocess.check_output(L+['sha256sum',remote_dir+'/'+f.name]).decode().split()[0]
if remote_digest!=digest:raise RuntimeError('second archive digest mismatch')
receipt={'local':str(f),'lab':remote_dir+'/'+f.name,'bytes':f.stat().st_size,'sha256':digest,'two_complete_copies_verified':True,'partial_performance_valid':False,'original_results_retained_on_hpc':True}
(D/'TWO_COPY_ARCHIVE.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt),flush=True)
