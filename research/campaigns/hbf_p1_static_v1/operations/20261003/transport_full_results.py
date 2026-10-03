"""Quiet result protection; network/metadata only, never launches simulator or GPT."""
import hashlib,json,subprocess,time,os
from pathlib import Path
H=['ssh','-i','/home/kyb/.ssh/hbfidea_hpccube_20261002.pem','-p','65023','-o','BatchMode=yes','-o','ConnectTimeout=8','-o','HostName=58.240.173.20','-o','HostKeyAlias=[cancon.hpccube.com]:65023','scnpaqqpka@cancon.hpccube.com']
L=['ssh','-i','/home/kyb/.ssh/hbfidea_server_ed25519','-p','13222','-o','BatchMode=yes','-o','ConnectTimeout=8','kyb@39.104.72.129']
D=Path('/home/kyb/HBFidea/manager/hpccube_20261002/results/full_formal_20261003');D.mkdir(parents=True,exist_ok=True)
LAB='/mnt/n0n1/kyb/tokensimHBF_hbm_first_repair_20261002/completed/full_formal_20261003'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8388608),b''):h.update(b)
 return h.hexdigest()
def atomic(p,d):
 t=p.with_suffix('.tmp');t.write_text(json.dumps(d,indent=2)+'\n');t.replace(p)
PROBE=r"""import json
from pathlib import Path
r=Path('/public/home/scnpaqqpka/HBFidea/formal_followup_full_20261003');out=[]
for p in (r/'claims').glob('*.terminal.json'):
 d=json.loads(p.read_text())
 if d.get('state')=='reviewed_archived':out.append(d)
print(json.dumps({'archives':out,'terminal_count':len(list((r/'claims').glob('*.terminal.json'))),'expected_hpc_cases':47}))
"""
subprocess.run(L+['mkdir','-p',LAB],check=True)
while True:
 try:
  report=json.loads(subprocess.check_output(H+['/public/home/scnpaqqpka/HBFidea/envs/cpu310/bin/python','-'],input=PROBE.encode(),timeout=60))
  for row in report['archives']:
   name=Path(row['archive']).name;dest=D/name;receipt=D/(name+'.two_copy.json')
   if receipt.exists():continue
   if not dest.exists():
    partial=dest.with_suffix('.part')
    subprocess.run(['scp','-q','-i','/home/kyb/.ssh/hbfidea_hpccube_20261002.pem','-P','65023','-o','BatchMode=yes','-o','HostName=58.240.173.20','-o','HostKeyAlias=[cancon.hpccube.com]:65023','scnpaqqpka@cancon.hpccube.com:'+row['archive'],str(partial)],check=True)
    if sha(partial)!=row['sha256']:raise ValueError('HPC archive transfer mismatch')
    partial.rename(dest)
   elif sha(dest)!=row['sha256']:raise ValueError('local archive mismatch')
   subprocess.run(['scp','-q','-i','/home/kyb/.ssh/hbfidea_server_ed25519','-P','13222','-o','BatchMode=yes',str(dest),'kyb@39.104.72.129:'+LAB+'/'],check=True)
   actual=subprocess.check_output(L+['sha256sum',LAB+'/'+name],timeout=60).decode().split()[0]
   if actual!=row['sha256']:raise ValueError('lab archive mismatch')
   atomic(receipt,{**row,'local_archive':str(dest),'lab_archive':LAB+'/'+name,'two_complete_verified_copies':True,'all_finegrain_included':True})
  atomic(D/'STATE.json',{'last_check_time':time.time(),'archived_cases':len(list(D.glob('*.two_copy.json'))),'terminal_cases':report['terminal_count'],'expected_cases':47,'no_gpt_wakeup':True})
  if report['terminal_count']==47:break
 except Exception as e:atomic(D/'ERROR.json',{'time':time.time(),'error':repr(e),'source_outputs_retained':True})
 time.sleep(120)
