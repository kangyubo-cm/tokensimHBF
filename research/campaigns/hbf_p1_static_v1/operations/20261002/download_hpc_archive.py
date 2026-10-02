"""Lightweight file transport only; no GPT and no local simulation workers."""
from pathlib import Path
import subprocess,json,time,hashlib,os,sys
ROOT=Path('/home/kyb/HBFidea/manager/hpccube_20261002/results');ROOT.mkdir(parents=True,exist_ok=True)
HPC=['ssh','-i','/home/kyb/.ssh/hbfidea_hpccube_20261002.pem','-p','65023','-o','BatchMode=yes','-o','ConnectTimeout=8','-o','HostName=58.240.173.20','-o','HostKeyAlias=[cancon.hpccube.com]:65023','scnpaqqpka@cancon.hpccube.com']
SCP=['scp','-i','/home/kyb/.ssh/hbfidea_hpccube_20261002.pem','-P','65023','-o','BatchMode=yes','-o','ConnectTimeout=8','-o','HostName=58.240.173.20','-o','HostKeyAlias=[cancon.hpccube.com]:65023']
REMOTE='/public/home/scnpaqqpka/HBFidea'
RECEIPT=sys.argv[1] if len(sys.argv)>1 else 'ARCHIVE_COMPLETE.json'
TAG=RECEIPT.removesuffix('_ARCHIVE_COMPLETE.json').lower() if RECEIPT!='ARCHIVE_COMPLETE.json' else 'initial'
os.nice(10)
for attempt in range(145):
    probe=subprocess.run(HPC+['cat '+REMOTE+'/'+RECEIPT],capture_output=True,text=True,timeout=30)
    if probe.returncode==0:
        receipt=json.loads(probe.stdout);name=Path(receipt['archive']).name;dest=ROOT/name
        if not dest.exists():
            part=dest.with_suffix('.gz.partial')
            transfer=subprocess.run(SCP+['scnpaqqpka@cancon.hpccube.com:'+receipt['archive'],str(part)],timeout=7200)
            if transfer.returncode!=0:time.sleep(300);continue
            h=hashlib.sha256()
            with part.open('rb') as f:
                for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
            assert h.hexdigest()==receipt['sha256'],'archive transfer digest mismatch'
            part.replace(dest)
        (ROOT/(TAG+'_HPC_ARCHIVE_RECEIPT.json')).write_text(json.dumps(receipt,indent=2)+'\n')
        lab='/mnt/n0n1/kyb/tokensimHBF_hbm_first_repair_20261002/completed/'+name
        check=subprocess.run(['scp','-i','/home/kyb/.ssh/hbfidea_server_ed25519','-P','13222',str(dest),'kyb@39.104.72.129:'+lab+'.partial'],timeout=7200)
        if check.returncode!=0:time.sleep(300);continue
        code="from pathlib import Path;import hashlib;p=Path("+repr(lab+'.partial')+");h=hashlib.sha256();f=p.open('rb');\nfor b in iter(lambda:f.read(4194304),b''):h.update(b)\nf.close();assert h.hexdigest()=="+repr(receipt['sha256'])+";p.replace(Path("+repr(lab)+"));print('archive digest passed')\n"
        verified=subprocess.run(['ssh','-i','/home/kyb/.ssh/hbfidea_server_ed25519','-p','13222','-o','BatchMode=yes','kyb@39.104.72.129','python3','-'],input=code,text=True,timeout=7200)
        verified.check_returncode()
        (ROOT/(TAG+'_TWO_COPY_ARCHIVE.json')).write_text(json.dumps({'local':str(dest),'lab':lab,'sha256':receipt['sha256'],'both_transfers_verified':True,'hpc_source_preserved':True},indent=2)+'\n')
        print('complete HPC raw/code archive protected in WSL and lab',flush=True);break
    time.sleep(300)
else:raise RuntimeError('Archive did not become available in12hours; source retained')
