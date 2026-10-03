"""Export local progress and complete results without any GPT wakeup."""
import argparse,subprocess,json,tarfile,time,platform,sys,os
from pathlib import Path
from .common import read,atomic,sha,utc
SSH=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15','-i','/home/kyb/.ssh/hbfidea_server_ed25519','-p','13222','kyb@39.104.72.129']
SCP=['scp','-q','-o','BatchMode=yes','-o','ConnectTimeout=15','-i','/home/kyb/.ssh/hbfidea_server_ed25519','-P','13222']
REMOTE_ROOT='/home/kyb/HBFidea/campaigns/hbf_p1_static_v1'
REMOTE_PY='/home/kyb/HBFidea/envs/hbf_arch_v1_cpu310/bin/python'
def main(root,controller):
    root=Path(root);manifest=read(root/'manifest.json');donefile=root/'export_state.json';done=read(donefile) if donefile.exists() else {'uploaded':{}}
    exports=root/'exports';exports.mkdir(exist_ok=True)
    atomic(root/'executor_environment.json',{'host':'local_wsl','python':sys.version,'platform':platform.platform(),'cpu_affinity':sorted(os.sched_getaffinity(0)),'scientific_code_commit':manifest['code_commit'],'timing_note':'host wall time is local CPU runtime, separate from modeled inference latency'})
    remote=['env','PYTHONPATH='+controller,REMOTE_PY,'-m','research.hbf_campaign.static_p1.import_external','--root',REMOTE_ROOT]
    while len(done['uploaded'])<len(manifest['cases']):
        try:
            path=root/'queue_state.json';state=read(path) if path.exists() else {'entries':{}}
            rows={}
            for e in state['entries'].values():
                out=Path(e['output']);p=out/'progress.json'
                rows[e['case_id']]={'state':e['state'],'started_utc':e.get('started_utc'),'pid':e.get('pid'),'progress':read(p) if p.exists() else {},'updated_utc':utc()}
            heartbeat={'host':'local_wsl','updated_utc':utc(),'cases':rows}
            subprocess.run(SSH+remote+['--heartbeat'],input=json.dumps(heartbeat),text=True,capture_output=True,check=True,timeout=40)
            for e in state['entries'].values():
                cid=e['case_id']
                if e['state'] not in ['reviewed','failed'] or cid in done['uploaded']:continue
                out=Path(e['output']);archive=exports/(cid+'.tar.gz')
                if not archive.exists():
                    with tarfile.open(archive,'w:gz',compresslevel=1) as tf:
                        for f in sorted(out.rglob('*')):
                            if f.is_file():tf.add(f,arcname=str(f.relative_to(out)))
                digest=sha(archive);remote_path=REMOTE_ROOT+'/external_incoming/'+archive.name
                subprocess.run(SCP+[str(archive),'kyb@39.104.72.129:'+remote_path],check=True,timeout=1800)
                subprocess.run(SSH+remote+['--case-id',cid,'--archive',remote_path,'--digest',digest],capture_output=True,text=True,check=True,timeout=1800)
                done['uploaded'][cid]={'sha256':digest,'utc':utc(),'remote_output':REMOTE_ROOT+'/external_results/'+cid};done['last_error']=None;atomic(donefile,done)
            done['last_success_utc']=utc();done['last_error']=None;atomic(donefile,done)
        except (OSError,ValueError,subprocess.SubprocessError) as exc:
            done['last_error']=str(exc);done['last_error_utc']=utc();atomic(donefile,done)
        if len(done['uploaded'])<len(manifest['cases']):time.sleep(60)
    return 0
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--controller',required=True);a=p.parse_args();raise SystemExit(main(a.root,a.controller))
