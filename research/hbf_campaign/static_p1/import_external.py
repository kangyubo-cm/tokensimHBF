"""Receive local-executor progress and immutable result archives."""
import argparse,json,sys,tarfile,hashlib,os
from pathlib import Path
from .common import read,atomic,sha,utc

def main(root,case_id=None,archive=None,digest=None,heartbeat=False):
    root=Path(root).resolve();owners=read(root/'queue_override.json').get('execution_hosts',{})
    if heartbeat:
        data=json.load(sys.stdin)
        if any(owners.get(cid)!='local_wsl' for cid in data['cases']):raise ValueError('heartbeat from unassigned case')
        atomic(root/'external_heartbeat.json',data);return
    if owners.get(case_id)!='local_wsl':raise ValueError('result has no local ownership')
    archive=Path(archive).resolve()
    if not archive.is_relative_to(root/'external_incoming'):raise ValueError('archive outside project incoming')
    if sha(archive)!=digest:raise ValueError('archive digest differs')
    manifest=read(root/'manifest.json');case=next(c for c in manifest['cases'] if c['case_id']==case_id)
    out=root/'external_results'/case_id
    if (out/'receipt.json').exists():print('already_received');return
    out.mkdir(parents=True,exist_ok=True)
    with tarfile.open(archive) as tf:
        for member in tf.getmembers():
            if not member.isfile() or not (out/member.name).resolve().is_relative_to(out):raise ValueError('invalid archive member')
        tf.extractall(out)
    if read(out/'case.json')!=read(case['file']):raise ValueError('received case differs from frozen source')
    atomic(out/'receipt.json',{'case_id':case_id,'source_case_sha256':case['sha256'],'archive_sha256':digest,'received_utc':utc(),'host':'local_wsl'})
    print('received')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--case-id');p.add_argument('--archive');p.add_argument('--digest');p.add_argument('--heartbeat',action='store_true');a=p.parse_args();main(a.root,a.case_id,a.archive,a.digest,a.heartbeat)
