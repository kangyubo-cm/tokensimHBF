"""Prepare immutable CPU-native replacements, leaving original evidence untouched."""
from pathlib import Path
import argparse,json,copy,hashlib,subprocess
from .common import read,sha,atomic,utc

def prepare(root,repo,output,ids):
    root=Path(root);repo=Path(repo);output=Path(output)
    if output.exists():raise FileExistsError('native manifest already exists')
    manifest=read(root/'manifest.json');override=read(root/'queue_override.json');cases=list(manifest['cases'])
    for extra in override.get('additional_manifests',[]):cases+=read(extra['file'])['cases']
    selected=[c for c in cases if c['case_id'] in ids]
    if len(selected)!=len(ids) or any(c['model'] not in ['M1','M3'] for c in selected):raise ValueError('native scope differs')
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip();build=read(repo/'tokensim-hbf/TokenSim/hardware/cpu_kernel_build.json')
    if sha(build['binary'])!=build['binary_sha256']:raise ValueError('native artifact differs')
    rows=[]
    def relocate(x,old):
        if isinstance(x,dict):return {k:relocate(v,old) for k,v in x.items()}
        if isinstance(x,list):return [relocate(v,old) for v in x]
        return str(repo/x[len(old)+1:]) if isinstance(x,str) and x.startswith(old+'/') else x
    for row in selected:
        old=read(row['file']);case=relocate(copy.deepcopy(old),old['code']['root'])
        case['case_id']=old['case_id']+'-cpu-native-v1';case['logical_experiment_id']=old.get('logical_experiment_id',old['case_id'])
        case['replaces']={'case_id':old['case_id'],'configuration_sha256':old['configuration_sha256'],'case_file_sha256':row['sha256'],'scientific_parameters':'unchanged; CPU implementation only'}
        case['code']={'root':str(repo),'commit':commit,'dirty':False}
        case['runtime']['cpu_acceleration']={'enabled':True,'binary_file':build['binary'],'binary_sha256':build['binary_sha256'],'source_sha256':build['source_sha256'],'implementation':'hybrid_cpu_native_v1'}
        for group,filekey,hashkey in [('model','profile_file','profile_sha256'),('architecture','profile_file','profile_sha256'),('fabric','profile_file','profile_sha256'),('runtime','model_psla_file','model_psla_sha256'),('runtime','cluster_file','cluster_sha256'),('runtime','memory_system_profile_file','memory_system_profile_sha256')]:
            if sha(case[group][filekey])!=case[group][hashkey]:raise ValueError('scientific input changed '+filekey)
        case.pop('configuration_sha256',None);case['configuration_sha256']=hashlib.sha256(json.dumps(case,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        f=output/'cases'/(case['case_id']+'.json');atomic(f,case);rows.append({**row,'case_id':case['case_id'],'file':str(f),'sha256':sha(f),'replaces_case_id':old['case_id'],'code_commit':commit})
    atomic(output/'manifest.json',{'schema':'static-p1-cpu-replacements-v1','created_utc':utc(),'repo':str(repo),'code_commit':commit,'native_binary_sha256':build['binary_sha256'],'cases':rows})
    print(json.dumps({'manifest':str(output/'manifest.json'),'count':len(rows),'commit':commit}))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--repo',required=True);p.add_argument('--output',required=True);p.add_argument('--ids-file',required=True);a=p.parse_args();prepare(a.root,a.repo,a.output,read(a.ids_file))
