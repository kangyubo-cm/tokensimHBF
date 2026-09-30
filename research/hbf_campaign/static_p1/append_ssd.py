"""Freeze the original approved A1 controls for the five retained models."""
import argparse,copy,json,hashlib,subprocess
from pathlib import Path
from .common import read,sha,atomic,utc
MODELS=['M1','M3','M4','M5','M6']
TRACES=['traceA','traceB','coder','thinking']
def prepare(repo,base_root,output):
    repo=Path(repo).resolve();base_root=Path(base_root).resolve();output=Path(output).resolve()
    if output.exists():raise FileExistsError('addition is immutable')
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip()
    if subprocess.check_output(['git','status','--porcelain','--untracked-files=no'],cwd=repo,text=True).strip():raise ValueError('dirty release')
    source=repo/'research/campaigns/hbf_arch_v1/manifests/a1_32case_411dd43_cpu_8a27e150.json'
    approved=read(source);source_digest=sha(source);base=read(base_root/'manifest.json');cases=[];checks=[];hashes={}
    def verified_hash(path):
        if path not in hashes:hashes[path]=sha(path)
        return hashes[path]
    def relocate(x,old):
        if isinstance(x,dict):return {k:relocate(v,old) for k,v in x.items()}
        if isinstance(x,list):return [relocate(v,old) for v in x]
        return str(repo/x[len(old)+1:]) if isinstance(x,str) and x.startswith(old+'/') else x
    for model in MODELS:
        for trace in TRACES:
            original=next(c for c in approved['cases'] if c['model']['id']==model and c['architecture']['id']=='A1' and c['trace']['id']==trace)
            baseline_ref=next(c for c in base['cases'] if c['model']==model and c['architecture']=='A3' and c['trace']==trace)
            baseline=read(baseline_ref['file']);case=relocate(copy.deepcopy(original),original['code']['root'])
            for key in ['id','profile_sha256','tp','pp','dp','ep','precision']:
                if case['model'][key]!=baseline['model'][key]:raise ValueError('paired model mismatch '+key)
            if case['serving']!=baseline['serving']:raise ValueError('paired serving differs')
            if case['fabric']['profile_sha256']!=baseline['fabric']['profile_sha256']:raise ValueError('fabric differs')
            for group,filekey,hashkey in [('model','profile_file','profile_sha256'),('architecture','profile_file','profile_sha256'),('fabric','profile_file','profile_sha256'),('model','approved_spec_file','approved_spec_sha256'),('architecture','approved_spec_file','approved_spec_sha256'),('fabric','approved_spec_file','approved_spec_sha256'),('runtime','model_psla_file','model_psla_sha256'),('runtime','cluster_file','cluster_sha256'),('runtime','memory_system_profile_file','memory_system_profile_sha256'),('tensor_residency_ledger','file','sha256')]:
                if verified_hash(case[group][filekey])!=case[group][hashkey]:raise ValueError('approved file changed '+case[group][filekey])
            profile=read(case['runtime']['memory_system_profile_file'])
            if profile['mode']!='hbm_ssd' or profile['stacks']!=4 or profile['share_primary_entry'] or profile['gc_status']!='not_modeled':raise ValueError('bad SSD path')
            case['trace']=copy.deepcopy(baseline['trace']);case['smoke_expected']=copy.deepcopy(baseline['smoke_expected'])
            case['code']={'root':str(repo),'commit':commit,'dirty':False}
            case['case_id']='static-p1-'+model.lower()+'-a1-'+trace.lower()+'-b200-off-q4';case['batch']=3
            case['source_approval']={'manifest':source.name,'manifest_sha256':source_digest,'commit':original['code']['commit'],'configuration_sha256':original['configuration_sha256']}
            case['paired_hbf_case']={'case_id':baseline['case_id'],'sha256':baseline_ref['sha256'],'scientific_worker_commit':baseline['code']['commit'],'note':'unchanged core; new runner enables A1 and separate SSD reporting; same model/serving/fabric/full trace'}
            case['recording']=copy.deepcopy(baseline['recording'])
            case['policy']={'mapping':'existing_four_drive_striping_finite_hbm_lru','queue':'isolated_queue0_reference','backend':'original_exact_bulk_idle_memo_ssd','gc':'not_modeled/accounting_only','flashaccel_like':False,'hbflex_like':False}
            case['storage_assumptions']={'ssd_small_io':'grade_D_derived_reference_not_hardware_calibrated','physical_page_counter_scope':'page-rounded SSD interface IO; NAND internals/GC/WAF/endurance not_modeled','hbm_capacity_bytes_per_gpu':profile['hbm_cache_bytes_per_stack']*profile['stacks'],'ssd_capacity_bytes_per_gpu':profile['media_capacity_bytes_per_stack']*profile['stacks'],'no_host_dram_cache':True}
            case.pop('configuration_sha256',None);case['configuration_sha256']=hashlib.sha256(json.dumps(case,sort_keys=True,separators=(',',':')).encode()).hexdigest()
            path=output/'cases'/(case['case_id']+'.json');atomic(path,case)
            cases.append({'case_id':case['case_id'],'file':str(path),'sha256':sha(path),'batch':3,'model':model,'architecture':'A1','trace':trace,'code_commit':commit})
            checks.append({'case_id':case['case_id'],'paired_case_id':baseline['case_id'],'source_profiles_match':True,'model_precision_parallelism_match':True,'serving_match':True,'fabric_match':True,'trace_plan_sha256':case['trace']['plan_sha256']})
    assert len(cases)==20 and len({c['case_id'] for c in cases})==20
    atomic(output/'manifest.json',{'schema':'static-p1-addition-v1','created_utc':utc(),'code_commit':commit,'repo':str(repo),'cases':cases,'scope':'five retained models A1 SSD four full traces; append after current40','source_manifest_sha256':source_digest})
    atomic(output/'configuration_checks.json',{'passed':True,'case_count':20,'checks':checks})
    print(json.dumps({'manifest':str(output/'manifest.json'),'cases':20,'checks':'passed','commit':commit}))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--repo',required=True);p.add_argument('--base-root',required=True);p.add_argument('--output',required=True);a=p.parse_args();prepare(a.repo,a.base_root,a.output)
