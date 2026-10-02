"""Freeze original approved static P1 configurations, with no model adaptation."""
import argparse,copy,json,subprocess,hashlib
from pathlib import Path
from .common import read,atomic,sha,utc
TRACES=['traceA','traceB','coder','thinking']
def prepare(repo,root,plans):
    repo=Path(repo).resolve();root=Path(root).resolve();plans=Path(plans).resolve()
    if (root/'manifest.json').exists():raise FileExistsError('manifest already frozen')
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip()
    if subprocess.check_output(['git','status','--porcelain','--untracked-files=no'],cwd=repo,text=True).strip():raise RuntimeError('commit code first')
    sources=read(repo/'research/campaigns/hbf_p1_static_v1/approved_sources.json')
    traces={};smokes={}
    for t in TRACES:
        path=plans/(t+'_q4_root_v1.jsonl');meta=read(str(path)+'.meta.json')
        if sha(path)!=meta['plan_sha256']:raise ValueError('plan mismatch '+t)
        meta.update(id=t,plan_file=str(path),plan_metadata_file=str(path)+'.meta.json',source_file=meta.pop('source_path',None))
        traces[t]=meta
        rows=[]
        with path.open() as f:
            for i,line in enumerate(f):
                if i>=128:break
                rows.append(json.loads(line))
        smokes[t]={'request_count':128,'input_tokens':sum(x['input_length'] for x in rows),'output_tokens':sum(x['output_length'] for x in rows)}
    cases=[]
    def relocate(obj,oldroot):
        if isinstance(obj,dict):return {k:relocate(v,oldroot) for k,v in obj.items()}
        if isinstance(obj,list):return [relocate(v,oldroot) for v in obj]
        if isinstance(obj,str) and obj.startswith(oldroot+'/'):return str(repo/obj[len(oldroot)+1:])
        return obj
    for item in sources:
        old=item['case'];case=relocate(copy.deepcopy(old),old['code']['root'])
        for label in ['model','architecture','fabric']:
            for filekey,shakey in [('profile_file','profile_sha256'),('approved_spec_file','approved_spec_sha256')]:
                if sha(case[label][filekey])!=case[label][shakey]:raise ValueError(label+' source changed')
        for key in ['model_psla','cluster','memory_system_profile']:
            if sha(case['runtime'][key+'_file'])!=case['runtime'][key+'_sha256']:raise ValueError(key+' changed')
        ledger=case['tensor_residency_ledger'];current=sha(ledger['file'])
        ledger['current_metadata_sha256']=current
        if current!=ledger['sha256']:
            if item['model'] not in ['M1','M2']:raise ValueError('unexpected ledger change')
            original=(repo/'research/campaigns/hbf_p1_static_v1/reference_ledgers'/Path(ledger['file']).name).read_bytes()
            if hashlib.sha256(original).hexdigest()!=ledger['sha256']:raise ValueError('original ledger identity')
            original_json=json.loads(original);current_json=read(ledger['file'])
            for rank in current_json['ranks']:
                rank['rows'][0]['cache_object_bytes_max']+=1
            if current_json!=original_json:raise ValueError('ledger change exceeds known one-byte rounding correction')
            dest=root/'reference_ledgers'/Path(ledger['file']).name;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(original)
            ledger.update(original_approved_file=str(dest),known_metadata_delta='current routed-expert max tile corrects 1573249 to 1573248 bytes; all state/KV/weight totals unchanged')
        case['source_approval']={'manifest':old['source_approved_manifest'],'commit':old['code']['commit'],'configuration_sha256':old['configuration_sha256']}
        case['code']={'root':str(repo),'commit':commit,'dirty':False}
        case['recording']={'id':'static_p1_compact_v1','window_s':10.0,'requests':'every_final_request','operators':'window_sum_by_kind_phase_rank','memory_links':'window_sum_by_resource_tensor_phase_rank','dynamic_batch':'per_replica_window','gc_latency':None,'gc_reclamation':'not_modeled/accounting_only','real_gc_waf':None,'lifetime':None}
        case['policy']={'mapping':'existing_static_round_robin_plane_striped','queue':'isolated_queue0_reference','backend':'original_exact_bulk_idle_memo','gc':'not_modeled/accounting_only','flashaccel_like':False,'hbflex_like':False}
        case['tensor_residency_ledger']=ledger
        for trace in TRACES:
            c=copy.deepcopy(case);c['trace']=traces[trace];c['smoke_expected']=smokes[trace]
            c['case_id']='static-p1-'+item['model'].lower()+'-'+item['architecture'].lower()+'-'+trace.lower()+'-b200-off-q4'
            c['batch']=1 if item['model'] in ['M1','M2','M3','M4'] else 2
            c.pop('configuration_sha256',None)
            c['configuration_sha256']=hashlib.sha256(json.dumps(c,sort_keys=True,separators=(',',':')).encode()).hexdigest()
            path=root/'cases'/(c['case_id']+'.json');atomic(path,c);cases.append({'case_id':c['case_id'],'file':str(path),'sha256':sha(path),'batch':c['batch'],'model':item['model'],'architecture':item['architecture'],'trace':trace})
    assert len(cases)==48 and sum(c['batch']==1 for c in cases)==32
    manifest={'schema':'static-p1-v1','created_utc':utc(),'code_commit':commit,'repo':str(repo),'root':str(root),'workers':32,'ram_budget_gib':192,'hostfree_gib':48,'disk_floor_gib':20,'smoke_ids':[c['case_id'] for c in cases if c['batch']==1 and c['trace']=='traceA'],'cases':cases,'gates':{'formal32':'all eight smoke128 pass','append16':'first32 all succeeded and postchecked; failure retains evidence and blocks automatic append'},'authorization':'latest user: smoke8 then immediate formal32 then append16, no extra manual approval'}
    atomic(root/'manifest.json',manifest);print(json.dumps({'manifest':str(root/'manifest.json'),'cases':48,'first_batch':32,'smokes':len(manifest['smoke_ids']),'commit':commit}))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--repo',required=True);p.add_argument('--root',required=True);p.add_argument('--plans',required=True);a=p.parse_args();prepare(a.repo,a.root,a.plans)
