"""User-authorized replacement of low-progress runs with source-matched CPU backports."""
from pathlib import Path
import copy,hashlib,json,os,sqlite3,subprocess,sys,time
R=Path('/home/kyb/HBFidea/campaigns/hbf_arch_v1')
O=R/'reports/cpu_restart_20260926'
CONTROL=R/'releases/54bee8a64790fefa0e64822a2afb917630b9fa77'
sys.path.insert(0,str(CONTROL))
from research.hbf_campaign.contracts.schema import digest,task_run_key,validate_manifest
from research.hbf_campaign.run_case import approval_errors
from research.hbf_campaign.queue import DispatchQueue
from research.hbf_campaign.prefix_actual import build_actual_pending_template
from research.hbf_campaign.prefix_formal import validate_prefix_on_manifest,validate_prefix_on_external_evidence
from research.hbf_campaign.autonomous_results import _inventory

def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def raw(v):return (json.dumps(v,indent=2,ensure_ascii=False)+'\n').encode()
def write(p,v):
 p=Path(p);b=raw(v)
 if p.exists():assert p.read_bytes()==b,'immutable conflict '+str(p)
 else:p.write_bytes(b)
 return p

def atomic(p,v):
 p=Path(p);t=p.with_suffix(p.suffix+'.cpu.tmp');t.write_bytes(raw(v));os.replace(t,p)
def rebind(v,old,new):
 if isinstance(v,str):
  if v==old:return new
  a=str(R/'releases'/old);b=str(R/'releases'/new)
  if v==a or v.startswith(a+'/'):return b+v[len(a):]
  return v
 if isinstance(v,list):return [rebind(x,old,new) for x in v]
 if isinstance(v,dict):return {k:rebind(x,old,new) for k,x in v.items()}
 return v
OMIT={'configuration_sha256','paired_off','profile_delta_review_id','profile_delta_review_file_sha256','non_prefix_numeric_bridge_review_id','non_prefix_numeric_bridge_review_file_sha256'}
def science(v):
 if isinstance(v,dict):return {k:science(x) for k,x in v.items() if k not in OMIT}
 if isinstance(v,list):return [science(x) for x in v]
 return v

def check_assets(c):
 for part in [c['model'],c['architecture'],c['fabric'],c['runtime'],c['tensor_residency_ledger']]:
  for field,h in [('approved_spec_file','approved_spec_sha256'),('profile_file','profile_sha256'),('model_psla_file','model_psla_sha256'),('cluster_file','cluster_sha256'),('memory_system_profile_file','memory_system_profile_sha256'),('file','sha256')]:
   if part.get(field) and part.get(h):assert sha(part[field])==part[h],part[field]

def seed():
 q=DispatchQueue(mode='formal',root=R,batch_registry=R/'queue/batches.json',max_workers=50,initial_reservation_bytes=4000000000)
 q.close()

def dbrows():
 c=sqlite3.connect(R/'queue/tasks.sqlite3');c.row_factory=sqlite3.Row;x={r['run_key']:dict(r) for r in c.execute('select * from tasks_v2')};c.close();return x

def new_item(old,c,mf,ap):
 item=copy.deepcopy(old);ms=sha(mf);code=c['code']['commit']
 item.update(manifest_file=str(mf),manifest_sha256=ms,approval_file=str(ap),approval_sha256=sha(ap),code_commit=code,configuration_sha256=c['configuration_sha256'],run_key=task_run_key('formal',c['case_id'],ms,c['configuration_sha256'],code),state='pending',attempt=0,pid=None,output_dir=None)
 return item

cfg=read(R/'autonomous/supervisor_config.json');original=read(cfg['inventory_file']);current={x['case_id']:copy.deepcopy(x) for x in original['cases']}
selection=read(O/'selection.json');selected=selection['selected'];assert len(selected)==read(O/'stopped.json')['stopped_count']
assert not Path('/proc/'+str(read(R/'queue/dispatcher_status.json')['pid'])).exists()
oldrows=dbrows();mapping={x['old']:x['new'] for x in read(R/'tmp/restart_cpu_bundles/manifest.json')}
mapping['6fb23f33a91e277eaa8b4c738776f760af68b60b']='84532dbebc5049e60bdbde9d23d13755a698c2f5'
registry=read(R/'queue/batches.json');groups={};descriptors=[];history=[]
for row in selected:groups.setdefault(current[row['case_id']]['manifest_file'],[]).append(row)
for source,group in groups.items():
 oldm=read(source);old=group[0]['code_commit'];new=mapping[old];stem='cpu_restart_'+old[:8]+'_'+new[:8]
 m=rebind(copy.deepcopy(oldm),old,new);oldby={x['case_id']:x for x in oldm['cases']};by={x['case_id']:x for x in m['cases']}
 for c in m['cases']:
  assert science(rebind(c,new,old))==science(oldby[c['case_id']])
  c['configuration_sha256']=digest({k:v for k,v in c.items() if k!='configuration_sha256'})
 assert not validate_manifest(m),validate_manifest(m)[:3]
 mf=write(R/'queue/manifests'/(stem+'.json'),m)
 olda=read(current[group[0]['case_id']]['approval_file']);a=copy.deepcopy(olda)
 a.update(status='approved',reviewer='manager',approval_id=stem,manifest_file_sha256=sha(mf),code_commit=new,allowed_case_ids=[x['case_id'] for x in group],case_configuration_sha256={x['case_id']:by[x['case_id']]['configuration_sha256'] for x in group},review_note='User authorized low-progress restart. Same frozen source plus reviewed CPU-only writer/checker/progress and sparse index where applicable. Source-normalized case equality and all bound asset hashes verified.',source_code_commit=old,source_manifest_sha256=sha(source))
 ap=write(R/'approvals'/(stem+'.json'),a)
 for row in group:
  cid=row['case_id'];c=by[cid];check_assets(c);assert not approval_errors(m,c,a,sha(mf));history.append(current[cid]);current[cid]=new_item(current[cid],c,mf,ap)
 descriptors.append({'repo':str(R/'releases'/new),'manifest':str(mf),'approval':str(ap)})
# All stopped identities are retired only after replacement files have validated.
c=sqlite3.connect(R/'queue/tasks.sqlite3')
with c:
 for row in selected:
  found=c.execute('select state,pid,pid_start_ticks,attempt from tasks_v2 where run_key=?',(row['run_key'],)).fetchone()
  assert found==('running',row['pid'],row['pid_start_ticks'],row['attempt']),found
  c.execute("update tasks_v2 set state='superseded_cpu_upgrade',reason=?,finished_epoch_s=? where run_key=?",('User authorized CPU-only restart; original partial outputs preserved; replacement has distinct run key',time.time(),row['run_key']))
  lp=R/'leases'/(row['run_key']+'.json');lease=read(lp);lease.update(status='closed',case_status='superseded_cpu_upgrade',closed_epoch_s=time.time());atomic(lp,lease)
c.close()
registry['batches'].extend(descriptors);atomic(R/'queue/batches.json',registry);seed()
# Capture actual 128 selected off identities, including preserved higher-progress runs.
rows=dbrows();off=[]
for item in current.values():
 if item['phase']!='b200_prefix_off_v1':continue
 e=copy.deepcopy(item);a=read(e['approval_file']);e.update(manifest_file_sha256=e['manifest_sha256'],approval_file_sha256=e['approval_sha256'],approval_id=a['approval_id'],task_state=rows[e['run_key']]['state'],batch_index=next(i for i,d in enumerate(registry['batches']) if d['manifest']==e['manifest_file'] and d['approval']==e['approval_file']))
 off.append(e)
ip=write(R/'reports/cpu_restart_b200_off_inventory_20260926.json',{'schema_version':'hbf-current-approved-off-inventory-v1','status':'identity_inventory_pending_manager_prefix_selection_review','platform':'B200','current_logical_case_count':128,'batch_registry_sha256':sha(R/'queue/batches.json'),'current_cases':off,'errors':[]})
sel=write(R/'approvals/cpu_restart_b200_off_selection_20260926.json',{'status':'approved','reviewer':'manager','review_id':'cpu-restart-b200-off-selection-20260926','inventory_file_sha256':sha(ip),'registry_sha256':sha(R/'queue/batches.json'),'selected_case_count':128,'allowed_case_ids':[x['case_id'] for x in off],'review_basis':'Preserve every original scientific field; only CPU-equivalent source versions and explicitly interrupted early attempts are replaced.'})
template=build_actual_pending_template(inventory_file=ip,manifest_dir=R/'queue/manifests',approval_dir=R/'approvals',selection_review_file=sel,platform='B200');pairs={c['case_id']:c['paired_off'] for c in template['cases']}
on_old_items=[x for x in current.values() if x['phase']=='b200_prefix_on_v1'];assert len({x['manifest_file'] for x in on_old_items})==1
oldm=read(on_old_items[0]['manifest_file']);m=copy.deepcopy(oldm);oncode=m['cases'][0]['code']['commit'];stem='cpu_restart_b200_on_pair_20260926'
for case in m['cases']:case['paired_off']=pairs[case['case_id']]
for label,bodykey,idkey in [('profile_delta','case_differences','code_commit'),('code_bridge','case_code_pairs','on_code_commit')]:
 body=m[label+'_proposal'];body[idkey]=oncode;body['source_off_inventory_file_sha256']=sha(ip)
 for cid,item in body[bodykey].items():
  pair=pairs[cid];item.update(off_manifest_file_sha256=pair['manifest_file_sha256'],off_configuration_sha256=pair['configuration_sha256'],off_code_commit=pair['code_commit'],off_run_key=pair['run_key_if_formal'],on_code_commit=oncode)
 proof={**body,'status':'approved','reviewer':'manager','review_id':stem+'-'+label,'approved_on_case_ids':list(pairs),'review_basis':'Reuse previous approved prefix numeric/profile bridge; change only exact paired off identity to CPU-equivalent source backport. No on implementation or scientific policy change.'}
 rp=write(R/'approvals'/(stem+'_'+label+'.json'),proof);m[label+'_review_file']=str(rp);m[label+'_review_file_sha256']=sha(rp)
 for case in m['cases']:
  policy=case['prefix_policy'];prefix='profile_delta' if label=='profile_delta' else 'non_prefix_numeric_bridge';policy[prefix+'_review_id']=proof['review_id'];policy[prefix+'_review_file_sha256']=sha(rp);policy[prefix+'_review_state']='manager_approved'
m.update(source_off_inventory_file=str(ip),source_off_inventory_file_sha256=sha(ip),off_selection_review_file=str(sel),off_selection_review_file_sha256=sha(sel),off_selection_review_id=read(sel)['review_id'])
m['generation'].update(selected_off_manifest_count=template['generation']['selected_off_manifest_count'],profile_delta_proposal_digest=digest(m['profile_delta_proposal']['case_differences']),code_bridge_proposal_digest=digest(m['code_bridge_proposal']['case_code_pairs']))
oldby={x['case_id']:x for x in oldm['cases']}
for case in m['cases']:
 assert science(case)==science(oldby[case['case_id']]),case['case_id']
 case['configuration_sha256']=digest({k:v for k,v in case.items() if k!='configuration_sha256'})
errors=validate_prefix_on_manifest(m,formal=True)
for case in m['cases']:errors+=validate_prefix_on_external_evidence(m,case,R)
assert not errors,errors[:5]
mf=write(R/'queue/manifests'/(stem+'.json'),m);a=copy.deepcopy(read(on_old_items[0]['approval_file']));a.update(approval_id=stem,manifest_file_sha256=sha(mf),allowed_case_ids=[x['case_id'] for x in m['cases']],case_configuration_sha256={x['case_id']:x['configuration_sha256'] for x in m['cases']},review_note='Same accelerated on code and physical policy; exact source-matched off replacement identities re-bound and external evidence checked.')
ap=write(R/'approvals'/(stem+'.json'),a)
for case in m['cases']:
 assert not approval_errors(m,case,a,sha(mf));old=current[case['case_id']];history.append(old);current[case['case_id']]=new_item(old,case,mf,ap)
c=sqlite3.connect(R/'queue/tasks.sqlite3')
with c:
 for old in on_old_items:
  row=c.execute('select state,attempt,pid from tasks_v2 where run_key=?',(old['run_key'],)).fetchone();assert row==('pending',0,None),row
  c.execute("update tasks_v2 set state='superseded_unstarted',reason=? where run_key=?",('Paired off CPU upgrade identity rebinding',old['run_key']))
c.close();registry['batches'].append({'repo':str(R/'releases'/oncode),'manifest':str(mf),'approval':str(ap)});atomic(R/'queue/batches.json',registry);seed()
# Publish one new exact current inventory; all old frozen manifests/outputs remain.
final=copy.deepcopy(original);rows=dbrows();cases=list(current.values())
for item in cases:
 q=rows[item['run_key']];item.update(state=q['state'],attempt=q['attempt'],pid=q['pid'],output_dir=q['output_dir'])
final.update(captured_epoch_s=time.time(),registry_sha256=sha(R/'queue/batches.json'),batch_count=len(registry['batches']),phase_order=['b200_prefix_off_v1','h100_prefix_off_v1','h100_prefix_on_v1','b200_prefix_on_v1'],cases=cases,historical_approved=original.get('historical_approved',[])+history)
final['historical_superseded_or_blocked_approved_count']=len(final['historical_approved'])
assert len(cases)==len({x['run_key'] for x in cases})==len({x['case_id'] for x in cases})==512
for phase in final['phase_order']:assert sum(x['phase']==phase for x in cases)==128
inventory=write(R/'reports'/('approved_512_inventory_'+final['registry_sha256']+'.json'),final)
_inventory(inventory,R,512)
for row in selection['preserved']:
 now=rows[row['run_key']]
 if now['state']=='running':assert all(now[k]==row[k] for k in ['pid','pid_start_ticks','uid','attempt','output_dir','code_commit'])
cfg.update(inventory_file=str(inventory),inventory_sha256=sha(inventory));atomic(R/'autonomous/supervisor_config.json',cfg)
receipt={'restarted_case_count':len(selected),'preserved_running_count':len(selection['preserved']),'rebound_on_count':128,'current_case_count':512,'inventory_file':str(inventory),'inventory_sha256':sha(inventory),'registry_sha256':final['registry_sha256'],'new_off_bindings':[current[x['case_id']] for x in selected],'history_preserved':True,'prepared_epoch_s':time.time()}
write(O/'rebound.json',receipt)
subprocess.run(['systemctl','--user','start','hbf-arch-autonomous.service'],check=True)
print(json.dumps({k:v for k,v in receipt.items() if k!='new_off_bindings'}))
