from pathlib import Path
import json,time,subprocess,hashlib,tarfile
R=Path('/public/home/scnpaqqpka/HBFidea');OUT=R/'formal_results_verified';OUT.mkdir(exist_ok=True)
def verify(folder):
 c=json.loads((folder/'case.json').read_text());s=json.loads((folder/'summary.json').read_text());assert s['state']=='succeeded'
 expected={}
 for line in Path(c['trace']['plan_file']).open():
  x=json.loads(line);expected[int(x['chat_id'])]=(x['input_length'],x['output_length'])
 seen=set();inputs=outputs=0
 for line in (folder/'requests.jsonl').open():
  x=json.loads(line);key=int(x['id']);assert key not in seen and x['status']=='succeeded';a,b=expected[key]
  assert x['requested_input_tokens']==a and x['produced_output_tokens']==x['requested_output_tokens']==b;seen.add(key);inputs+=a;outputs+=b
 assert seen==set(expected) and (len(seen),inputs,outputs)==(s['requests'],s['input_tokens'],s['output_tokens'])
 assert s['gc']['latency'] is None and s['gc']['gc_waf'] is None
 assert all((folder/(n+'.jsonl')).stat().st_size>0 for n in ['operator_windows','memory_link_windows','counter_windows','dynamic_batch_windows','capabilities'])
 d={'independent_review':'passed','case_id':c['case_id'],'requests':len(seen),'input_tokens':inputs,'output_tokens':outputs,'full_trace':True,'code_commit':c['code']['commit'],'all_finegrain_preserved':True};(folder/'manager_independent_review.json').write_text(json.dumps(d,indent=2)+'\n')
 return d
for cycle in range(2879):
 manifests=[R/'formal48_20261003/MANIFEST_M2_K3.json',R/'m5_full_pending_20261003/PORTABLE_MANIFEST.json'];rows=[]
 for mf in manifests:
  if mf.exists():rows.extend(json.loads(mf.read_text())['cases'])
 states=[]
 for row in rows:
  folder=Path(row['output']);summary=folder/'summary.json';receipt=folder/'FORMAL_ARCHIVE_RECEIPT.json'
  if receipt.exists():states.append(json.loads(receipt.read_text()));continue
  if not summary.exists():continue
  try:
   s=json.loads(summary.read_text())
   if s['state']!='succeeded':states.append({'case_id':row['case_id'],'state':'failed','reason':s.get('reason'),'performance':None});continue
   result=verify(folder);arc=OUT/(row['case_id']+'.tar.gz');tmp=arc.with_suffix('.gz.partial')
   with tarfile.open(tmp,'w:gz',compresslevel=1) as tar:tar.add(folder,arcname=folder.name)
   h=hashlib.sha256()
   with tmp.open('rb') as f:
    for b in iter(lambda:f.read(4194304),b''):h.update(b)
   tmp.replace(arc);result.update(archive=str(arc),sha256=h.hexdigest(),source_outputs_retained=True,state='reviewed_archived');receipt.write_text(json.dumps(result,indent=2)+'\n');states.append(result)
  except Exception as e:states.append({'case_id':row['case_id'],'state':'review_failed','reason':repr(e),'performance':None})
 (OUT/'INDEX.json').write_text(json.dumps({'states':states,'official_only':True,'target_own_hpc_cases':21,'no_discovery_counted':True,'time':time.time()},indent=2)+'\n')
 # Live allocated-core-hour accounting. Never terminate anotherowner's repairjob.
 a=subprocess.run(['sacct','-X','-u','scnpaqqpka','-S','2026-10-02T00:00:00','-n','-P','-o','JobID,CPUTimeRAW'],capture_output=True,text=True,timeout=20);charges={}
 for line in a.stdout.splitlines():
  f=line.split('|')
  if len(f)>1 and f[1].isdigit() and '[' not in f[0]:charges[f[0]]=int(f[1])
 hours=sum(charges.values())/3600;(R/'FORMAL_CORE_HOURS.json').write_text(json.dumps({'whole_account_allocated_core_hours':hours,'limit':2000,'own_only_stop_threshold':1900,'time':time.time()})+'\n')
 if hours>=1900:
  jobs=['123508871','123511644'];(R/'FORMAL_BUDGET_HALT.json').write_text(json.dumps({'hours':hours,'own_job_ids_only':jobs,'rawpartialoutputsretained':True})+'\n');subprocess.run(['scancel','--signal=INT','--full',*jobs],capture_output=True);time.sleep(30);subprocess.run(['scancel',*jobs],capture_output=True);break
 if len(states)==len(rows) and all(d['state'] in ['reviewed_archived','failed'] for d in states):break
 time.sleep(60)
