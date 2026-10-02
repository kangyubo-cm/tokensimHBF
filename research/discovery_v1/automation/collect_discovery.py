"""Independent request/result check, compact curve report and verified lab archive."""
from pathlib import Path
import csv,hashlib,json,math,os,shutil,time
ROOT=Path('/home/kyb/HBFidea/discovery_v1/axis16_v2')
LAB=Path('/mnt/n0n1/kyb/tokensimHBF_discovery_v2_20261002')

def write(p,d):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix('.tmp');q.write_text(json.dumps(d,indent=2)+'\n');os.replace(q,p)
def rows(p):return [json.loads(l) for l in Path(p).read_text().splitlines()]
def review(out,c):
 sim=out/'simulator';s=json.loads((sim/'summary.json').read_text());r=rows(sim/'requests.jsonl');plan=rows(c['plan_file']);expected={int(x['chat_id']):x for x in plan}
 assert s['state']=='succeeded' and len(r)==c['request_count']==len(expected)
 assert {int(x['id']) for x in r}==set(expected)
 for x in r:
  e=expected[int(x['id'])]
  assert x['status']=='succeeded' and x['requested_input_tokens']==e['input_length'] and x['requested_output_tokens']==x['produced_output_tokens']==e['output_length']
 assert s['input_tokens']==c['input_tokens'] and s['output_tokens']==c['output_tokens']
 assert hashlib.sha256(Path(c['plan_file']).read_bytes()).hexdigest()==c['plan_sha256']
 assert s['gc']['latency'] is None and s['gc']['gc_waf'] is None
 assert not any(s['policy'].get(x) for x in ['runtime_rebalance','hot_plane_offload','lifetime_packing'])
 streams=['dynamic_batch_windows.jsonl','operator_windows.jsonl','memory_link_windows.jsonl','counter_windows.jsonl','capabilities.jsonl']
 for name in streams:assert (sim/name).is_file()
 batch=rows(sim/'dynamic_batch_windows.jsonl');batch=[x for x in batch if x.get('rank_id')==0]
 counter=s['node_counter_sum'];service=sum(x['service_s'] for x in batch)
 return {'independent_review':'passed','case_id':c['case_id'],'model':c['model_key'],'context_tokens':c['context_tokens'],'context_definition':c['context_definition'],'QPS':c['QPS'],'arrival_pattern':c['arrival_pattern'],'request_count':len(r),'synthetic_stress':c['synthetic_stress'],'mean_ttft_s':sum(x['ttft_s'] for x in r)/len(r),'mean_tpot_s':sum(x['tpot_s'] for x in r)/len(r),'mean_e2e_s':sum(x['e2e_s'] for x in r)/len(r),'running_max':max(x['running_max'] for x in batch),'waiting_max':max(x['waiting_max'] for x in batch),'time_weighted_running':sum(x['batch_time_integral'] for x in batch)/service if service else None,'wall_s':s['wall_s'],'virtual_duration_s':s['virtual_duration_s'],'logical_state_read_bytes':counter.get('logical_state_read_bytes'),'logical_kv_read_bytes':counter.get('logical_kv_read_bytes'),'logical_expert_weight_read_bytes':counter.get('logical_expert_weight_read_bytes'),'backing_read_bytes':counter.get('h2f_read_bytes'),'backing_write_bytes':counter.get('h2f_write_bytes'),'stall_s_node_rank_sum':counter.get('exposed_stall_s'),'gc_waf':None,'wear_lifetime':None,'transient_discovery_only':True,'source_start_ordinal':c['source_start_ordinal'],'source_end_ordinal':c['source_end_ordinal']}
def archive(out):
 target=LAB/'results'/out.name
 if (target/'ARCHIVE_VERIFIED.json').is_file():return
 target.mkdir(parents=True,exist_ok=True);evidence=[]
 for f in out.rglob('*'):
  if not f.is_file():continue
  dest=target/f.relative_to(out);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(f,dest)
  digest=hashlib.sha256(f.read_bytes()).hexdigest();assert hashlib.sha256(dest.read_bytes()).hexdigest()==digest
  evidence.append({'path':str(f.relative_to(out)),'sha256':digest,'bytes':f.stat().st_size})
 write(target/'ARCHIVE_VERIFIED.json',{'files':evidence,'verified':True})
def main():
 os.sched_setaffinity(0,{0,26})
 while True:
  state=json.loads((ROOT/'queue_state.json').read_text());reports=[];failures={}
  for cid,row in state['cases'].items():
   out=Path(row['output'])
   if row['state']=='reviewed_discovery_complete':
    try:
     c=row['case'];p=out/'independent_review.json'
     report=json.loads(p.read_text()) if p.exists() else review(out,c)
     if not p.exists():write(p,report)
     reports.append(report);archive(out)
    except Exception as e:failures[cid]=repr(e)
   elif row['state']!='running':archive(out)
  write(ROOT/'DISCOVERY_REPORT.json',{'complete_reviewed_points':len(reports),'total_planned':16,'scientific_review_failures':failures,'points':reports,'warning':'16 consecutive requests, transient discovery; not full-production or steady-state claims. Unsupported model contexts architectural stress.'})
  if reports:
   tmp=ROOT/'DISCOVERY_REPORT.csv.tmp'
   with tmp.open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(reports[0]));w.writeheader();w.writerows(reports)
   os.replace(tmp,ROOT/'DISCOVERY_REPORT.csv')
  for name in ['DISCOVERY_REPORT.json','DISCOVERY_REPORT.csv','manifest.json','queue_state.json']:
   if (ROOT/name).exists():LAB.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/name,LAB/name)
  if len(state['cases'])==16 and all(x['state']!='running' for x in state['cases'].values()):break
  time.sleep(60)
if __name__=='__main__':main()
