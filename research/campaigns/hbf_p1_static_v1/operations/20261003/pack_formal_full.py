"""One shared formal queue, multiple disjoint Slurm allocations, no duplicate attempts."""
import argparse,fcntl,json,os,subprocess,time,hashlib,tarfile
from pathlib import Path
R=Path('/public/home/scnpaqqpka/HBFidea');PY=R/'envs/cpu310/bin/python'
def atomic(p,x):
 t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(x,indent=2)+'\n');t.replace(p)
def verify(folder):
 c=json.loads((folder/'case.json').read_text());s=json.loads((folder/'summary.json').read_text())
 if s['state']!='succeeded':raise ValueError('incomplete simulator result')
 expected={}
 for line in Path(c['trace']['plan_file']).open():
  x=json.loads(line);expected[int(x['chat_id'])]=(x['input_length'],x['output_length'])
 seen=set();pin=pout=0
 for line in (folder/'requests.jsonl').open():
  x=json.loads(line);k=int(x['id']);a,b=expected[k]
  if k in seen or x['status']!='succeeded' or (x['requested_input_tokens'],x['requested_output_tokens'],x['produced_output_tokens'])!=(a,b,b):raise ValueError('request identity/length mismatch')
  seen.add(k);pin+=a;pout+=b
 if seen!=set(expected) or (len(seen),pin,pout)!=(s['requests'],s['input_tokens'],s['output_tokens']):raise ValueError('complete cohort mismatch')
 if s['gc']['latency'] is not None or s['gc']['gc_waf'] is not None:raise ValueError('GC critical path')
 for n in ['operator_windows','memory_link_windows','counter_windows','dynamic_batch_windows','capabilities']:
  if not (folder/(n+'.jsonl')).exists() or (folder/(n+'.jsonl')).stat().st_size==0:raise ValueError('missing fine-grain stream '+n)
 return {'case_id':c['case_id'],'independent_review':'passed','full_trace_cohort':True,'full_outputs':True,'requests':len(seen),'input_tokens':pin,'output_tokens':pout,'commit':c['code']['commit']}
def archive(folder,campaign):
 result=verify(folder);atomic(folder/'manager_independent_review.json',result)
 out=campaign/'archives';out.mkdir(exist_ok=True);p=out/(folder.name+'.tar.gz');t=p.with_suffix('.partial')
 with tarfile.open(t,'w:gz',compresslevel=1) as tar:tar.add(folder,arcname=folder.name)
 h=hashlib.sha256()
 with t.open('rb') as f:
  for b in iter(lambda:f.read(8388608),b''):h.update(b)
 t.replace(p);result.update(archive=str(p),sha256=h.hexdigest(),bytes=p.stat().st_size,state='reviewed_archived',raw_outputs_retained=True)
 atomic(folder/'FORMAL_ARCHIVE_RECEIPT.json',result);return result
def claim(campaign,scope,job,pool):
 lock=(campaign/'QUEUE.lock').open('a')
 with lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  manifest=json.loads((campaign/'MANIFEST.json').read_text());claims=campaign/'claims';claims.mkdir(exist_ok=True)
  for row in manifest['cases']:
   if row.get('scope')!=scope or not row.get('ready',False):continue
   cp=claims/(row['case_id']+'.json')
   if cp.exists():continue
   if Path(row['output']).exists():raise ValueError('unclaimed output exists; do not overwrite '+row['case_id'])
   atomic(cp,{'row':row,'job':job,'cpu_pool':pool,'claimed_time':time.time()});return row
  return None
def main():
 a=argparse.ArgumentParser();a.add_argument('--campaign',required=True);a.add_argument('--scope',choices=['main','extra'],required=True);o=a.parse_args()
 X=Path(o.campaign);job=os.environ['SLURM_JOB_ID'];granted=sorted(os.sched_getaffinity(0));slots=len(granted)//8
 if slots<1:raise ValueError('insufficient granted CPUs')
 pools=[granted[i*8:(i+1)*8] for i in range(slots)];active={};terminal=[]
 env={**os.environ,**{k:'1' for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']},'TOKENSIM_RANK_SHARED_STEP_BYTES':'134217728','TOKENSIM_HOST_TEMPLATE_SPILL_ROOT':str(R/'cache/templates'),'TMPDIR':str(R/'tmp')}
 idle_since=None
 while True:
  for slot,item in list(active.items()):
   rc=item['process'].poll()
   if rc is None:continue
   record={'case_id':item['row']['case_id'],'exit_code':rc,'full_trace':True,'performance':None}
   if rc==0:
    try:record.update(archive(Path(item['row']['output']),X))
    except Exception as e:record.update(state='review_failed',reason=repr(e))
   else:record['state']='execution_failed'
   atomic(X/'claims'/(item['row']['case_id']+'.terminal.json'),record);terminal.append(record);del active[slot]
  for slot in range(slots):
   if slot in active:continue
   row=claim(X,o.scope,job,pools[slot])
   if row is None:continue
   repo=Path(row['repo']);env_case={**env,'PYTHONPATH':str(repo)+':'+str(repo/'tokensim-hbf')}
   log=(X/'logs'/(row['case_id']+'.log'));log.parent.mkdir(exist_ok=True)
   with log.open('ab') as stream:
    proc=subprocess.Popen([str(PY),'-m','research.hbf_campaign.static_p1.run','--case',row['case'],'--output',row['output'],'--repo',str(repo)],cwd=repo,env=env_case,stdout=stream,stderr=subprocess.STDOUT,preexec_fn=lambda pool=pools[slot]:os.sched_setaffinity(0,set(pool)))
   active[slot]={'row':row,'process':proc};atomic(X/'claims'/(row['case_id']+'.running.json'),{'case_id':row['case_id'],'pid':proc.pid,'job':job,'cpu_pool':pools[slot]})
  atomic(X/('STATE-'+job+'.json'),{'active':[{'case_id':i['row']['case_id'],'pid':i['process'].pid,'slot':s} for s,i in active.items()],'terminal':terminal,'scope':o.scope,'cpu_pools':pools,'time':time.time()})
  manifest=json.loads((X/'MANIFEST.json').read_text())
  if not active:
   if manifest.get('sealed',False):break
   if idle_since is None:idle_since=time.time()
   # Preparing a full manifest must not keep a paid idle allocation indefinitely.
   if time.time()-idle_since>900:break
  else:idle_since=None
  time.sleep(10)
 atomic(X/('TERMINAL-'+job+'.json'),{'terminal':terminal,'scope':o.scope,'all_claimed_cases_terminal':True})
if __name__=='__main__':main()
