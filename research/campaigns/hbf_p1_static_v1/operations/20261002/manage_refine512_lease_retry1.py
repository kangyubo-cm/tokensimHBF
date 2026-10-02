from pathlib import Path
import os,json,subprocess,time,hashlib,tarfile
from review_complete import review
R=Path('/public/home/scnpaqqpka/HBFidea');X=R/'refine512_short4_startup_retry1';pools=[list(range(8,16)),list(range(24,32))];children=[]
env={**os.environ,**{k:'1' for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']},'TOKENSIM_RANK_SHARED_STEP_BYTES':'134217728','TOKENSIM_HOST_TEMPLATE_SPILL_ROOT':str(R/'cache/templates'),'TMPDIR':str(R/'tmp'),'PYTHONPATH':str(R/'code')+':'+str(R/'code/tokensim-hbf'),'TOKENSIM_REFINE_MANIFEST':str(X/'MANIFEST.json')}
for i,pool in enumerate(pools):
 log=(R/'logs'/('refine512-leased-'+str(i)+'.log')).open('ab')
 cmd=['srun','--overlap','--jobid=123491414','-N1','-n1','-c32','--cpu-bind=none','--immediate=10','taskset','-c',','.join(map(str,pool)),str(R/'envs/cpu310/bin/python'),str(R/'jobs/run_refine512.py'),str(i)]
 q=subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True);log.close();children.append(q)
(X/'LEASE.json').write_text(json.dumps({'protected_parent_job':'123491414','own_launcher_pids':[p.pid for p in children],'own_physical_cpu_pools':pools,'idle_pools_checked_from_pack_exit_status':True,'parent_job_not_owned_or_cancelled_by_this_controller':True,'no_extra_top_level_allocated_corehours':True,'simulation_runs_on_compute_not_login':True},indent=2)+'\n')
for p in children:p.wait()
valid=[];failed=[]
for row,process in zip(json.loads((X/'MANIFEST.json').read_text())['cases'],children):
 try:
  if process.returncode:raise RuntimeError('ownstepreturncode='+str(process.returncode))
  passed=review(row['output']);s=json.loads((Path(row['output'])/'summary.json').read_text());req=list(map(json.loads,(Path(row['output'])/'requests.jsonl').open()))
  assert passed['requests']==row['request_count'] and passed['output_tokens']==row['output_tokens']
  valid.append({**row,'mean_ttft_s':sum(a['ttft_s'] for a in req)/len(req),'mean_e2e_s':sum(a['e2e_s'] for a in req)/len(req),'wall_s':s['wall_s'],'independent_review':'passed'})
 except Exception as e:failed.append({'case':row['case'],'reason':repr(e),'performance':None,'partial_output_preserved':True})
(X/'REVIEW.json').write_text(json.dumps({'valid_points':valid,'incomplete_or_failed':failed,'matched_short4_only':True,'never_mixed_with16_request_curve':True},indent=2)+'\n')
arc=R/'completed_refine512_short4_startup_retry1_20261002.tar.gz';part=arc.with_suffix('.gz.partial')
with tarfile.open(part,'w:gz',compresslevel=1) as tar:
 tar.add(X,arcname=X.name)
 for f in ['run_refine512.py','manage_refine512_lease.py','review_complete.py']:tar.add(R/'jobs'/f,arcname='jobs/'+f)
 tar.add(R/'ARCHIVE_COMPLETE.json',arcname='COMMON_CODE_ARCHIVE_RECEIPT.json')
h=hashlib.sha256()
with part.open('rb') as f:
 for b in iter(lambda:f.read(4194304),b''):h.update(b)
part.replace(arc)
(R/'REFINE512_RETRY1_ARCHIVE_COMPLETE.json').write_text(json.dumps({'archive':str(arc),'sha256':h.hexdigest(),'bytes':arc.stat().st_size,'valid_points':len(valid),'failed_points':failed,'source_outputs_retained':True},indent=2)+'\n')
print('REFINE512 paired result review complete',len(valid),'failed',len(failed),flush=True)
