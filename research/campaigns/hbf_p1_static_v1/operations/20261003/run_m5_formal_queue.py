from pathlib import Path
import json,subprocess,os,time
R=Path('/public/home/scnpaqqpka/HBFidea');X=R/'m5_full_pending_20261003';rows=json.loads((X/'PORTABLE_MANIFEST.json').read_text())['cases'];env={**os.environ,'PYTHONPATH':str(R/'code')+':'+str(R/'code/tokensim-hbf'),'TOKENSIM_RANK_SHARED_STEP_BYTES':'134217728','TOKENSIM_HOST_TEMPLATE_SPILL_ROOT':str(R/'cache/m5templates'),'TMPDIR':str(R/'tmp'),**{k:'1' for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']}}
# No croppedinputs: whole official cases, original TP4DP2 bundle.
rows.sort(key=lambda d:('thinking' not in d['case_id'],'tracea' not in d['case_id'],d['case_id']))
for d in rows:
 out=Path(d['output']);repo=Path(d.get('repo',str(R/'code')));env['PYTHONPATH']=str(repo)+':'+str(repo/'tokensim-hbf')
 if out.exists():continue
 (X/'CURRENT.json').write_text(json.dumps({'case':d['case_id'],'job':os.environ.get('SLURM_JOB_ID'),'full':True})+'\n')
 with (X/(d['case_id']+'.log')).open('ab') as log:p=subprocess.run([str(R/'envs/cpu310/bin/python'),'-m','research.hbf_campaign.static_p1.run','--case',d['case'],'--output',str(out),'--repo',str(repo)],cwd=repo,env=env,stdout=log,stderr=subprocess.STDOUT)
 (X/(d['case_id']+'.execution.json')).write_text(json.dumps({'exit_code':p.returncode,'full':True,'partial_not_success':True})+'\n')
