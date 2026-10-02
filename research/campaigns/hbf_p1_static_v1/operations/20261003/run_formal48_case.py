from pathlib import Path
import json,subprocess,sys,os
R=Path('/public/home/scnpaqqpka/HBFidea');X=R/'formal48_20261003';d=json.loads((X/'MANIFEST_M2_K3.json').read_text())['cases'][int(sys.argv[1])];repo=Path(d.get('repo',str(R/'code')))
env={**os.environ,'PYTHONPATH':str(repo)+':'+str(repo/'tokensim-hbf'),'TOKENSIM_RANK_SHARED_STEP_BYTES':'134217728','TOKENSIM_HOST_TEMPLATE_SPILL_ROOT':str(R/'cache/templates'),'TMPDIR':str(R/'tmp'),**{k:'1' for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']}}
p=subprocess.run([str(R/'envs/cpu310/bin/python'),'-m','research.hbf_campaign.static_p1.run','--case',d['case'],'--output',d['output'],'--repo',str(repo)],cwd=repo,env=env)
(X/(d['case_id']+'.execution.json')).write_text(json.dumps({'exit_code':p.returncode,'full_official_trace':True,'partial_never_success':True})+'\n')
raise SystemExit(p.returncode)
