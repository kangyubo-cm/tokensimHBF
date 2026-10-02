from pathlib import Path
import json,subprocess,sys,signal,os
r=Path('/public/home/scnpaqqpka/HBFidea');d=json.loads((Path(os.environ.get('TOKENSIM_REFINE_MANIFEST',str(r/'refine512_short4/MANIFEST.json')))).read_text())['cases'][int(sys.argv[1])];out=Path(d['output'])
provenance={'protected_parent_allocation':os.environ.get('SLURM_JOB_ID'),'own_step_id':os.environ.get('SLURM_STEP_ID'),'cpu_affinity':sorted(os.sched_getaffinity(0)),'no_extra_full_job_corehour_reservation':True}
assert len(provenance['cpu_affinity'])==8
p=subprocess.Popen([str(r/'envs/cpu310/bin/python'),'-m','research.hbf_campaign.static_p1.run','--case',d['case'],'--output',str(out),'--repo',str(r/'code')],cwd=r/'code')
try:code=p.wait(timeout=d['host_budget_s']);classification='complete' if code==0 else'run_failed'
except subprocess.TimeoutExpired:
 p.send_signal(signal.SIGINT)
 try:p.wait(timeout=20)
 except subprocess.TimeoutExpired:p.kill();p.wait()
 code=124;classification='host_time_budget_exceeded_incomplete'
if out.exists():
 (out/'STEP_PROVENANCE.json').write_text(json.dumps(provenance,indent=2)+'\n')
 (out/'HOST_TERMINATION.json').write_text(json.dumps({'exit_code':code,'classification':classification,'performance_valid_only_after_review':code==0,'host_budget_s':d['host_budget_s']})+'\n')
raise SystemExit(code)
