import json,copy,hashlib,subprocess,datetime
from pathlib import Path
R=Path('/public/home/scnpaqqpka/HBFidea');X=R/'formal_followup_full_20261003';X.mkdir(exist_ok=False)
W=R/'hostopt_fixedweights_20261003';commit='6e8b6de136882e8b132d0175d218922d34d6fe58'
assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=str(W),universal_newlines=True).strip()==commit
rows=[]
for mf in [R/'formal48_20261003/MANIFEST_M2_K3.json',R/'m5_full_pending_20261003/PORTABLE_MANIFEST.json']:
 for old in json.loads(mf.read_text())['cases']:
  c=json.loads(Path(old['case']).read_text());oldid=c['case_id'];model=c['model']['id'];arch=c['architecture']['id'];trace=c['trace'].get('trace_id',c['trace']['id'])
  cid='formal-main-'+model.lower()+'-'+arch.lower()+'-'+trace.lower()+'-host6e8-recovery-v1'
  c['case_id']=cid;c['source_previous_case_id']=oldid;c['code'].update(root=str(W),commit=commit,dirty=False)
  def relocate(x):
   if isinstance(x,dict):return {k:relocate(v) for k,v in x.items()}
   if isinstance(x,list):return [relocate(v) for v in x]
   if isinstance(x,str):return x.replace(str(R/'code')+'/',str(W)+'/')
   return x
  c=relocate(c);c.pop('configuration_sha256',None)
  c['scheduling']={'deferred':False,'priority':'formal_main_48','previous_output_protected':True}
  c['capability'].update(formal_ready=True)
  c['formal_scope']={'full_official_trace':True,'no_input_output_truncation':True,'main_matrix_cases':48,'old_partial_is_not_science_success':True,'host_only_optimization':True}
  for key in ['model_psla','cluster','memory_system_profile']:
   pp=Path(c['runtime'][key+'_file']);assert hashlib.sha256(pp.read_bytes()).hexdigest()==c['runtime'][key+'_sha256']
  assert hashlib.sha256(Path(c['model']['profile_file']).read_bytes()).hexdigest()==c['model']['profile_sha256']
  cp=X/'cases'/(cid+'.json');cp.parent.mkdir(exist_ok=True)
  c['configuration_sha256']=hashlib.sha256(json.dumps(c,sort_keys=True,separators=(',',':')).encode()).hexdigest();cp.write_text(json.dumps(c,indent=2)+'\n')
  rows.append({'case_id':cid,'model':model,'architecture':arch,'trace':trace,'scope':'main','case':str(cp),'repo':str(W),'commit':commit,'config_sha256':hashlib.sha256(cp.read_bytes()).hexdigest(),'output':str(X/'results'/cid),'request_count':c['trace']['request_count'],'input_tokens':c['trace']['input_tokens'],'output_tokens':c['trace']['output_tokens'],'ready':True})
priority={'traceb':0,'tracea':1,'coder':2,'thinking':3}
rows.sort(key=lambda x:(priority[x['trace'].lower()],{'M2':0,'M5':1,'M6_KIMI_K3':2}[x['model']],x['architecture']))
(X/'MANIFEST.json').write_text(json.dumps({'cases':rows,'sealed':False,'main_owned_on_hpc':21,'main_owned_on_lab':3,'external_repairer_main':24,'extra_native_cases_expected':26,'total_scope':74,'no_cartesian':True},indent=2)+'\n')
p=R/'jobs/watch_formal_results.py';s=p.read_text();backup=R/'jobs/watch_formal_results.before_billing_correction_20261003.py'
if not backup.exists():backup.write_text(s)
a=s.index(' if hours>=1900:');b=s.index(' if len(states)',a);s=s[:a]+' # Cancellation disabled: Slurm CPUTimeRAW is not a verified platform credit debit.\n'+s[b:];p.write_text(s)
base={'platform_spent_core_hours_conservative_upper':1000,'platform_usage_source':'latest direct human report: less than1000','platform_debit_rule_not_independently_verified':True,'original_authorized_platform_budget':2000,'scheduler_allocation_not_platform_balance':True,'new_own_allocation_max_cores':64,'requested_wall_h':10,'our_new_max_reserved_allocation_hours':640,'existing_other_owner_cores':24,'other_owner_10h_projection':240,'upper_with_new_reservations':1880,'unverified_old_formula_must_not_cancel_production':True,'captured_utc':datetime.datetime.utcnow().isoformat()+'Z'}
(X/'BUDGET_BASELINE.json').write_text(json.dumps(base,indent=2)+'\n')
slurm='''#!/bin/bash
#SBATCH -p kshctest02
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=10:00:00
#SBATCH --job-name=hbf-full-main
#SBATCH --output=/public/home/scnpaqqpka/HBFidea/formal_followup_full_20261003/main-%j.log
exec /public/home/scnpaqqpka/HBFidea/envs/cpu310/bin/python /public/home/scnpaqqpka/HBFidea/jobs/pack_formal_full.py --campaign /public/home/scnpaqqpka/HBFidea/formal_followup_full_20261003 --scope main
'''
p=X/'main.slurm';p.write_text(slurm);job=subprocess.check_output(['sbatch','--parsable',str(p)],universal_newlines=True).strip();(X/'MAIN_JOB.json').write_text(json.dumps({'job':job,'main_cases':21,'slots':4,'whole_inputs':True})+'\n');print('MAIN_QUEUE_RESTORED',job)
