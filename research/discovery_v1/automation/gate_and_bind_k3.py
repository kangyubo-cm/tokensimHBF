"""A single non-GPT gate: publish K3 binding only after exact science comparison."""
from pathlib import Path
import json,os,subprocess,time
ROOT=Path('/home/kyb/HBFidea/discovery_v1')
QUEUE=ROOT/'axis16_v2'
def save(p,d):
 q=p.with_suffix('.tmp');q.write_text(json.dumps(d,indent=2)+'\n');os.replace(q,p)
def main():
 os.sched_setaffinity(0,{0,26})
 gatefile=ROOT/'k3_gate_native/science_gate.json'
 while True:
  a=ROOT/'k3_gate_reference/result';b=ROOT/'k3_gate_native/result'
  statuses=[json.loads((x/'status.json').read_text()) for x in [a,b]]
  if all(x['state']!='running' for x in statuses):break
  time.sleep(30)
 if not all(x['state']=='succeeded' for x in statuses):
  save(ROOT/'K3_BINDING_FAILED.json',{'reason':'engineering reference/native did not complete','statuses':statuses});return 1
 py='/home/kyb/HBFidea/envs/hbf_arch_v1_cpu310/bin/python'
 result=subprocess.run([py,'/home/kyb/HBFidea/diagnostics/exact_science_gate_20261001.py',str(a),str(b),'--report',str(gatefile)],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
 (ROOT/'k3_gate_native/gate.log').write_text(result.stdout)
 if result.returncode:
  save(ROOT/'K3_BINDING_FAILED.json',{'reason':'scientific comparison failed; no K3 discovery cases admitted','report':str(gatefile)});return 1
 casefile=ROOT/'k3_gate_native/case.json';c=json.loads(casefile.read_text());repo=str(Path(c['runtime']['data_root']).parents[1])
 binding={'model_key':'M6_KIMI_K3','validated':True,'capacity_aware_deployment':True,'model_source_status':'official_full_model_geometry','architecture':'A1','adapter_commit':c['code']['commit'],'source_sha256':c['model']['profile_sha256'],'base_case_file':str(casefile),'host_ram_reservation_gib':24,'code_root':repo,'python':py,'command':[py,'-m','research.discovery_v1.execute','--case','{case}','--output','{output}'],'science_equivalence_evidence':str(gatefile),'model_ledger_evidence':repo+'/research/discovery_v1/k3_sources/LEDGER_CHECK.json','native_geometry_validation':'six source/byte/state/capacity/timing tests passed','model_latency_calibrated_on_real_K3':False,'not_modeled':c['model']['not_modeled']+['exact_MLA_kernel_fusion_and_real_quantized_throughput'],'assumptions_file':c['scientific_assumptions']}
 save(QUEUE/'bindings/M6_KIMI_K3.json',binding)
 save(ROOT/'K3_BINDING_READY.json',{'binding':str(QUEUE/'bindings/M6_KIMI_K3.json'),'science_gate':str(gatefile),'scope':'eight short discovery points only; no old full-matrix start'})
 return 0
if __name__=='__main__':raise SystemExit(main())
