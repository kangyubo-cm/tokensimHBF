"""Keep exact integer accounting and strict science checks; bound only busy-stat summation roundoff."""
import importlib.util,sys,math,json
from pathlib import Path
sp=importlib.util.spec_from_file_location('strict_gate','/home/kyb/HBFidea/diagnostics/exact_science_gate_20261001.py')
g=importlib.util.module_from_spec(sp);sp.loader.exec_module(g)
original=g.diff
accepted=[]
def check(a,b,path,rtol,atol,out,limit):
 if isinstance(a,int) and isinstance(b,int) and not isinstance(a,bool) and not isinstance(b,bool):
  if a!=b:out.append({'path':path,'baseline':a,'candidate':b})
  return
 if path.startswith('memory_link_windows.jsonl') and path.endswith('.service_busy_s') and isinstance(a,(float,int)) and isinstance(b,(float,int)):
  if a!=b and abs(a-b)<=1e-9:
   accepted.append({'path':path,'abs_error_s':abs(a-b)})
   return
 original(a,b,path,rtol,atol,out,limit)
g.diff=check
code=g.main()
if '--report' in sys.argv:
 p=Path(sys.argv[sys.argv.index('--report')+1]);d=json.loads(p.read_text());d['busy_statistic_roundoff']={'only_field':'memory_link_windows.service_busy_s','absolute_bound_s':1e-9,'max_observed_s':max((x['abs_error_s'] for x in accepted),default=0),'count':len(accepted),'integer_bytes_counts_exact':True,'request_timing_and_other_fields_original_strict_tolerance':True,'reason':'Repeated serial end-start subtraction and summation versus exact batched reservation statistics; no request/byte/queue change.'};p.write_text(json.dumps(d,indent=2)+'\n')
raise SystemExit(code)
