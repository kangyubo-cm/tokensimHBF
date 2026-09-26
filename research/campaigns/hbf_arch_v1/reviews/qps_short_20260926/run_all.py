from pathlib import Path
import subprocess,os,concurrent.futures
R=Path(__file__).parent
E={**os.environ,'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1','NUMEXPR_NUM_THREADS':'1','ARROW_NUM_THREADS':'1'}
def batch(spec):
 cpu,mid,arch=spec
 for q in [1,4,8]:
  with (R/f'{mid}_{arch}_q{q}.runner.log').open('w') as f:
   p=subprocess.run(['taskset','-c',str(cpu),'/home/kyb/HBFidea/.venv/bin/python',str(R/'probe.py'),mid,arch,str(q)],env=E,stdout=f,stderr=subprocess.STDOUT,timeout=240)
  print(mid,arch,q,'exit',p.returncode,flush=True)
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:list(ex.map(batch,[(4,'M4','A2'),(6,'M2','A3')]))
