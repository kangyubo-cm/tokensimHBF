import pathlib,json,time,datetime,subprocess,os,sys,fcntl
root=pathlib.Path(__file__).parent
fd=(root/"dispatcher.lock").open("w");fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
protected=pathlib.Path("/mnt/n0n1/kyb/tokensimHBF_final56_20260929")
expected={(model,arch,trace) for model in ["M5","M6","M7","M8"] for arch in ["A1","A3"] for trace in ["thinking","traceA","traceB","coder"]}
not_before=datetime.datetime(2026,10,2,10,55,tzinfo=datetime.timezone.utc)
def save(x):
 p=root/"state.json";t=p.with_suffix(".json.tmp");t.write_text(json.dumps(x,indent=2));os.replace(t,p)
while True:
 passed=set()
 for p in (protected/"reviews").glob("*.json"):
  try:j=json.loads(p.read_text())
  except (OSError,ValueError):continue
  if j.get("independent_review")=="passed":
   key=(j.get("model"),j.get("architecture"),j.get("trace"))
   if key in expected:passed.add(key)
 save({"stage":"deferred","urgent_reviewed":len(passed),"urgent_required":32,"m2_running":0,"not_before":not_before.isoformat(),"updated":datetime.datetime.now(datetime.timezone.utc).isoformat()})
 if len(passed)==32 and datetime.datetime.now(datetime.timezone.utc)>=not_before:break
 time.sleep(600)
manifest=json.loads((root/"manifest.json").read_text());cases=manifest["cases"];running={};states={}
python="/home/kyb/HBFidea/envs/hbf_arch_v1_cpu310/bin/python"
# No shell thread settings leak into the fixed science bindings.
def start(entry,smoke):
 c=json.loads(pathlib.Path(entry["case_file"]).read_text());repo=c["code"]["root"]
 out=root/("smoke" if smoke else "results")/entry["case_id"]
 if out.exists():raise RuntimeError("never overwrite existing attempt "+str(out))
 log=root/"logs"/(entry["case_id"]+(".smoke.log" if smoke else ".log"));log.parent.mkdir(exist_ok=True)
 cmd=[python,"-m","research.hbf_campaign.static_p1.run","--case",entry["case_file"],"--output",str(out),"--repo",repo]
 if smoke:cmd.append("--smoke")
 f=log.open("w")
 p=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT,env=os.environ|{"PYTHONPATH":repo+":"+repo+"/tokensim-hbf","TMPDIR":str(root/"tmp"),"OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1","NUMEXPR_NUM_THREADS":"1"})
 return p,out,c
def check(out,c,smoke):
 repo=c["code"]["root"]
 script="from research.hbf_campaign.static_p1.queue import postcheck;postcheck("+repr({"output":str(out),"smoke":smoke})+")"
 return subprocess.run([python,"-c",script],env=os.environ|{"PYTHONPATH":repo+":"+repo+"/tokensim-hbf"}).returncode==0
(root/"tmp").mkdir(exist_ok=True);(root/"logs").mkdir(exist_ok=True)
# Full-length128-request gate on both paths, after the urgent32 have ended.
smokes=[next(e for e in cases if e["architecture"]==arch and e["trace"]=="traceA") for arch in ["A1","A3"]]
for e in smokes:
 while int(next(l.split()[1] for l in pathlib.Path("/proc/meminfo").read_text().splitlines() if l.startswith("MemAvailable:")))/2**20 < 80:
  time.sleep(60)
 p,out,c=start(e,True);rc=p.wait()
 if rc or not check(out,c,True):
  save({"stage":"failed_smoke","case_id":e["case_id"],"outputs_preserved":True});raise SystemExit(1)
pending=list(cases)
while running or pending:
 available=int(next(l.split()[1] for l in pathlib.Path("/proc/meminfo").read_text().splitlines() if l.startswith("MemAvailable:")))/2**20
 if pending and len(running)<4 and available>=80:
  e=pending.pop(0);p,out,c=start(e,False);running[p.pid]=(p,out,c,e)
 for pid,(p,out,c,e) in list(running.items()):
  rc=p.poll()
  if rc is None:continue
  states[e["case_id"]]="session_checked" if rc==0 and check(out,c,False) else "failed"
  del running[pid]
 save({"stage":"formal" if running or pending else "ended","active":list(running),"states":states,"manager_review":"automatic archive reviewer","outputs_preserved":True})
 if running or pending:time.sleep(60)
