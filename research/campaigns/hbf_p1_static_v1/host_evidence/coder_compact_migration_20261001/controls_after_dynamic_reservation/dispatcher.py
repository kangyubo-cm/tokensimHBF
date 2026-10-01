"""Restore inactive final56 cases; one bounded queue, no GPT scheduling required."""
import os,json,time,pathlib,subprocess,fcntl,hashlib,sys,datetime
ROOT=pathlib.Path("/home/kyb/HBFidea/campaigns/hbf_p1_static_v1/failover16_20260930")
BASE=pathlib.Path("/home/kyb/HBFidea")
PY=BASE/"envs/hbf_arch_v1_cpu310/bin/python"
POOL=set(range(26))-{22,25}
def read(p):return json.loads(pathlib.Path(p).read_text())
def save(p,x):
 p=pathlib.Path(p);tmp=p.with_suffix(p.suffix+".tmp");tmp.write_text(json.dumps(x,indent=2)+"\n");os.replace(tmp,p)
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def alive(pid):
 try:return pathlib.Path("/proc",str(pid),"stat").read_text().split(") ",1)[1].split()[0]!="Z"
 except OSError:return False
def rss(pid):
 try:return int(next(l.split()[1] for l in pathlib.Path("/proc",str(pid),"status").read_text().splitlines() if l.startswith("VmRSS:")))*1024
 except (OSError,StopIteration):return 0
def pss(pid):
 try:
  text=pathlib.Path("/proc",str(pid),"smaps_rollup").read_text()
  return int(next(l.split()[1] for l in text.splitlines() if l.startswith("Pss:")))*1024
 except (OSError,StopIteration):return rss(pid)
def descendants(pid,children):
 result=[pid]
 for x in children.get(pid,[]):result.extend(descendants(x,children))
 return result
def process_tree():
 children={}
 for line in subprocess.check_output(["ps","-eo","pid,ppid"],text=True).splitlines()[1:]:
  p,pp=map(int,line.split());children.setdefault(pp,[]).append(p)
 return children
def postcheck(out,smoke):
 case=read(out/"case.json");repo=pathlib.Path(case["code"]["root"])
 # Independent request-stream pass uses the frozen runner's postcheck implementation.
 env={**os.environ,"PYTHONPATH":str(repo)+":"+str(repo/"tokensim-hbf")}
 script="from research.hbf_campaign.static_p1.queue import postcheck; postcheck({'output':"+repr(str(out))+",'smoke':"+repr(smoke)+"})"
 p=subprocess.run([str(PY),"-c",script],env=env,cwd=repo,capture_output=True,text=True)
 if p.returncode:raise RuntimeError(p.stderr[-1000:])
VALIDATED_MEMORY_COMMITS={"20fc7e4439e9509f8728311d34491db0484f8ca9","680fb5266ba2172cda94f91718ca23e0fa85aaaa",
                          "e485ef53f4faf5f7ea1df527ae1d7e36bc939c97","7fbfbc5548975ef28da8f0913b020daf239d644d",
                          "92c56c4a734b9b960a11089927a93643f0983243"}
def memory_reservation(e,now):
 live=e.get("live_pss_gib",e.get("live_rss_gib",0))
 peak=max(live,e.get("host_pss_peak_gib",0));e["host_pss_peak_gib"]=peak
 reserve=max(e["reservation_gib"],peak*1.5)
 if e.get("code_commit") not in VALIDATED_MEMORY_COMMITS:return reserve
 try:
  age=now-datetime.datetime.fromisoformat(e["started"]).timestamp()
  p=pathlib.Path(e["output"])/"progress.json";progress=read(p)
  full_input_loaded=progress.get("phase")=="simulating" and progress.get("steps",0)>0
  if age>=300 and full_input_loaded and 0<=now-p.stat().st_mtime<=120:
   reserve=max(4,peak*1.5);e["reservation_phase"]="measured_full_input_peak_plus50pct"
  else:e["reservation_phase"]="initial_bound_or_stale_progress"
 except (OSError,ValueError,KeyError):e["reservation_phase"]="initial_bound"
 return reserve

def main():
 lock=(ROOT/"dispatcher.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 manifest=read(ROOT/"manifest.json")
 config={c["case_id"]:c for c in manifest["cases"]}
 statefile=ROOT/"state.json"
 state=read(statefile) if statefile.exists() else {"created":utc(),"entries":{},"gates":{"M7/A1":{"passed":True,"evidence":"rescued source RANKPROC_RELEASE_SCOPE.json M7/A1/128 exact"}}}
 tasks=[]
 for group in ["M6/A1","M6/A3","M8/A1"]:
  c=next(c for c in manifest["cases"] if c["gate"]==group and c["trace"]=="traceA")
  tasks.append({**c,"task_id":"smoke:"+group,"smoke":True,"output":str(ROOT/"smoke"/group.replace("/","_"))})
 priority={"M5":0,"M6":0,"M7":1,"M8":1}
 for c in sorted(manifest["cases"],key=lambda x:(priority[x["model"]],["coder","traceB","traceA","thinking"].index(x["trace"]),x["arch"])):
  tasks.append({**c,"task_id":"formal:"+c["case_id"],"smoke":False,"output":str(ROOT/"results"/c["case_id"])})
 env={**os.environ,**{k:"1" for k in ["OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"]}}
 for k,sub in [("TMPDIR","tmp"),("XDG_CACHE_HOME","cache"),("PYTHONPYCACHEPREFIX","pycache")]:
  p=ROOT/sub;p.mkdir(exist_ok=True);env[k]=str(p)
 # No inherited diagnostic switches.
 for k in list(env):
  if k.startswith("TOKENSIM_"):env.pop(k)
 while True:
  children=process_tree()
  for e in state["entries"].values():
   if e["state"]!="running":continue
   out=pathlib.Path(e["output"]);s=read(out/"status.json") if (out/"status.json").exists() else {}
   if s.get("state") in ["succeeded","failed"]:
    e["state"]=s["state"];e["finished"]=utc();e["reason"]=s.get("reason")
    if e["state"]=="succeeded":
     try:postcheck(out,e["smoke"]);e["state"]="reviewed"
     except Exception as error:e["state"]="failed";e["reason"]=str(error)
    if e["smoke"]:state["gates"][e["gate"]]={"passed":e["state"]=="reviewed","evidence":str(out/"postcheck.json"),"reason":e.get("reason")}
   elif not alive(e["pid"]):
    e["state"]="failed";e["reason"]="worker exited without terminal status; output retained"
    if e["smoke"]:state["gates"][e["gate"]]={"passed":False,"reason":e["reason"]}
   else:
    pids=descendants(e["pid"],children)
    e["live_rss_gib"]=sum(rss(p) for p in pids)/2**30
    e["live_pss_gib"]=sum(pss(p) for p in pids)/2**30
    # Host workers use the actual physical CPU pool; no GPU configuration change.
    # Existing Final-56 workers remain untouched.
    try:
     if os.sched_getaffinity(e["pid"])!=POOL:os.sched_setaffinity(e["pid"],POOL)
    except ProcessLookupError:pass
    if e["host_slots"]==8:
     for p in children.get(e["pid"],[]):
      try:
       if os.sched_getaffinity(p)!=POOL:os.sched_setaffinity(p,POOL)
      except ProcessLookupError:pass
  running=[e for e in state["entries"].values() if e["state"]=="running"]
  used=sum(e["host_slots"] for e in running)
  reserved=sum(memory_reservation(e,time.time()) for e in running)
  observed_used=sum(e.get("live_pss_gib",e.get("live_rss_gib",0)) for e in running)
  reserve_headroom=max(0,reserved-observed_used)
  actual_available=int(next(l.split()[1] for l in pathlib.Path("/proc/meminfo").read_text().splitlines() if l.startswith("MemAvailable:")))/2**20
  available=actual_available-reserve_headroom
  host_used=read_memtotal()-actual_available
  homefree=__import__("shutil").disk_usage(BASE).free/2**30
  state["resource"]={"added_compute_slots":used,"reservation_gib":reserved,"host_available_gib":available,"home_free_gib":homefree}
  state["warnings"]=[]
  for t in tasks:
   if t["task_id"] in state["entries"]:continue
   if not t["smoke"]:
    gate=state["gates"].get(t["gate"],{})
    if not gate.get("passed"):continue
   if used+t["host_slots"]>24:continue
   if available-t["reservation_gib"]<48 or homefree<20:
    state["warnings"].append("resource floor holds new admission");continue
   # RAM reservation includes baseline host use inferred from available memory.
   if host_used+reserve_headroom+t["reservation_gib"]>min(192,read_memtotal()-48):
    state["warnings"].append("validated RAM budget holds new admission");continue
   out=pathlib.Path(t["output"]);assert not out.exists(),"never overwrite "+str(out)
   case=read(t["case_file"]);repo=pathlib.Path(case["code"]["root"])
   cmd=["taskset","-c",",".join(map(str,sorted(POOL))),str(PY),"-m","research.hbf_campaign.static_p1.run","--case",t["case_file"],"--output",str(out),"--repo",str(repo)]
   if t["smoke"]:cmd.append("--smoke")
   log=(ROOT/"logs"/(t["task_id"].replace("/","_").replace(":","_")+".log")).open("ab")
   host_env={**env,"PYTHONPATH":str(repo)+":"+str(repo/"tokensim-hbf")}
   storage=case["runtime"].get("host_template_storage",{})
   if storage:
    host_env.update(TOKENSIM_HOST_TEMPLATE_RESIDENT_BYTES=str(storage["resident_bytes_per_rank"]),
                    TOKENSIM_HOST_TEMPLATE_RESIDENT_ENTRIES=str(storage["resident_entries_per_rank"]),
                    TOKENSIM_HOST_TEMPLATE_SPILL_ROOT=storage["root"])
   p=subprocess.Popen(cmd,cwd=repo,env=host_env,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
   state["entries"][t["task_id"]]={**t,"state":"running","pid":p.pid,"started":utc(),"command":cmd}
   used+=t["host_slots"];reserved+=t["reservation_gib"];reserve_headroom+=t["reservation_gib"];available-=t["reservation_gib"]
   save(statefile,state)
  state["resource"].update(added_compute_slots=used,reservation_gib=reserved,host_available_gib=actual_available,unspent_reservation_gib=reserve_headroom)
  failed_gates=[k for k,v in state["gates"].items() if v.get("passed") is False]
  if failed_gates:state["warnings"].append("failed smoke gates require repair: "+",".join(failed_gates))
  state["updated"]=utc();save(statefile,state)
  formal=[e for e in state["entries"].values() if not e["smoke"]]
  completed={e.get("logical_case") for e in formal if e["state"]=="reviewed"}
  planned={logical_case for logical_case in [c.get("logical_case") for c in manifest["cases"]] if logical_case}
  if planned and planned.issubset(completed):
   state["terminal"]=True;save(statefile,state);break
  time.sleep(60)
def read_memtotal():
 return int(next(l.split()[1] for l in pathlib.Path("/proc/meminfo").read_text().splitlines() if l.startswith("MemTotal:")))/2**20
if __name__=="__main__":main()
