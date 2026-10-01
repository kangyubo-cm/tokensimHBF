"""Read-only scientific-process health; only repair a dead host affinity helper."""
from pathlib import Path
import json,os,time,subprocess,fcntl
R=Path("/home/kyb/HBFidea");D=R/"diagnostics/final32_live_health_20261001";D.mkdir(exist_ok=True)
lock=(D/"lock").open("w");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
previous={}
def snapshot():
 ps={}
 for p in Path("/proc").iterdir():
  if not p.name.isdigit():continue
  try:
   if p.stat().st_uid!=os.getuid():continue
   st=(p/"stat").read_text().rsplit(")",1)[-1].split()
   cmd=[s.decode(errors="replace") for s in (p/"cmdline").read_bytes().split(b"\0") if s]
   if not any("/home/kyb/HBFidea" in s for s in cmd):continue
   ps[int(p.name)]={"ppid":int(st[1]),"state":st[0],"ticks":int(st[11])+int(st[12]),"start":st[19],"cmd":cmd}
  except (OSError,ProcessLookupError):pass
 formal={pid:p for pid,p in ps.items() if "research.hbf_campaign.static_p1.run" in p["cmd"] and "--smoke" not in p["cmd"] and "--case" in p["cmd"]}
 roots={pid:p for pid,p in formal.items() if p["ppid"] not in formal}
 now=time.time();rows=[];current={}
 for pid,p in roots.items():
  try:
   c=json.loads(Path(p["cmd"][p["cmd"].index("--case")+1]).read_text())
   if c["model"]["id"] not in ["M5","M6","M7","M8"]:continue
   out=Path(p["cmd"][p["cmd"].index("--output")+1]);pf=out/"progress.json"
   pr=json.loads(pf.read_text()) if pf.exists() else {}
   tree={pid}
   while True:
    new=tree|{q for q,a in ps.items() if a["ppid"] in tree}
    if new==tree:break
    tree=new
   key=str(pid)+":"+p["start"];value={"time":now,"ticks":sum(ps[q]["ticks"] for q in tree),"steps":pr.get("steps",0),"outputs":pr.get("produced_output_tokens",0)}
   age=now-pf.stat().st_mtime if pf.exists() else None
   old=previous.get(key);state="observing"
   row={"logical":c["model"]["id"]+"/"+c["architecture"]["id"]+"/"+c["trace"]["id"],"pid":pid,"live_processes":len(tree),"progress_age_s":age,"output_fraction":value["outputs"]/c["trace"]["output_tokens"]}
   if any(ps[q]["state"]=="T" for q in tree):state="paused_preserving_progress"
   elif old:
    dt=now-old["time"];dc=(value["ticks"]-old["ticks"])/os.sysconf("SC_CLK_TCK")
    ds=value["steps"]-old["steps"];do=value["outputs"]-old["outputs"]
    row.update(elapsed_real_s=dt,added_steps=ds,added_output_tokens=do,host_output_tokens_s=do/dt,cpu_equivalent_cores=dc/dt)
    state="advancing" if ds>0 or do>0 else "long_step_or_host_hot_loop" if dc>.05 else "waiting"
    if age is not None and age>600 and ds==0 and do==0 and dc<.05:state="suspected_blocked"
   row["health"]=state;rows.append(row);current[key]=value
  except (OSError,ValueError,KeyError,json.JSONDecodeError):continue
 return now,rows,current
while True:
 try:
  now,rows,current=snapshot()
  # Helper lifecycle failure previously restored pinned CPUs and hurt throughput.
  pidfile=R/"diagnostics/ram_investigation_20261001/affinity_lifecycle.pid"
  helper=int(pidfile.read_text());live=Path("/proc",str(helper))
  active=live.exists() and "rank_affinity_pool_lifecycle_20261001.py" in (live/"cmdline").read_bytes().decode(errors="replace")
  if not active and any(x["logical"].startswith(("M7/","M8/")) for x in rows):
   log=(D/"helper_recovery.log").open("ab")
   q=subprocess.Popen(["python3",str(R/"diagnostics/rank_affinity_pool_lifecycle_20261001.py")],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
   pidfile.write_text(str(q.pid))
  mem=int(next(l.split()[1] for l in Path("/proc/meminfo").read_text().splitlines() if l.startswith("MemAvailable:")))/2**20
  payload={"time_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime(now)),"host_available_gib":mem,"scientific_processes_never_restarted_by_monitor":True,"cases":rows}
  tmp=D/"status.tmp";tmp.write_text(json.dumps(payload,indent=2));os.replace(tmp,D/"status.json")
  with (D/"history.jsonl").open("a") as f:f.write(json.dumps(payload,separators=(",",":"))+"\n")
  previous=current
 except (OSError,ValueError,json.JSONDecodeError) as e:
  with (D/"monitor_errors.log").open("a") as f:f.write(repr(e)+"\n")
 time.sleep(180)
