"""Host-memory safety only; never alter simulator science or end cases."""
import pathlib,json,os,signal,time,subprocess,shlex,fcntl
root=pathlib.Path("/home/kyb/HBFidea");folder=root/"diagnostics/ram_pressure_watchdog_20261001";folder.mkdir(exist_ok=True)
lock=(folder/"lock").open("w");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
try:
 held={int(r["parent"]):r for r in json.loads((folder/"status.json").read_text()).get("paused_low_priority",[])}
except (FileNotFoundError,ValueError,json.JSONDecodeError):
 held={}
def available():
 return int(next(l.split()[1] for l in pathlib.Path("/proc/meminfo").read_text().splitlines() if l.startswith("MemAvailable:")))/2**20
def alive(row):
 try:
  s=pathlib.Path(f"/proc/{row['parent']}/stat").read_text();tail=s.rsplit(")",1)[-1].split()
  return tail[19]==row["start_ticks"] and tail[0]!="Z"
 except FileNotFoundError:return False
def candidates():
 ps=subprocess.check_output(["ps","-u","kyb","-o","pid=,ppid=,stat=,args="],text=True)
 parents={};edges=[]
 for line in ps.splitlines():
  b=line.strip().split(maxsplit=3)
  if len(b)!=4:continue
  pid,ppid,st,cmd=b;edges.append((int(pid),int(ppid)))
  if "research.hbf_campaign.static_p1.run" not in cmd or "T" in st:continue
  a=shlex.split(cmd)
  if "--smoke" in a:continue
  try:c=json.loads(pathlib.Path(a[a.index("--case")+1]).read_text())
  except (ValueError,FileNotFoundError):continue
  if c["model"]["id"] not in ["M7","M8"] or c["runtime"].get("host_execution",{}).get("mode")=="dp_shard":continue
  tree={int(pid)}
  while True:
   new=tree|{p for p,parent in edges if parent in tree}
   if new==tree:break
   tree=new
  s=pathlib.Path(f"/proc/{pid}/stat").read_text().rsplit(")",1)[-1].split()
  parents[int(pid)]={"parent":int(pid),"tree":sorted(tree),"start_ticks":s[19],"case_id":c["case_id"],"model":c["model"]["id"]}
 # Second pass is needed because edges for descendants can follow parents.
 for r in parents.values():
  tree={r["parent"]}
  while True:
   new=tree|{p for p,parent in edges if parent in tree}
   if new==tree:break
   tree=new
  r["tree"]=sorted(tree)
 # Only the top-level scientific parent owns the case. Forked rank
 # processes inherit its argv and must not be paused/resumed independently.
 case_pids=set(parents);parent_of=dict(edges)
 parents={pid:r for pid,r in parents.items() if parent_of.get(pid) not in case_pids}
 return list(parents.values())
if os.environ.get("HBF_RAM_WATCH_SELFTEST") == "1":
 rows=candidates()
 assert all(len(set(r["tree"]))==len(r["tree"]) for r in rows)
 assert not any(a["parent"] in b["tree"] for a in rows for b in rows if a!=b)
 print(json.dumps([{"parent":r["parent"],"case":r["case_id"],"processes":len(r["tree"])} for r in rows]))
 raise SystemExit(0)
while True:
 for pid,row in list(held.items()):
  if not alive(row):del held[pid]
 free=available()
 if free<8:
  for row in candidates():
   for p in row["tree"]:
    try:os.kill(p,signal.SIGSTOP)
    except ProcessLookupError:pass
   held[row["parent"]]=row
 elif free>=64 and held:
  pid=next(iter(held));row=held.pop(pid)
  if alive(row):
   for p in reversed(row["tree"]):
    try:os.kill(p,signal.SIGCONT)
    except ProcessLookupError:pass
 status={"host_available_gib":free,"new_case_min_available_gib":80,"paused_low_priority":list(held.values()),"no_process_termination":True,"virtual_science_unchanged":True,"status":"critical_needs_RAM_release" if free<8 else "held" if held else "monitoring"}
 tmp=folder/"status.tmp";tmp.write_text(json.dumps(status,indent=2));os.replace(tmp,folder/"status.json")
 time.sleep(30)
