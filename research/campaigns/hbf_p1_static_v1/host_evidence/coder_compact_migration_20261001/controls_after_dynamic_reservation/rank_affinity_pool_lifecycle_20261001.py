"""Host-only rank affinity pooling; no simulator/config/output mutation."""
import datetime,json,os,pathlib,signal,subprocess,time,fcntl
PROJECT=pathlib.Path("/home/kyb/HBFidea")
ROOT=PROJECT/"campaigns/hbf_p1_static_v1/results/m78_rankproc_a3_v1"
CONTROL=PROJECT/"diagnostics/final56_affinity_pool_lifecycle_20261001"
NAMES=[f"m{m}-a3-{trace}" for m in (7,8) for trace in ("tracea","thinking","coder","traceb")]+["m7-a3-thinking-ramretry1"]
POOL=set(range(26))-{22,25}
COMMIT="eb764a3d74652ce9683a6c07f328b7de91652364"
def read(p):return json.loads(p.read_text())
def identity(pid):
    p=pathlib.Path("/proc")/str(pid)
    text=(p/"stat").read_text(); tail=text[text.rfind(")")+2:].split()
    return {"pid":pid,"start_ticks":tail[19],"uid":p.stat().st_uid,
            "command":(p/"cmdline").read_bytes().replace(b"\0",b" ").decode(errors="replace")}
def same(row):
    try:return identity(row["identity"]["pid"])==row["identity"]
    except (OSError,ProcessLookupError):return False
def save(rows):
    p=CONTROL/"targets.json.tmp"
    p.write_text(json.dumps(list(rows.values()),indent=2)+"\n");os.replace(p,CONTROL/"targets.json")
def stop(signum,frame):raise KeyboardInterrupt
def additional_pool(rows):
    policy=PROJECT/"diagnostics/live_physical_pool_ab_20261001/accepted_policy.json"
    if not policy.exists():return
    targets=list(read(policy)["targets"])
    queue=PROJECT/"campaigns/hbf_p1_static_v1/failover16_20260930/state.json"
    approved={"20fc7e4439e9509f8728311d34491db0484f8ca9","680fb5266ba2172cda94f91718ca23e0fa85aaaa",
              "e485ef53f4faf5f7ea1df527ae1d7e36bc939c97","7fbfbc5548975ef28da8f0913b020daf239d644d",
              "92c56c4a734b9b960a11089927a93643f0983243"}
    if queue.exists():
        for e in read(queue)["entries"].values():
            if e.get("state")=="running" and not e.get("smoke") and e.get("code_commit") in approved:
                targets.append({"pid":e["pid"],"output":e["output"],"code_commit":e["code_commit"],"logical_case":e["logical_case"]})
    for target in targets:
        try:
            root=identity(target["pid"])
            if root["uid"]!=os.getuid() or target["output"] not in root["command"]:continue
            case=read(pathlib.Path(target["output"])/"case.json")
            if case["code"]["commit"]!=target["code_commit"]:continue
            children={}
            for line in subprocess.check_output(["ps","-eo","pid,ppid"],text=True).splitlines()[1:]:
                p,pp=map(int,line.split());children.setdefault(pp,[]).append(p)
            pending=[target["pid"]];all_pids=[]
            while pending:
                p=pending.pop();all_pids.append(p);pending.extend(children.get(p,[]))
            for pid in all_pids:
                ident=identity(pid)
                if ident["uid"]!=os.getuid() or target["output"] not in ident["command"]:continue
                key=str(pid)+":"+ident["start_ticks"]
                if key not in rows:
                    rows[key]={"identity":ident,"case":target["logical_case"],"original_affinity":sorted(os.sched_getaffinity(pid))};save(rows)
                if os.sched_getaffinity(pid)!=POOL:os.sched_setaffinity(pid,POOL)
        except (OSError,ProcessLookupError,json.JSONDecodeError):continue

def main():
    CONTROL.mkdir(exist_ok=True)
    lock=(CONTROL/"lock").open("w")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    (CONTROL/"policy.json").write_text(json.dumps({"enabled":True,"cpus":sorted(POOL),
      "evidence":str(PROJECT/"diagnostics/final56_affinity_ab_20260930/result.json"),
      "science":"unchanged; affinity only","code_commit":COMMIT},indent=2)+"\n")
    rows={}
    try:
        while read(CONTROL/"policy.json")["enabled"]:
            children={}
            for line in subprocess.check_output(["ps","-eo","pid,ppid"],text=True).splitlines()[1:]:
                pid,parent=map(int,line.split());children.setdefault(parent,[]).append(pid)
            for name in NAMES:
                p=ROOT/name
                if not (p/"status.json").exists():continue
                try:
                    s=read(p/"status.json")
                    if s.get("state")!="running":continue
                    c=read(p/"case.json")
                    assert c["code"]["commit"] in {COMMIT,"eb646924c27c541c8f788c2b5eadf22187d65ba4","4ef81e0db832d402b5fab7bc13263f4398990b36","052142baea930726f51e19703fa82a40616da0d7","dfe54a24bccc87f81e2817bbdb8d6440027e25d0"} and c["architecture"]["id"]=="A3"
                    assert c["model"]["id"] in ("M7","M8") and c["model"]["tp"]==8
                    parent=identity(s["pid"])
                    assert str(p) in parent["command"] and parent["uid"]==os.getuid()
                    direct=sorted(children.get(s["pid"],[]))
                    if len(direct)!=9:continue # launch may still be creating rank processes
                    for pid in direct[1:]:
                        ident=identity(pid)
                        assert ident["uid"]==os.getuid() and str(p) in ident["command"]
                        key=str(pid)+":"+ident["start_ticks"]
                        if key not in rows:
                            rows[key]={"identity":ident,"case":name,"original_affinity":sorted(os.sched_getaffinity(pid))}
                            save(rows)
                        if os.sched_getaffinity(pid)!=POOL:os.sched_setaffinity(pid,POOL)
                except (OSError,ProcessLookupError,json.JSONDecodeError):
                    continue
            additional_pool(rows)
            if all((ROOT/n/"status.json").exists() and read(ROOT/n/"status.json").get("state") in ("succeeded","failed","cancelled","interrupted") for n in NAMES):break
            time.sleep(60)
    finally:
        restored=[]
        for row in rows.values():
            if same(row):
                os.sched_setaffinity(row["identity"]["pid"],set(row["original_affinity"]))
                restored.append(row["identity"]["pid"])
        (CONTROL/"restoration.json").write_text(json.dumps({"restored":restored,"utc":datetime.datetime.now(datetime.timezone.utc).isoformat()},indent=2)+"\n")
if __name__=="__main__":
    for sig in (signal.SIGTERM,signal.SIGINT,signal.SIGHUP):signal.signal(sig,stop)
    main()

