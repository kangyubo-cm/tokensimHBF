"""Archive node04 completed coder and other final-scope outputs to local WSL."""
import datetime
import hashlib
import json
import os
import pathlib
import subprocess
import time

import archive_completed as base

LOCAL = pathlib.Path("/home/kyb/HBFidea/session2/results/final56_archive_v1")
HOST = "kyb@39.104.72.129"
KEY = "/home/kyb/.ssh/hbfidea_server_ed25519"
base.SSH = ["ssh", "-i", KEY, "-o", "BatchMode=yes", "-o", "ConnectTimeout=8",
            "-o", "StrictHostKeyChecking=yes", "-p", "13222", HOST]
ALLOWED = pathlib.PurePosixPath("/home/kyb/HBFidea")

def completed_cases():
    program = """import json,pathlib
root=pathlib.Path('/home/kyb/HBFidea')
rows=[]
coder=root/'dpbundle_coder_v1/campaign/queue_state.json'
if coder.exists():
    state=json.loads(coder.read_text())
    for e in state['entries'].values():
        if e.get('phase')=='formal32' and e['state']=='reviewed':
            rows.append({'case_id':e['case_id'],'output':e['output'],'source':'coder_bundle'})
old=root/'campaigns/hbf_p1_static_v1/queue_state.json'
if old.exists():
    state=json.loads(old.read_text())
    for e in state['entries'].values():
        if e.get('smoke'):continue
        output=pathlib.Path(e['output'])
        case=output/'case.json';status=output/'status.json'
        if not case.exists() or not status.exists():continue
        c=json.loads(case.read_text())
        if c['model']['id'] not in ('M1','M3','M4','M5','M6','M7','M8'):continue
        if c['architecture']['id'] not in ('A1','A3'):continue
        if c['trace']['id'] not in ('thinking','traceA','traceB','coder'):continue
        if json.loads(status.read_text()).get('state')=='succeeded':
            rows.append({'case_id':e['case_id'],'output':str(output),'source':'old_p1'})
seen={row['output'] for row in rows}
for source,folder in [
    ('m5_accel','/home/kyb/HBFidea/m5_formal_accel_v1/results'),
    ('m5_wave','/home/kyb/HBFidea/m5_wave_formal_v1b/results'),
    ('m5_wave820','/home/kyb/HBFidea/m5_wave820_parallel_v1/results'),
    ('m6_allrank','/home/kyb/HBFidea/m6_a1_allrank_formal_v1/results'),
    ('m6_a1_native','/home/kyb/HBFidea/m6_a1_parallel_native_v1/results'),
    ('m6_a3_followup','/home/kyb/HBFidea/m6_a3_clean_followup_v1/results'),
    ('m2_deferred','/home/kyb/HBFidea/campaigns/hbf_p1_static_v1/deferred_m2_after_urgent32_v1/results'),
    ('m78_rankproc','/home/kyb/HBFidea/campaigns/hbf_p1_static_v1/results/m78_rankproc_a3_v1'),
    ('failover16','/home/kyb/HBFidea/campaigns/hbf_p1_static_v1/failover16_20260930/results'),
]:
    path=pathlib.Path(folder)
    for output in sorted(path.glob('*')):
        if not output.is_dir() or str(output) in seen:continue
        cf=output/'case.json';sf=output/'status.json';summary=output/'summary.json'
        if not all(file.is_file() for file in (cf,sf,summary)):continue
        c=json.loads(cf.read_text());status=json.loads(sf.read_text());report=json.loads(summary.read_text())
        if status.get('state')!='succeeded' or report.get('state')!='succeeded':continue
        if c['model']['id'] not in ('M2','M5','M6','M7','M8') or c['architecture']['id'] not in ('A1','A3'):continue
        if c['runtime'].get('host_execution',{}).get('mode')=='dp_shard':continue
        if report.get('requests')!=c['trace']['request_count']:continue
        if report.get('input_tokens')!=c['trace']['input_tokens'] or report.get('output_tokens')!=c['trace']['output_tokens']:continue
        rows.append({'case_id':c['case_id'],'output':str(output),'source':source})
        seen.add(str(output))
print(json.dumps(rows))
"""
    return base.remote_python(program, timeout=45)

def remote_hashes(output):
    assert pathlib.PurePosixPath(output).is_relative_to(ALLOWED)
    program = """import json,pathlib,hashlib,os
p=pathlib.Path(%r).resolve()
assert p.is_relative_to(pathlib.Path('/home/kyb/HBFidea'))
assert json.loads((p/'status.json').read_text())['state']=='succeeded'
os.nice(15)
rows={}
for file in sorted(p.rglob('*')):
    if file.is_symlink():raise RuntimeError('unexpected result symlink')
    if not file.is_file():continue
    h=hashlib.sha256()
    with file.open('rb') as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b''):h.update(block)
    rows[str(file.relative_to(p))]={'sha256':h.hexdigest(),'bytes':file.stat().st_size}
print(json.dumps(rows))
""" % output
    return base.remote_python(program, timeout=1800)

def archive(row):
    cid = row["case_id"]
    output = pathlib.PurePosixPath(row["output"])
    assert output.is_relative_to(ALLOWED)
    source = row["source"]
    receipt = LOCAL / "receipts" / ("node04_" + source + "_" + cid + ".json")
    if receipt.exists():
        return "already_verified"
    expected = remote_hashes(str(output))
    if not expected or "case.json" not in expected or "summary.json" not in expected:
        raise RuntimeError("incomplete result " + cid)
    dest = LOCAL / "primary" / source / cid
    dest.mkdir(parents=True, exist_ok=True)
    shell = "ssh -i " + KEY + " -o BatchMode=yes -o ConnectTimeout=8 -o StrictHostKeyChecking=yes -p 13222"
    command = ["rsync", "-a", "-z", "--compress-level=1", "--partial", "--delay-updates",
               "-e", shell, HOST + ":" + str(output) + "/", str(dest) + "/"]
    for attempt in range(4):
        result = subprocess.run(command, capture_output=True, text=True, timeout=3600)
        if result.returncode == 0:
            break
        if attempt == 3:
            raise RuntimeError("node04 rsync failed: " + result.stderr[-600:])
        time.sleep(5 * (attempt + 1))
    for relative, info in expected.items():
        file = dest / relative
        if not file.is_file() or file.stat().st_size != info["bytes"] or base.sha_file(file) != info["sha256"]:
            raise RuntimeError("node04 archive hash mismatch " + cid + ":" + relative)
    case = json.loads((dest / "case.json").read_text())
    summary = json.loads((dest / "summary.json").read_text())
    if case["case_id"] != cid or summary["state"] != "succeeded":
        raise RuntimeError("node04 case identity mismatch " + cid)
    post = dest / "postcheck.json"
    validation = json.loads(post.read_text()).get("postcheck") if post.exists() else "pending_independent_review"
    evidence = {
        "case_id": cid, "source": source, "model": case["model"]["id"],
        "architecture": case["architecture"]["id"], "trace": case["trace"]["id"],
        "code_commit": case["code"]["commit"], "configuration_sha256": case["configuration_sha256"],
        "remote_output": str(output), "archived_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "postcheck": validation, "files": expected,
    }
    receipt.parent.mkdir(parents=True, exist_ok=True)
    temp = receipt.with_suffix(".json.tmp")
    temp.write_text(json.dumps(evidence, indent=2) + "\n")
    os.replace(temp, receipt)
    return "verified"

def run_once():
    rows = completed_cases()
    for row in rows:
        outcome = archive(row)
        if outcome != "already_verified":
            print(row["case_id"], outcome, flush=True)

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--loop", action="store_true")
    args = ap.parse_args()
    if not args.loop:
        run_once()
        return
    while True:
        try:
            run_once()
        except Exception as exc:
            print("node04 archive retry after:", repr(exc), flush=True)
        time.sleep(600)

if __name__ == "__main__":
    main()
