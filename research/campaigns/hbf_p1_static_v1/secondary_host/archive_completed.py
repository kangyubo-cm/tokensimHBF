"""Archive every completed second-host final56 result without deleting server files."""
import argparse
import datetime
import hashlib
import json
import os
import pathlib
import subprocess
import time

LOCAL = pathlib.Path("/home/kyb/HBFidea/session2/results/final56_archive_v1")
HOST = "weipa@122.228.200.84"
KEY = "/home/kyb/.ssh/hbfidea_server_ed25519"
KNOWN = "/home/kyb/HBFidea/manager/tmp/known_hosts_secondary"
SSH = ["ssh", "-i", KEY, "-o", "BatchMode=yes", "-o", "ConnectTimeout=8",
       "-o", "StrictHostKeyChecking=yes", "-o", "UserKnownHostsFile=" + KNOWN,
       "-p", "40906", HOST]
REMOTE_ROOT = pathlib.PurePosixPath("/home/weipa/HBFidea/campaign/results")

def sha_file(path):
    h = hashlib.sha256()
    with pathlib.Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def remote_python(program, timeout=300):
    for attempt in range(4):
        result = subprocess.run(SSH + ["python3", "-"], input=program, text=True,
                                capture_output=True, timeout=timeout)
        if result.returncode == 0:
            return json.loads(result.stdout)
        if attempt == 3:
            raise RuntimeError("remote read failed: " + result.stderr[-600:])
        time.sleep(5 * (attempt + 1))

def completed_cases():
    program = """import json,pathlib
r=pathlib.Path('/home/weipa/HBFidea/campaign')
d=json.loads((r/'queue_state.json').read_text())
rows=[{'case_id':e['case_id'],'output':e['output'],'phase':e['phase']}
      for e in d['entries'].values() if e['state']=='reviewed' and not e.get('smoke')]
print(json.dumps(rows))
"""
    return remote_python(program, timeout=60)

def remote_hashes(output):
    assert pathlib.PurePosixPath(output).is_relative_to(REMOTE_ROOT)
    program = """import json,pathlib,hashlib,os
p=pathlib.Path(%r).resolve()
assert p.is_relative_to(pathlib.Path('/home/weipa/HBFidea/campaign/results'))
assert json.loads((p/'status.json').read_text())['state']=='succeeded'
assert json.loads((p/'postcheck.json').read_text())['postcheck']=='passed'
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
    return remote_python(program, timeout=1800)

def archive(row):
    cid = row["case_id"]
    output = pathlib.PurePosixPath(row["output"])
    assert output.is_relative_to(REMOTE_ROOT) and output.name == cid
    receipt = LOCAL / "receipts" / (cid + ".json")
    if receipt.exists():
        return "already_verified"
    expected = remote_hashes(str(output))
    if not expected or "case.json" not in expected or "summary.json" not in expected:
        raise RuntimeError("incomplete remote result " + cid)
    dest = LOCAL / "secondary" / cid
    dest.mkdir(parents=True, exist_ok=True)
    shell = "ssh -i " + KEY + " -o BatchMode=yes -o ConnectTimeout=8" + (
        " -o StrictHostKeyChecking=yes -o UserKnownHostsFile=" + KNOWN + " -p 40906")
    command = ["rsync", "-a", "-z", "--compress-level=1", "--partial", "--delay-updates", "-e", shell,
               HOST + ":" + str(output) + "/", str(dest) + "/"]
    for attempt in range(4):
        result = subprocess.run(command, capture_output=True, text=True, timeout=3600)
        if result.returncode == 0:
            break
        if attempt == 3:
            raise RuntimeError("rsync failed: " + result.stderr[-600:])
        time.sleep(5 * (attempt + 1))
    for relative, info in expected.items():
        file = dest / relative
        if not file.is_file() or file.stat().st_size != info["bytes"] or sha_file(file) != info["sha256"]:
            raise RuntimeError("archive hash mismatch " + cid + ":" + relative)
    case = json.loads((dest / "case.json").read_text())
    summary = json.loads((dest / "summary.json").read_text())
    if case["case_id"] != cid or summary["state"] != "succeeded":
        raise RuntimeError("archived case identity mismatch " + cid)
    evidence = {
        "case_id": cid,
        "model": case["model"]["id"],
        "architecture": case["architecture"]["id"],
        "trace": case["trace"]["id"],
        "code_commit": case["code"]["commit"],
        "configuration_sha256": case["configuration_sha256"],
        "remote_output": str(output),
        "archived_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "files": expected,
    }
    receipt.parent.mkdir(parents=True, exist_ok=True)
    temp = receipt.with_suffix(".json.tmp")
    temp.write_text(json.dumps(evidence, indent=2) + "\n")
    os.replace(temp, receipt)
    return "verified"

def run_once():
    rows = completed_cases()
    results = []
    for row in rows:
        status = archive(row)
        results.append((row["case_id"], status))
        if status != "already_verified":
            print(row["case_id"], status, flush=True)
    return results

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--loop", action="store_true")
    ap.add_argument("--interval", type=int, default=300)
    args = ap.parse_args()
    if not args.loop:
        run_once()
        return
    while True:
        try:
            run_once()
        except Exception as exc:
            print("archive retry after:", repr(exc), flush=True)
        time.sleep(args.interval)

if __name__ == "__main__":
    main()
