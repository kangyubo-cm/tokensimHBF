"""Mirror verified final56 archive to the lab data disk and verify new receipts."""
import datetime
import hashlib
import json
import os
import pathlib
import shutil
import subprocess
import time

ROOT = pathlib.Path("/home/kyb/HBFidea/session2/results/final56_archive_v1")
DEST = "/mnt/n0n1/kyb/tokensimHBF_final56_20260929"
HOST = "kyb@39.104.72.129"
KEY = "/home/kyb/.ssh/hbfidea_server_ed25519"
BUILD = "/home/kyb/HBFidea/manager/code/research/campaigns/hbf_p1_static_v1/secondary_host/build_results_index.py"
MARKER = ROOT / "lab_verified_receipts.json"

def sha(path):
    h = hashlib.sha256()
    with pathlib.Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def remote_python(program):
    for attempt in range(4):
        try:
            result = subprocess.run(
                ["ssh", "-i", KEY, "-o", "BatchMode=yes", "-o", "ConnectTimeout=8",
                 "-o", "StrictHostKeyChecking=yes", "-p", "13222", HOST, "python3", "-"],
                input=program, text=True, capture_output=True, timeout=1800)
        except subprocess.TimeoutExpired:
            result = None
        if result is not None and result.returncode == 0:
            return json.loads(result.stdout)
        if attempt == 3:
            raise RuntimeError("lab verification remote read failed: " +
                               (result.stderr[-400:] if result else "timeout"))
        time.sleep(5 * (attempt + 1))

def copy_once():
    subprocess.run(["python3", BUILD], check=True, capture_output=True, text=True)
    windows = pathlib.Path("/mnt/d/HBFidea/自动实验/final56")
    windows.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / "COMPLETED_RESULTS.md", windows / "已完成实验清单.md")
    shutil.copy2(ROOT / "results_manifest.json", windows / "已完成实验清单.json")
    cmd = [
        "rsync", "-a", "-z", "--compress-level=1", "--partial", "--delay-updates",
        "--exclude=/archive_loop.log", "--exclude=/archive_node04_loop.log",
        "--exclude=/review_loop.log", "--exclude=/lab_sync.log",
        "--exclude=/archive_loop.pid", "--exclude=/archive_node04_loop.pid",
        "--exclude=/review_loop.pid", "--exclude=/lab_sync.pid",
        "--rsync-path=nice -n 15 rsync",
        "-e", "ssh -i " + KEY + " -o BatchMode=yes -o ConnectTimeout=8 -o StrictHostKeyChecking=yes -p 13222",
        str(ROOT) + "/", HOST + ":" + DEST + "/",
    ]
    for attempt in range(4):
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=7200)
        except subprocess.TimeoutExpired:
            result = None
        if result is not None and result.returncode == 0:
            break
        if attempt == 3:
            raise RuntimeError("lab rsync failed: " + (result.stderr[-400:] if result else "timeout"))
        time.sleep(5 * (attempt + 1))
    old = json.loads(MARKER.read_text()) if MARKER.exists() else {"receipts": {}}
    pending = {}
    for receipt in (ROOT / "receipts").glob("*.json"):
        digest = sha(receipt)
        if old["receipts"].get(receipt.name) != digest:
            pending[receipt.name] = digest
    if pending:
        program = """import json,pathlib,hashlib,os
root=pathlib.Path(%r)
expected=%r
os.nice(15)
done=[];total=0
for name,digest in expected.items():
    receipt=root/'receipts'/name
    assert hashlib.sha256(receipt.read_bytes()).hexdigest()==digest,name
    data=json.loads(receipt.read_text())
    case=data['case_id'];source=data.get('source')
    base=root/'primary'/source/case if source else root/'secondary'/case
    for relative,info in data['files'].items():
        path=base/relative
        assert path.is_file() and path.stat().st_size==info['bytes'],(case,relative,'size')
        h=hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda:stream.read(4*1024*1024),b''):h.update(block)
        assert h.hexdigest()==info['sha256'],(case,relative,'sha256')
        total+=info['bytes']
    done.append(name)
print(json.dumps({'verified':done,'bytes':total}))
""" % (DEST, pending)
        answer = remote_python(program)
        assert set(answer["verified"]) == set(pending)
        old["receipts"].update(pending)
        old["updated_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        tmp = MARKER.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(old, indent=2) + "\n")
        os.replace(tmp, MARKER)
    print("LAB_SYNC_OK", len(pending), "new_receipts", len(old["receipts"]), "total_verified", flush=True)

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--loop", action="store_true")
    args = ap.parse_args()
    if not args.loop:
        copy_once()
        return
    while True:
        try:
            copy_once()
        except Exception as exc:
            print("LAB_SYNC_RETRY", repr(exc), flush=True)
        time.sleep(600)

if __name__ == "__main__":
    main()
