"""Admit M6 only after both immutable 128-request smokes pass.

This is a management process, never a simulator worker. It reloads the one
existing queue without killing or restarting any scientific worker.
"""
import copy
import datetime
import hashlib
import json
import os
import pathlib
import subprocess
import sys
import time

ROOT = pathlib.Path("/home/weipa/HBFidea/campaign")
SMOKE_ROOT = pathlib.Path("/home/weipa/HBFidea/diagnostics/final56_smokes")
CODE = pathlib.Path("/home/weipa/HBFidea/code")
sys.path.insert(0, str(CODE))
from research.hbf_campaign.static_p1.queue import add_manifests, postcheck, selected_cases

def read(path):
    return json.loads(pathlib.Path(path).read_text())

def sha(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()

def stamp():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")

def systemctl(action):
    subprocess.run(["systemctl", "--user", action, "hbf-secondary.service"], check=True)

def service_active():
    return subprocess.run(["systemctl", "--user", "is-active", "hbf-secondary.service"],
                          text=True, capture_output=True).stdout.strip() == "active"

def atomically(path, obj):
    tmp = path.with_name(path.name + ".m6.tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    os.replace(tmp, path)

def live_or_finished(entry):
    pid = entry.get("pid")
    if pid:
        proc = pathlib.Path("/proc") / str(pid) / "cmdline"
        if proc.exists() and entry["case_id"] in proc.read_bytes().decode(errors="replace"):
            return True
    status = pathlib.Path(entry["output"]) / "status.json"
    return status.exists() and read(status).get("state") in {"succeeded", "failed"}

def admit():
    full_path = ROOT / "final56_followup_manifest.json"
    full = read(full_path)
    m6 = [row for row in full["cases"] if row["model"] == "M6"]
    assert len(m6) == 8 and all(sha(row["file"]) == row["sha256"] for row in m6)
    smoke = {}
    for arch in ("A1", "A3"):
        row = next(row for row in m6 if row["architecture"] == arch and row["trace"] == "traceA")
        output = SMOKE_ROOT / row["case_id"]
        status = read(output / "status.json")
        assert status["state"] == "succeeded", (arch, status)
        receipt = postcheck({"output": str(output), "smoke": True})
        assert receipt["model"] == "M6" and receipt["architecture"] == arch
        assert receipt["counts"]["requests"] == 128 and receipt["code_commit"] == full["code_commit"]
        smoke[arch] = {"postcheck": "passed", "counts": receipt["counts"]}
    base = read(ROOT / "manifest.json")
    old = read(ROOT / "queue_override.json")
    if any("m6-" in cid and "secondary-final56" in cid for cid in old["active_case_ids"]):
        return {"already_admitted": True}
    assert old["mode"] == "merged_formal" and old["active_case_count"] == 26
    assert old["source_manifest_sha256"] == sha(ROOT / "manifest.json")
    assert len(old["host_cpu_priority"]["physical_core_groups"]) == 52
    original_ids = {row["case_id"] for row in base["cases"]}
    first = [cid for cid in old["priority_case_ids"] if cid in original_ids]
    assert len(first) == 12 and len(old["excluded_case_ids"]) == 4
    candidate = copy.deepcopy(old)
    candidate["additional_manifests"] = [{"file": str(full_path), "sha256": sha(full_path)}]
    candidate["active_case_ids"] = first + [row["case_id"] for row in full["cases"]]
    candidate["priority_case_ids"] = list(candidate["active_case_ids"])
    candidate["active_case_count"] = 34
    candidate["latest_authorization"] = "2026-09-28 final56 P0 M1/M3, P1 M4, P2 M5/M6; M6 paired 128-request smoke passed."
    selected = selected_cases(add_manifests(base, candidate), "formal_active", candidate)
    assert len(selected) == 34 and sum(row["model"] == "M6" for row in selected) == 8
    backup = ROOT / "amendments" / ("final56_admit_m6_" + stamp())
    backup.mkdir(parents=True, exist_ok=False)
    (backup / "queue_override_before.json").write_bytes((ROOT / "queue_override.json").read_bytes())
    (backup / "queue_state_before.json").write_bytes((ROOT / "queue_state.json").read_bytes())
    (backup / "candidate_queue_override.json").write_text(json.dumps(candidate, indent=2) + "\n")
    state = read(ROOT / "queue_state.json")
    before = {e["case_id"]: e["pid"] for e in state["entries"].values() if e["state"] == "running"}
    assert all(live_or_finished(e) for e in state["entries"].values() if e["state"] == "running")
    systemctl("stop")
    try:
        current = read(ROOT / "queue_state.json")
        assert all(live_or_finished(e) for e in current["entries"].values() if e["state"] == "running")
        atomically(ROOT / "queue_override.json", candidate)
        systemctl("start")
        time.sleep(3)
        assert service_active()
        progress = read(ROOT / "progress.json")
        assert progress["active_case_count"] == 34, progress
        after = read(ROOT / "queue_state.json")
        for e in after["entries"].values():
            if e["case_id"] in before and e["state"] == "running":
                assert e["pid"] == before[e["case_id"]], e["case_id"]
    except BaseException:
        systemctl("stop")
        (ROOT / "queue_override.json").write_bytes((backup / "queue_override_before.json").read_bytes())
        systemctl("start")
        raise
    result = {"admitted_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
              "active_cases": 34, "m6_cases": 8, "smoke": smoke,
              "manifest_sha256": sha(full_path), "backup": str(backup),
              "preserved_running_pids": before}
    atomically(ROOT / "m6_admission_receipt.json", result)
    return result

def main():
    while True:
        statuses = {}
        for arch in ("A1", "A3"):
            path = next(SMOKE_ROOT.glob("static-p1-m6-" + arch.lower() + "-tracea*/status.json"), None)
            statuses[arch] = read(path).get("state") if path else "not_started"
        if any(state == "failed" for state in statuses.values()):
            atomically(ROOT / "m6_admission_failure.json", {"smoke_status": statuses, "utc": stamp()})
            raise RuntimeError("M6 smoke failed; queue unchanged")
        if all(state == "succeeded" for state in statuses.values()):
            print(json.dumps(admit()), flush=True)
            return
        time.sleep(60)

if __name__ == "__main__":
    main()
