"""Start lower-priority M8 smokes after M6, then admit M7/M8 if all four pass."""
import copy
import datetime
import json
import os
import pathlib
import subprocess
import sys
import time

ROOT = pathlib.Path("/home/weipa/HBFidea")
CAMPAIGN = ROOT / "campaign"
SMOKES = ROOT / "diagnostics/final56_m7m8_smokes"
sys.path.insert(0, str(CAMPAIGN))
sys.path.insert(0, str(ROOT / "code"))
from admit_m6 import atomically, live_or_finished, read, service_active, sha, stamp, systemctl
from research.hbf_campaign.static_p1.queue import add_manifests, postcheck, selected_cases

def case(model, arch):
    manifest = read(CAMPAIGN / "final56_m7m8_candidate_manifest.json")
    return next(row for row in manifest["cases"] if row["model"] == model
                and row["architecture"] == arch and row["trace"] == "traceA")

def status(model, arch):
    path = SMOKES / case(model, arch)["case_id"] / "status.json"
    return read(path).get("state") if path.exists() else "not_started"

def launch_m8(arch):
    row = case("M8", arch)
    output = SMOKES / row["case_id"]
    marker = SMOKES / ("m8_" + arch.lower() + "_launched.json")
    if marker.exists() or output.exists():
        return
    available = int(next(line.split()[1] for line in pathlib.Path("/proc/meminfo").read_text().splitlines()
                         if line.startswith("MemAvailable:"))) / (1024 * 1024)
    if available < 48:
        return
    manifest = read(CAMPAIGN / "final56_m7m8_candidate_manifest.json")
    repo = pathlib.Path(manifest["repo"])
    env = os.environ.copy()
    env.update(PYTHONPATH=str(repo), PATH=str(ROOT / "tools/git/usr/bin") + ":" + env.get("PATH", ""),
               GIT_EXEC_PATH=str(ROOT / "tools/git/usr/lib/git-core"), TMPDIR=str(ROOT / "tmp"),
               XDG_CACHE_HOME=str(ROOT / "cache"), OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
    cmd = ["taskset", "-c", "48", str(ROOT / "envs/cpu310/bin/python"),
           "-m", "research.hbf_campaign.static_p1.run", "--case", row["file"],
           "--output", str(output), "--repo", str(repo), "--smoke"]
    SMOKES.mkdir(parents=True, exist_ok=True)
    with (SMOKES / (row["case_id"] + ".launcher.log")).open("w") as log:
        worker = subprocess.Popen(cmd, cwd=repo, env=env, stdin=subprocess.DEVNULL,
                                  stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                                  preexec_fn=lambda: os.nice(15))
    atomically(marker, {"case_id": row["case_id"], "pid": worker.pid, "started_utc": stamp(),
                        "diagnostic_only": True, "cpu": 48})
    print("M8_SMOKE_STARTED", arch, worker.pid, flush=True)

def admit():
    manifest_path = CAMPAIGN / "final56_m7m8_candidate_manifest.json"
    manifest = read(manifest_path)
    assert len(manifest["cases"]) == 16
    receipts = {}
    for model in ("M7", "M8"):
        for arch in ("A1", "A3"):
            row = case(model, arch)
            assert sha(row["file"]) == row["sha256"]
            output = SMOKES / row["case_id"]
            assert read(output / "status.json")["state"] == "succeeded"
            result = postcheck({"output": str(output), "smoke": True})
            assert result["model"] == model and result["architecture"] == arch
            assert result["counts"]["requests"] == 128
            assert result["code_commit"] == manifest["code_commit"]
            receipts[model + arch] = {"postcheck": "passed", "counts": result["counts"]}
    assert (CAMPAIGN / "m6_admission_receipt.json").is_file()
    base = read(CAMPAIGN / "manifest.json")
    old = read(CAMPAIGN / "queue_override.json")
    if any("m7-" in cid and "secondary-final56" in cid for cid in old["active_case_ids"]):
        return {"already_admitted": True}
    assert old["active_case_count"] == 34 and len(old["additional_manifests"]) == 1
    assert old["source_manifest_sha256"] == sha(CAMPAIGN / "manifest.json")
    candidate = copy.deepcopy(old)
    candidate["additional_manifests"].append({"file": str(manifest_path), "sha256": sha(manifest_path)})
    candidate["active_case_ids"].extend(row["case_id"] for row in manifest["cases"])
    candidate["priority_case_ids"].extend(row["case_id"] for row in manifest["cases"])
    candidate["active_case_count"] = 50
    candidate["latest_authorization"] = "2026-09-28 final56 priority P0 M1/M3, P1 M4, P2 M5/M6, P3 M7/M8; four M7/M8 paired smokes passed."
    selected = selected_cases(add_manifests(base, candidate), "formal_active", candidate)
    assert len(selected) == 50 and sum(row["model"] in ("M7", "M8") for row in selected) == 16
    backup = CAMPAIGN / "amendments" / ("final56_admit_m7m8_" + stamp())
    backup.mkdir(parents=True, exist_ok=False)
    (backup / "queue_override_before.json").write_bytes((CAMPAIGN / "queue_override.json").read_bytes())
    (backup / "queue_state_before.json").write_bytes((CAMPAIGN / "queue_state.json").read_bytes())
    (backup / "candidate_queue_override.json").write_text(json.dumps(candidate, indent=2) + "\n")
    state = read(CAMPAIGN / "queue_state.json")
    assert state["stage"] in ("formal_active", "complete")
    before = {entry["case_id"]: entry["pid"] for entry in state["entries"].values() if entry["state"] == "running"}
    assert all(live_or_finished(e) for e in state["entries"].values() if e["state"] == "running")
    systemctl("stop")
    try:
        atomically(CAMPAIGN / "queue_override.json", candidate)
        if state["stage"] == "complete":
            state["stage"] = "formal_active"
            atomically(CAMPAIGN / "queue_state.json", state)
        systemctl("start")
        time.sleep(3)
        assert service_active()
        assert read(CAMPAIGN / "progress.json")["active_case_count"] == 50
        after = read(CAMPAIGN / "queue_state.json")
        for entry in after["entries"].values():
            if entry["case_id"] in before and entry["state"] == "running":
                assert entry["pid"] == before[entry["case_id"]]
    except BaseException:
        systemctl("stop")
        (CAMPAIGN / "queue_override.json").write_bytes((backup / "queue_override_before.json").read_bytes())
        (CAMPAIGN / "queue_state.json").write_bytes((backup / "queue_state_before.json").read_bytes())
        systemctl("start")
        raise
    result = {"admitted_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
              "active_second_host_cases": 50, "m7m8_cases": 16,
              "smoke": receipts, "manifest_sha256": sha(manifest_path),
              "backup": str(backup), "preserved_running_pids": before}
    atomically(CAMPAIGN / "m7m8_admission_receipt.json", result)
    return result

def main():
    while True:
        current = {(m, a): status(m, a) for m in ("M7", "M8") for a in ("A1", "A3")}
        if any(state == "failed" for state in current.values()):
            atomically(CAMPAIGN / "m7m8_admission_failure.json",
                       {"statuses": {m + a: s for (m, a), s in current.items()}, "utc": stamp()})
            raise RuntimeError("M7/M8 smoke failed; formal queue unchanged")
        if (CAMPAIGN / "m6_admission_receipt.json").exists():
            if current[("M8", "A1")] == "not_started":
                launch_m8("A1")
            elif current[("M8", "A1")] == "succeeded" and current[("M8", "A3")] == "not_started":
                launch_m8("A3")
        if all(state == "succeeded" for state in current.values()):
            print(json.dumps(admit()), flush=True)
            return
        time.sleep(60)

if __name__ == "__main__":
    main()
