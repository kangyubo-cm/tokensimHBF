"""Run the remaining M5 A3 DP2 full-trace cases after A3 thinking succeeds."""
import datetime
import hashlib
import json
import os
import pathlib
import subprocess
import time

ROOT = pathlib.Path("/home/kyb/HBFidea/session2/results/final56_local_m5_dp2_v1")
REPO = pathlib.Path("/home/kyb/HBFidea/session2/results/final56_local_release_5acb5900816f76bffc699fa217dc06ebf285d0f9")
COMMIT = "5acb5900816f76bffc699fa217dc06ebf285d0f9"

def read(path):
    return json.loads(pathlib.Path(path).read_text())

def atomic(path, obj):
    path = pathlib.Path(path)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(obj, indent=2) + "\n")
    os.replace(temp, path)

def state_of(case_id):
    out = ROOT / "results" / case_id
    status = out / "status.json"
    if not status.exists():
        return "not_started" if not out.exists() else "starting"
    return read(status)["state"]

def main():
    base = read(ROOT / "manifest.json")
    current = next(row for row in base["cases"] if row["architecture"] == "A3")
    followup = read(ROOT / "followup_manifest.json")
    assert followup["code_commit"] == COMMIT and len(followup["cases"]) == 3
    assert subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip() == COMMIT
    rows = [current] + followup["cases"]
    for row in rows:
        cid = row["case_id"]
        file = pathlib.Path(row["file"])
        assert hashlib.sha256(file.read_bytes()).hexdigest() == row["sha256"]
        case = read(file)
        assert case["case_id"] == cid and case["code"]["commit"] == COMMIT
        assert case["model"]["id"] == "M5" and case["architecture"]["id"] == "A3"
        assert case["runtime"]["host_execution"] == {"mode": "dp_bundle", "cpu_affinity": [4, 6]}
        out = ROOT / "results" / cid
        while True:
            state = state_of(cid)
            if state == "succeeded":
                receipt = out / "postcheck.json"
                if not receipt.exists() or read(receipt).get("postcheck") != "passed":
                    raise RuntimeError("completed A3 case lacks postcheck: " + cid)
                break
            if state == "failed":
                raise RuntimeError("A3 case failed; later cases held: " + cid)
            if state == "not_started":
                if cid == current["case_id"]:
                    raise RuntimeError("initial A3 thinking disappeared before launch")
                env = os.environ.copy()
                env.update(PYTHONPATH=str(REPO), OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                           OPENBLAS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1", TMPDIR=str(ROOT / "tmp"))
                logpath = ROOT / "logs" / (cid + ".launcher.log")
                logpath.parent.mkdir(parents=True, exist_ok=True)
                with logpath.open("w") as log:
                    proc = subprocess.Popen(
                        ["taskset", "-c", "4,6", "/home/kyb/HBFidea/.venv/bin/python",
                         "-m", "research.hbf_campaign.static_p1.run",
                         "--case", str(file), "--output", str(out), "--repo", str(REPO)],
                        cwd=REPO, env=env, stdin=subprocess.DEVNULL,
                        stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                atomic(ROOT / "a3_queue_state.json", {"running_case": cid, "pid": proc.pid,
                        "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat()})
                print("A3_CASE_STARTED", cid, proc.pid, flush=True)
            elif state == "running":
                record = ROOT / "a3_queue_state.json"
                if record.exists():
                    pid = read(record).get("pid")
                    if pid and not (pathlib.Path("/proc") / str(pid)).exists():
                        raise RuntimeError("A3 worker disappeared without final status: " + cid)
            time.sleep(60)
    atomic(ROOT / "a3_queue_complete.json", {
        "state": "all_four_a3_cases_succeeded",
        "completed_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "case_ids": [row["case_id"] for row in rows],
    })
    print("A3_QUEUE_COMPLETE", flush=True)

if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        atomic(ROOT / "a3_queue_failure.json", {"error": repr(exc),
               "utc": datetime.datetime.now(datetime.timezone.utc).isoformat()})
        raise
