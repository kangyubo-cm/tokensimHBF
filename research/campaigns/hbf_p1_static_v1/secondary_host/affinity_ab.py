"""Reversible host-affinity comparison; scientific workers and outputs are untouched."""
import datetime
import json
import os
import pathlib
import signal
import statistics
import subprocess
import time

ROOT = pathlib.Path("/home/kyb/HBFidea/campaigns/hbf_p1_static_v1/results/m78_rankproc_a3_v1")
OUTPUT = pathlib.Path("/home/kyb/HBFidea/diagnostics/final56_affinity_ab_20260930")
NAMES = ("m7-a3-tracea", "m8-a3-thinking", "m8-a3-tracea", "m7-a3-thinking")
POOL = set(range(26)) - {22, 25}
WINDOW = 120

def write(name, data):
    temp = OUTPUT / (name + ".tmp")
    temp.write_text(json.dumps(data, indent=2) + "\n")
    os.replace(temp, OUTPUT / name)

def proc_identity(pid):
    folder = pathlib.Path("/proc") / str(pid)
    raw = (folder / "stat").read_text()
    tail = raw[raw.rfind(")") + 2:].split()
    return {
        "pid": pid, "start_ticks": tail[19],
        "command": (folder / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace"),
        "uid": folder.stat().st_uid,
    }

def same_process(identity):
    try:
        current = proc_identity(identity["pid"])
        return current == identity
    except (FileNotFoundError, ProcessLookupError):
        return False

def cpu_stats():
    result = {}
    for line in pathlib.Path("/proc/stat").read_text().splitlines():
        fields = line.split()
        if fields[0].startswith("cpu") and fields[0][3:].isdigit():
            values = list(map(int, fields[1:]))
            result[fields[0]] = [sum(values), values[3] + values[4]]
    return result

def snapshot():
    cases = {}
    for name in NAMES:
        path = ROOT / name
        case = json.loads((path / "case.json").read_text())
        status = json.loads((path / "status.json").read_text())
        assert status["state"] == "running", (name, status)
        progress_file = path / "progress.json"
        progress = json.loads(progress_file.read_text())
        assert time.time() - progress_file.stat().st_mtime < 120, name
        cases[name] = {
            "produced_output_tokens": progress.get("produced_output_tokens", 0),
            "succeeded_requests": progress.get("succeeded_requests", 0),
            "steps": progress.get("steps", 0),
            "total_output_tokens": case["trace"]["output_tokens"],
            "sim_time_s": progress.get("sim_time_s"),
        }
    return {"wall_time": time.time(), "monotonic": time.monotonic(),
            "cases": cases, "cpu": cpu_stats()}

def rates(first, last):
    elapsed = last["monotonic"] - first["monotonic"]
    rows = {}
    for name in NAMES:
        a = first["cases"][name]
        b = last["cases"][name]
        rows[name] = {
            "output_tokens_s": (b["produced_output_tokens"] - a["produced_output_tokens"]) / elapsed,
            "steps_s": (b["steps"] - a["steps"]) / elapsed,
            "completed_fraction_s": (b["produced_output_tokens"] - a["produced_output_tokens"]) / elapsed / b["total_output_tokens"],
        }
    busy = []
    for cpu in range(26):
        key = "cpu" + str(cpu)
        total = last["cpu"][key][0] - first["cpu"][key][0]
        idle = last["cpu"][key][1] - first["cpu"][key][1]
        busy.append(1 - idle / total if total else 0)
    return {"elapsed_s": elapsed, "cases": rows, "physical_busy_pct": 100 * statistics.fmean(busy)}

def interrupted(signum, frame):
    raise RuntimeError("affinity test interrupted by signal " + str(signum))

def main():
    OUTPUT.mkdir(parents=True, exist_ok=False)
    ps = subprocess.check_output(["ps", "-eo", "pid,ppid"], text=True)
    children = {}
    for line in ps.splitlines()[1:]:
        pid, parent = map(int, line.split())
        children.setdefault(parent, []).append(pid)
    targets = []
    for name in NAMES:
        status = json.loads((ROOT / name / "status.json").read_text())
        parent = status["pid"]
        identity = proc_identity(parent)
        assert str(ROOT / name) in identity["command"]
        assert identity["uid"] == os.getuid()
        direct = sorted(children.get(parent, []))
        assert len(direct) == 9, (name, direct)
        coordinator, ranks = direct[0], direct[1:]
        assert len(os.sched_getaffinity(coordinator)) == 1
        assert min(os.sched_getaffinity(coordinator)) >= 26
        for pid in ranks:
            item = proc_identity(pid)
            assert item["uid"] == os.getuid() and str(ROOT / name) in item["command"]
            mask = sorted(os.sched_getaffinity(pid))
            assert len(mask) == 1
            targets.append({"identity": item, "case": name, "original_affinity": mask})
    assert len(targets) == 32 and len(POOL) == 24
    write("original_affinities.json", targets)
    write("control.json", {"pool": sorted(POOL), "seconds_per_window": WINDOW,
                          "scope": "host affinity only; no worker restart or science change"})
    changed = []
    try:
        start = snapshot()
        write("baseline_start.json", start)
        time.sleep(WINDOW)
        end = snapshot()
        baseline = rates(start, end)
        write("baseline_end.json", end)
        write("baseline_rates.json", baseline)
        for target in targets:
            assert same_process(target["identity"])
            os.sched_setaffinity(target["identity"]["pid"], POOL)
            changed.append(target)
        candidate_start = snapshot()
        write("pool_start.json", candidate_start)
        time.sleep(WINDOW)
        candidate_end = snapshot()
        pooled = rates(candidate_start, candidate_end)
        write("pool_end.json", candidate_end)
        ratios = {name: pooled["cases"][name]["output_tokens_s"] / baseline["cases"][name]["output_tokens_s"]
                  for name in NAMES if baseline["cases"][name]["output_tokens_s"] > 0}
        before_total = sum(x["completed_fraction_s"] for x in baseline["cases"].values())
        after_total = sum(x["completed_fraction_s"] for x in pooled["cases"].values())
        result = {
            "completed_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "baseline": baseline, "pool": pooled, "case_speed_ratios": ratios,
            "median_case_ratio": statistics.median(ratios.values()),
            "total_completion_fraction_ratio": after_total / before_total,
            "restored_original_affinities": True,
            "progress_quantization": "production progress files may lag; short windows are preliminary",
        }
        write("result.json", result)
        print(json.dumps(result), flush=True)
    finally:
        restored = []
        for target in changed:
            if same_process(target["identity"]):
                os.sched_setaffinity(target["identity"]["pid"], set(target["original_affinity"]))
                restored.append(target["identity"]["pid"])
        write("restoration.json", {"restored_pids": restored, "changed_pids": len(changed)})

if __name__ == "__main__":
    for value in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(value, interrupted)
    main()
