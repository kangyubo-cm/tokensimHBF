"""Windowed-trace B200 prefix-off campaign: case preparation and dispatch.

The four prepared 4-QPS Qwen Bailian plans are cut to their first
``window_s`` seconds of arrivals (all fields of every kept row unchanged, the
rest dropped). Each of the 128 model x architecture x trace cells then runs
the formal case configuration against that window with the drain policy of
the full campaign. One dispatcher process owns admission; workers are
ordinary run_case processes in "window" mode and survive dispatcher restarts.
"""
from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from .contracts.schema import digest
from .run_case import _atomic_json, _git, _read
from .trace_plan import sha256_file

TRACES = ("traceA", "traceB", "thinking", "coder")
TRACE_FILES = {"traceA": "traceA", "traceB": "traceB", "thinking": "thinking", "coder": "coder"}
MODEL_ORDER = ("M8", "M7", "M6", "M2", "M5", "M3", "M1", "M4")
ARCH_ORDER = ("A2", "A3", "A1", "A0")
TRACE_ORDER = ("coder", "thinking", "traceA", "traceB")
GIB = 1024 ** 3


def _utc() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def window_plan(source: Path, window_s: float, target: Path) -> dict[str, Any]:
    """Keep plan rows whose scaled arrival is in [0, window_s); rows unchanged."""
    source_meta = _read(source.with_name(source.name + ".meta.json"))
    kept = 0
    input_tokens = output_tokens = 0
    max_input = max_output = max_total = 0
    last = 0.0
    roots: set[Any] = set()
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".tmp")
    with source.open("r", encoding="utf-8") as reader, temporary.open("w", encoding="utf-8") as out:
        previous = -1.0
        for line in reader:
            if not line.strip():
                continue
            row = json.loads(line)
            timestamp = float(row["timestamp"])
            if timestamp < previous:
                raise ValueError("source plan timestamps are not ordered")
            previous = timestamp
            if timestamp >= window_s:
                break
            out.write(line if line.endswith("\n") else line + "\n")
            kept += 1
            input_tokens += int(row["input_length"])
            output_tokens += int(row["output_length"])
            max_input = max(max_input, int(row["input_length"]))
            max_output = max(max_output, int(row["output_length"]))
            max_total = max(max_total, int(row["input_length"]) + int(row["output_length"]))
            last = timestamp
            roots.add(row.get("session_root_id"))
    os.replace(temporary, target)
    meta = {
        "schema_version": "hbf-trace-window-v1",
        "trace_id": source_meta["trace_id"],
        "selection": "first arrivals with prepared 4-QPS timestamp < window_s; rows byte-identical",
        "window_s": window_s,
        "source_plan_file": str(source),
        "source_plan_sha256": sha256_file(source),
        "source_plan_meta": source_meta,
        "plan_file": str(target),
        "plan_sha256": sha256_file(target),
        "request_count": kept,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "last_arrival_s": last,
        "arrival_window_s": window_s,
        "max_input_tokens": max_input,
        "max_output_tokens": max_output,
        "max_total_tokens": max_total,
        "session_root_count": len(roots),
        "target_qps_node": source_meta["target_qps_node"],
        "open_loop": True, "order_preserved": True, "lengths_preserved": True,
        "hashes_preserved": True, "no_second_scaling": True,
    }
    _atomic_json(target.with_name(target.name + ".meta.json"), meta)
    return meta


def _rebase(path: str | None, old_root: str, new_root: Path) -> str | None:
    if path is None:
        return None
    if not path.startswith(old_root + "/"):
        raise ValueError(f"{path} is outside release {old_root}")
    return str(new_root / path[len(old_root) + 1:])


def prepare(args: argparse.Namespace) -> None:
    campaign = args.campaign_root.resolve()
    release = args.release.resolve()
    commit = _git(release, "rev-parse", "HEAD")
    if _git(release, "status", "--porcelain", "--untracked-files=no"):
        raise SystemExit("release checkout is dirty")
    manifest = _read(args.template_manifest)
    template = [case for case in manifest["cases"] if case["case_id"].startswith("b200-off-")]
    # One reviewed configuration per model/architecture (the majority code
    # commit of its live cases); the four traces differ only in the plan.
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    trace_sources: dict[str, dict[str, Any]] = {}
    for case in template:
        groups.setdefault((case["model"]["id"], case["architecture"]["id"]), []).append(case)
        trace_sources.setdefault(case["trace"]["id"], case["trace"])
    if len(groups) != 32 or set(trace_sources) != set(TRACES):
        raise SystemExit(f"template covers {len(groups)} model/architecture pairs, need 32")
    cases = []
    for key, members in sorted(groups.items()):
        commits = [member["code"]["commit"] for member in members]
        majority = max(set(commits), key=lambda commit: (commits.count(commit), commit))
        base = sorted((member for member in members if member["code"]["commit"] == majority),
                      key=lambda member: member["trace"]["id"] != "traceA")[0]
        for trace_id in TRACES:
            cases.append({**base, "trace": trace_sources[trace_id],
                          "case_id": f"{base['case_id']}#{trace_id}"})
    root = campaign / args.name
    (root / "cases").mkdir(parents=True, exist_ok=True)
    plans = {}
    for trace in TRACES:
        source = campaign / "inputs" / "traces" / f"{TRACE_FILES[trace]}_q4_root_v1.jsonl"
        target = campaign / "inputs" / "traces" / "windows" / f"{trace}_q4_w{int(args.window_s)}_v1.jsonl"
        plans[trace] = window_plan(source, args.window_s, target)
        print(f"{trace}: {plans[trace]['request_count']} requests, "
              f"{plans[trace]['input_tokens']} in / {plans[trace]['output_tokens']} out tokens")
    index = []
    for case in cases:
        old_root = case["code"]["root"]
        model, arch, trace_id = case["model"]["id"], case["architecture"]["id"], case["trace"]["id"]
        plan = plans[trace_id]
        runtime = dict(case["runtime"])
        for key in ("model_psla_file", "cluster_file", "memory_system_profile_file", "data_root"):
            runtime[key] = _rebase(runtime.get(key), old_root, release)
        for key_file, key_sha in (("model_psla_file", "model_psla_sha256"),
                                  ("cluster_file", "cluster_sha256"),
                                  ("memory_system_profile_file", "memory_system_profile_sha256")):
            runtime[key_sha] = sha256_file(Path(runtime[key_file]))
        case_id = f"b200-off-w{int(args.window_s)}-{model.lower()}-{arch.lower()}-{trace_id.lower()}"
        window_case = {
            "schema_version": "hbf-window-case-v1",
            "case_id": case_id,
            "source_formal_case_id": case["case_id"].split("#")[0],
            "source_formal_configuration_sha256": case.get("configuration_sha256"),
            "model": case["model"], "architecture": case["architecture"],
            "fabric": case["fabric"],
            "trace": {
                "id": trace_id, "plan_file": plan["plan_file"], "plan_sha256": plan["plan_sha256"],
                "request_count": plan["request_count"], "input_tokens": plan["input_tokens"],
                "output_tokens": plan["output_tokens"], "window_s": plan["window_s"],
                "arrival_window_s": plan["arrival_window_s"],
                "last_arrival_s": plan["last_arrival_s"],
                "max_input_tokens": plan["max_input_tokens"],
                "max_output_tokens": plan["max_output_tokens"],
                "max_total_tokens": plan["max_total_tokens"],
                "source_plan_file": plan["source_plan_file"],
                "source_plan_sha256": plan["source_plan_sha256"],
                "source_trace_file": case["trace"].get("source_file"),
                "source_trace_sha256": case["trace"].get("source_sha256"),
                "order_preserved": True, "lengths_preserved": True, "hashes_preserved": True,
            },
            "serving": case["serving"],
            "runtime": runtime,
            "recording": {**case["recording"],
                          "counter_min_interval_s": args.counter_interval_s,
                          "counter_note": "cumulative snapshots kept once per interval per rank plus the last"},
            "required_observability": case["required_observability"],
            "tensor_residency_ledger": case["tensor_residency_ledger"],
            "code": {"commit": commit, "dirty": False, "root": str(release)},
            "execution": {"lazy_fabric_effects": True, "periodic_wave_units": True,
                          "step_route_table": True},
        }
        window_case["configuration_sha256"] = digest(window_case)
        path = root / "cases" / f"{case_id}.json"
        _atomic_json(path, window_case)
        index.append({"case_id": case_id, "file": str(path), "model": model,
                      "architecture": arch, "trace": trace_id,
                      "priority": (ARCH_ORDER.index(arch), MODEL_ORDER.index(model),
                                   TRACE_ORDER.index(trace_id))})
    index.sort(key=lambda item: item["priority"])
    _atomic_json(root / "cases.json", {"name": args.name, "window_s": args.window_s,
                                       "release": str(release), "commit": commit,
                                       "plans": plans, "cases": index,
                                       "created_utc": _utc()})
    print(f"prepared {len(index)} cases in {root}")


# Dispatch ---------------------------------------------------------------

def _mem_available() -> int:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024
    raise RuntimeError("MemAvailable missing")


def _rss(pid: int) -> int:
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024
    except (FileNotFoundError, ProcessLookupError):
        pass
    return 0


def _cmdline(pid: int) -> str:
    try:
        return Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode("utf-8", "replace")
    except (FileNotFoundError, ProcessLookupError):
        return ""


def _free_disk(path: Path) -> int:
    stat = os.statvfs(path)
    return stat.f_bavail * stat.f_frsize


class Dispatcher:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.root = (args.campaign_root / args.name).resolve()
        self.index = _read(self.root / "cases.json")
        self.state_path = self.root / "queue_state.json"
        self.state = _read(self.state_path) if self.state_path.exists() else {
            "cases": {item["case_id"]: {"state": "pending", "attempts": 0}
                      for item in self.index["cases"]}}
        self.release = Path(self.index["release"])
        self.python = args.python
        self.results = self.root / "results"
        self.results.mkdir(exist_ok=True)
        self.children: dict[str, subprocess.Popen] = {}

    def save(self) -> None:
        self.state["updated_utc"] = _utc()
        _atomic_json(self.state_path, self.state)

    def running(self) -> dict[str, dict[str, Any]]:
        return {cid: item for cid, item in self.state["cases"].items() if item["state"] == "running"}

    def reap(self) -> None:
        for cid, item in self.running().items():
            pid = item["pid"]
            child = self.children.get(cid)
            alive = (child.poll() is None) if child is not None else (
                item.get("case_file", "") in _cmdline(pid))
            if alive:
                item["rss_bytes"] = _rss(pid)
                item["peak_rss_bytes"] = max(item.get("peak_rss_bytes", 0), item["rss_bytes"])
                continue
            self.children.pop(cid, None)
            status_file = Path(item["output"]) / "status.json"
            status = _read(status_file) if status_file.exists() else {}
            item["state"] = status.get("state") or "lost"
            item["reason"] = status.get("reason")
            item["finished_utc"] = _utc()
            if item["state"] not in {"succeeded", "overloaded_with_backlog", "capacity_limited",
                                     "workspace_infeasible", "weight_infeasible",
                                     "unsupported_model_path"} and item["attempts"] < self.args.max_attempts:
                item["state"] = "pending"
                item["previous_failure"] = status.get("reason") or "process exited without status"

    def admit(self) -> None:
        running = self.running()
        if len(running) >= self.args.max_workers:
            return
        if _free_disk(self.root) < self.args.min_free_disk_gib * GIB:
            self.state["admission_hold"] = "low disk"
            return
        reserved = sum(max(self.args.initial_reservation_gib * GIB,
                           item.get("peak_rss_bytes", 0) * 1.25) - item.get("rss_bytes", 0)
                       for item in running.values())
        if _mem_available() - max(reserved, 0) < self.args.min_available_gib * GIB:
            self.state["admission_hold"] = "memory"
            return
        self.state["admission_hold"] = None
        for entry in self.index["cases"]:
            item = self.state["cases"][entry["case_id"]]
            if item["state"] != "pending" or item.get("held"):
                continue
            item["attempts"] += 1
            output = self.results / entry["case_id"] / f"attempt-{item['attempts']:04d}"
            output.parent.mkdir(parents=True, exist_ok=True)
            log = (self.results / entry["case_id"] / f"attempt-{item['attempts']:04d}.stdout").open("w")
            env = {**os.environ, "PYTHONPATH": str(self.release),
                   "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                   "ARROW_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1"}
            child = subprocess.Popen(
                ["nice", "-n", str(self.args.nice), self.python, "-m", "research.hbf_campaign.run_case",
                 "--mode", "window", "--repo", str(self.release), "--output", str(output),
                 "--pilot-config", entry["file"]],
                cwd=self.release, env=env, stdout=log, stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            log.close()
            self.children[entry["case_id"]] = child
            item.update({"state": "running", "pid": child.pid, "output": str(output),
                         "case_file": entry["file"], "started_utc": _utc(),
                         "rss_bytes": 0, "peak_rss_bytes": 0})
            print(f"{_utc()} start {entry['case_id']} pid={child.pid}", flush=True)
            return  # one admission per tick lets RSS evidence accumulate

    def summary(self) -> None:
        counts: dict[str, int] = {}
        lines = [f"# {self.args.name} — updated {_utc()}", "",
                 "| case | state | attempt | sim_s | arrived | done | steps | wall_h | rss_gb |",
                 "|---|---|---|---:|---:|---:|---:|---:|---:|"]
        for entry in self.index["cases"]:
            item = self.state["cases"][entry["case_id"]]
            counts[item["state"]] = counts.get(item["state"], 0) + 1
            progress = {}
            if item.get("output"):
                path = Path(item["output"]) / "progress.json"
                if path.exists():
                    try:
                        progress = _read(path)
                    except (OSError, ValueError):
                        progress = {}
            lines.append(
                f"| {entry['case_id']} | {item['state']} | {item['attempts']} | "
                f"{progress.get('sim_time_s', 0):.1f} | {progress.get('arrived_requests', 0)} | "
                f"{progress.get('succeeded_requests', 0)} | {progress.get('step_count', 0)} | "
                f"{progress.get('wall_elapsed_s', 0) / 3600:.2f} | "
                f"{item.get('peak_rss_bytes', 0) / GIB:.1f} |")
        header = (f"states: {json.dumps(counts, sort_keys=True)}; "
                  f"mem_available={_mem_available() / GIB:.0f} GiB; "
                  f"free_disk={_free_disk(self.root) / GIB:.0f} GiB; "
                  f"hold={self.state.get('admission_hold')}")
        self.state["counts"] = counts
        (self.root / "status.md").write_text("\n".join([lines[0], "", header, *lines[1:]]) + "\n")

    def loop(self) -> None:
        stop = {"flag": False}

        def handler(*_):
            stop["flag"] = True
        signal.signal(signal.SIGTERM, handler)
        signal.signal(signal.SIGINT, handler)
        with (self.root / "dispatcher.lock").open("w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.state["dispatcher_pid"] = os.getpid()
            while not stop["flag"]:
                if (self.root / "PAUSE").exists():
                    self.state["admission_hold"] = "PAUSE file"
                    self.reap()
                else:
                    self.reap()
                    self.admit()
                self.summary()
                self.save()
                if not self.running() and all(
                        item["state"] != "pending" for item in self.state["cases"].values()):
                    print(f"{_utc()} all cases terminal", flush=True)
                    break
                for _ in range(int(self.args.tick_s)):
                    if stop["flag"]:
                        break
                    time.sleep(1)
            self.save()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--campaign-root", type=Path, required=True)
    prep.add_argument("--release", type=Path, required=True)
    prep.add_argument("--template-manifest", type=Path, required=True)
    prep.add_argument("--name", required=True)
    prep.add_argument("--window-s", type=float, required=True)
    prep.add_argument("--counter-interval-s", type=float, default=0.5)
    run = sub.add_parser("run")
    run.add_argument("--campaign-root", type=Path, required=True)
    run.add_argument("--name", required=True)
    run.add_argument("--python", default=sys.executable)
    run.add_argument("--max-workers", type=int, default=44)
    run.add_argument("--max-attempts", type=int, default=2)
    run.add_argument("--min-free-disk-gib", type=float, default=25)
    run.add_argument("--min-available-gib", type=float, default=36)
    run.add_argument("--initial-reservation-gib", type=float, default=4)
    run.add_argument("--nice", type=int, default=5)
    run.add_argument("--tick-s", type=float, default=20)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args)
    else:
        Dispatcher(args).loop()


if __name__ == "__main__":
    main()
