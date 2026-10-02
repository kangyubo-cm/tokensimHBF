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


def _read_plan(source: Path) -> list[dict[str, Any]]:
    rows = []
    with source.open("r", encoding="utf-8") as reader:
        for line in reader:
            if line.strip():
                rows.append(json.loads(line))
    for before, after in zip(rows, rows[1:]):
        if float(after["timestamp"]) < float(before["timestamp"]):
            raise ValueError("source plan timestamps are not ordered")
    return rows


def _ks(sample: list[int], population: list[int]) -> float:
    import numpy as np
    a, b = np.sort(np.asarray(sample)), np.sort(np.asarray(population))
    grid = np.concatenate([a, b])
    return float(np.max(np.abs(np.searchsorted(a, grid, side="right") / len(a)
                                - np.searchsorted(b, grid, side="right") / len(b))))


def select_window(rows: list[dict[str, Any]], window_s: float, selection: str,
                  grid_s: float = 60.0) -> dict[str, Any]:
    """Pick the window start by a fixed, pre-declared rule.

    ``representative``: among starts on a ``grid_s`` grid, minimise the largest
    relative deviation of request, input-token and output-token arrival rates
    from the whole prepared plan's means (earliest start on ties).
    ``first``: start at 0.
    """
    import numpy as np
    ts = np.array([float(row["timestamp"]) for row in rows])
    inp = np.array([int(row["input_length"]) for row in rows])
    out = np.array([int(row["output_length"]) for row in rows])
    span = float(ts[-1])
    full = (len(ts) / span, inp.sum() / span, out.sum() / span)
    in_cum = np.concatenate([[0], np.cumsum(inp)])
    out_cum = np.concatenate([[0], np.cumsum(out)])
    candidates = [0.0] if selection == "first" else list(np.arange(0.0, span - window_s + 1e-9, grid_s))
    if selection not in {"first", "representative"}:
        raise ValueError("selection must be first or representative")
    best = None
    for start in candidates:
        lo, hi = int(np.searchsorted(ts, start)), int(np.searchsorted(ts, start + window_s))
        if hi <= lo:
            continue
        rates = ((hi - lo) / window_s, (in_cum[hi] - in_cum[lo]) / window_s,
                 (out_cum[hi] - out_cum[lo]) / window_s)
        deviation = max(abs(rate / mean - 1.0) for rate, mean in zip(rates, full))
        if best is None or deviation < best["max_rate_deviation"] - 1e-15:
            best = {"start_s": float(start), "lo": lo, "hi": hi, "max_rate_deviation": deviation,
                    "window_rates": {"requests_per_s": rates[0], "input_tokens_per_s": rates[1],
                                     "output_tokens_per_s": rates[2]}}
    best["plan_means"] = {"requests_per_s": full[0], "input_tokens_per_s": full[1],
                          "output_tokens_per_s": full[2]}
    best["ks_input_length"] = _ks(inp[best["lo"]:best["hi"]], inp)
    best["ks_output_length"] = _ks(out[best["lo"]:best["hi"]], out)
    best["grid_s"] = grid_s
    best["selection"] = selection
    return best


def window_plan(source: Path, window_s: float, target: Path,
                selection: str = "representative") -> dict[str, Any]:
    """Cut one window of a prepared 4-QPS plan.

    Rows are unchanged except that ``timestamp`` is shifted so the first kept
    arrival is 0 (inter-arrival gaps exact, no rescaling); the prepared-plan
    time is kept as ``window_plan_timestamp``.
    """
    source_meta = _read(source.with_name(source.name + ".meta.json"))
    rows = _read_plan(source)
    chosen = select_window(rows, window_s, selection)
    kept = rows[chosen["lo"]:chosen["hi"]]
    origin = float(kept[0]["timestamp"])
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".tmp")
    input_tokens = output_tokens = 0
    max_input = max_output = max_total = 0
    roots: set[Any] = set()
    with temporary.open("w", encoding="utf-8") as out:
        for row in kept:
            shifted = dict(row)
            shifted["window_plan_timestamp"] = row["timestamp"]
            shifted["timestamp"] = float(row["timestamp"]) - origin
            out.write(json.dumps(shifted, ensure_ascii=False, separators=(",", ":")) + "\n")
            input_tokens += int(row["input_length"])
            output_tokens += int(row["output_length"])
            max_input = max(max_input, int(row["input_length"]))
            max_output = max(max_output, int(row["output_length"]))
            max_total = max(max_total, int(row["input_length"]) + int(row["output_length"]))
            roots.add(row.get("session_root_id"))
    os.replace(temporary, target)
    meta = {
        "schema_version": "hbf-trace-window-v2",
        "trace_id": source_meta["trace_id"],
        "selection_rule": (
            "representative: window start on a 60 s grid of the prepared 4-QPS plan minimising the "
            "largest relative deviation of request/input-token/output-token rates from the plan means; "
            "first: start 0"),
        "selection": {key: value for key, value in chosen.items() if key not in {"lo", "hi"}},
        "window_s": window_s,
        "window_start_plan_s": chosen["start_s"],
        "timestamp_origin_plan_s": origin,
        "timestamp_transform": "timestamp = prepared_plan_timestamp - timestamp_origin_plan_s (shift only)",
        "source_plan_file": str(source),
        "source_plan_sha256": sha256_file(source),
        "source_plan_meta": source_meta,
        "plan_file": str(target),
        "plan_sha256": sha256_file(target),
        "request_count": len(kept),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "last_arrival_s": float(kept[-1]["timestamp"]) - origin,
        "arrival_window_s": chosen["start_s"] + window_s - origin,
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
        tag = "r" if args.selection == "representative" else "f"
        target = (campaign / "inputs" / "traces" / "windows"
                  / f"{trace}_q4_w{int(args.window_s)}{tag}_v2.jsonl")
        plans[trace] = window_plan(source, args.window_s, target, args.selection)
        chosen = plans[trace]["selection"]
        print(f"{trace}: start {chosen['start_s']:.0f}s, {plans[trace]['request_count']} requests, "
              f"{plans[trace]['input_tokens']} in / {plans[trace]['output_tokens']} out tokens, "
              f"rate dev {chosen['max_rate_deviation'] * 100:.1f}%, KS in/out "
              f"{chosen['ks_input_length']:.3f}/{chosen['ks_output_length']:.3f}")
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
                "window_start_plan_s": plan["window_start_plan_s"],
                "timestamp_origin_plan_s": plan["timestamp_origin_plan_s"],
                "selection": plan["selection"],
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


def _physical_cores() -> list[tuple[int, ...]]:
    """Logical CPUs grouped by physical core (SMT siblings together)."""
    cores: dict[tuple[int, ...], None] = {}
    allowed = os.sched_getaffinity(0)
    for cpu_dir in sorted(Path("/sys/devices/system/cpu").glob("cpu[0-9]*"),
                          key=lambda path: int(path.name[3:])):
        siblings_file = cpu_dir / "topology" / "thread_siblings_list"
        if not siblings_file.exists():
            continue
        siblings: list[int] = []
        for part in siblings_file.read_text().strip().split(","):
            if "-" in part:
                low, high = part.split("-")
                siblings.extend(range(int(low), int(high) + 1))
            else:
                siblings.append(int(part))
        group = tuple(sorted(cpu for cpu in siblings if cpu in allowed))
        if group:
            cores[group] = None
    return list(cores)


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
        self.cores = _physical_cores()
        self.order = {item["case_id"]: index for index, item in enumerate(self.index["cases"])}
        self.totals = {}
        for item in self.index["cases"]:
            plan = self.index["plans"][item["trace"]]
            self.totals[item["case_id"]] = (plan["request_count"], plan["output_tokens"])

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
                item["eta_s"] = self.eta_s(cid, item)
                continue
            self.children.pop(cid, None)
            status_file = Path(item["output"]) / "status.json"
            status = _read(status_file) if status_file.exists() else {}
            item["state"] = status.get("state") or "lost"
            item["reason"] = status.get("reason")
            item["finished_utc"] = _utc()
            runtime_file = Path(item["output"]) / "runtime.json"
            engine_finished = False
            if runtime_file.exists():
                try:
                    engine_finished = bool(_read(runtime_file).get("engine_result_file"))
                except (OSError, ValueError):
                    engine_finished = False
            # Retry only a crash before the engine produced its result; a run
            # that finished but failed checks keeps its evidence for review.
            if (item["state"] in {"failed", "lost"} and not engine_finished
                    and item["attempts"] < self.args.max_attempts):
                item["state"] = "pending"
                item["previous_failure"] = status.get("reason") or "process exited without status"

    def eta_s(self, case_id: str, item: dict[str, Any]) -> float | None:
        """Remaining wall time from request/output-token completion (rough)."""
        path = Path(item["output"]) / "progress.json"
        try:
            progress = _read(path)
        except (OSError, ValueError):
            return None
        wall = float(progress.get("wall_elapsed_s") or 0.0)
        requests, output_tokens = self.totals[case_id]
        fraction = max(progress.get("succeeded_requests", 0) / max(requests, 1),
                       progress.get("produced_output_tokens", 0) / max(output_tokens, 1))
        if wall < self.args.eta_min_wall_s or fraction < 0.005:
            return None
        return wall * (1.0 - min(fraction, 0.999)) / fraction

    def place(self) -> None:
        """Dedicate whole physical cores to the longest-running workers.

        The top ``exclusive_cores`` running cases (measured ETA, else the
        heaviness order) each get one SMT thread of their own core with the
        sibling left idle; every other worker shares the remaining logical
        CPUs. Placement is re-evaluated every tick with sched_setaffinity.
        """
        running = self.running()

        def rank(cid: str) -> tuple:
            eta = running[cid].get("eta_s")
            if eta is not None and eta > self.args.exclusive_min_eta_s:
                return (0, -eta, self.order[cid])
            if eta is None:
                return (1, 0.0, self.order[cid])
            return (2, -eta, self.order[cid])

        ranked = sorted(running, key=rank)
        exclusive = ranked[:self.args.exclusive_cores]
        previous = {cid: tuple(running[cid].get("core") or ()) for cid in exclusive}
        free_cores = [core for core in self.cores if core not in previous.values()]
        assignment: dict[str, tuple[int, ...]] = {}
        for cid in exclusive:
            core = previous[cid]
            if core and core in self.cores:
                assignment[cid] = core
            elif free_cores:
                assignment[cid] = free_cores.pop()
        taken = set(assignment.values())
        shared_cpus = sorted(cpu for core in self.cores if core not in taken for cpu in core)
        self.shared_capacity = max(len(shared_cpus) - self.args.reserve_threads, 1)
        for cid, item in running.items():
            if cid in assignment:
                cpus = {assignment[cid][0]}
                item["core"] = list(assignment[cid])
                item["placement"] = "exclusive_core"
            else:
                cpus = set(shared_cpus)
                item["core"] = None
                item["placement"] = "shared"
            try:
                if os.sched_getaffinity(item["pid"]) != cpus:
                    os.sched_setaffinity(item["pid"], cpus)
            except (ProcessLookupError, PermissionError, OSError):
                pass
        self.state["placement"] = {"exclusive": {cid: list(core) for cid, core in assignment.items()},
                                   "shared_cpus": len(shared_cpus),
                                   "shared_capacity": self.shared_capacity}

    def admit(self) -> None:
        running = self.running()
        shared = sum(1 for item in running.values() if item.get("placement") != "exclusive_core")
        if len(running) >= self.args.max_workers or shared >= getattr(self, "shared_capacity", 1 << 30):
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
        admitted = 0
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
            admitted += 1
            shared += 1
            # A few admissions per tick; RSS evidence accumulates between ticks.
            if (admitted >= self.args.admit_per_tick or len(running) + admitted >= self.args.max_workers
                    or shared >= getattr(self, "shared_capacity", 1 << 30)):
                return

    def summary(self) -> None:
        counts: dict[str, int] = {}
        lines = [f"# {self.args.name} — updated {_utc()}", "",
                 "| case | state | attempt | sim_s | arrived | done | steps | wall_h | eta_h | cpu | rss_gb |",
                 "|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|"]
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
                f"{(item['eta_s'] / 3600) if item.get('eta_s') is not None else float('nan'):.1f} | "
                f"{item.get('placement') or '-'} | "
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
                    self.place()
                    self.admit()
                    self.place()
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
    prep.add_argument("--selection", choices=("representative", "first"), default="representative")
    prep.add_argument("--counter-interval-s", type=float, default=0.5)
    run = sub.add_parser("run")
    run.add_argument("--campaign-root", type=Path, required=True)
    run.add_argument("--name", required=True)
    run.add_argument("--python", default=sys.executable)
    run.add_argument("--max-workers", type=int, default=50)
    run.add_argument("--admit-per-tick", type=int, default=4)
    run.add_argument("--max-attempts", type=int, default=2)
    run.add_argument("--min-free-disk-gib", type=float, default=25)
    run.add_argument("--min-available-gib", type=float, default=36)
    run.add_argument("--initial-reservation-gib", type=float, default=4)
    run.add_argument("--nice", type=int, default=5)
    run.add_argument("--tick-s", type=float, default=20)
    run.add_argument("--exclusive-cores", type=int, default=12,
                     help="physical cores dedicated to the longest-running cases")
    run.add_argument("--exclusive-min-eta-s", type=float, default=3 * 3600)
    run.add_argument("--eta-min-wall-s", type=float, default=900)
    run.add_argument("--reserve-threads", type=int, default=2)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args)
    else:
        Dispatcher(args).loop()


if __name__ == "__main__":
    main()
