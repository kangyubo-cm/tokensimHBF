"""Local, no-LLM supervisor for one approved HBF campaign dispatcher and collector."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import signal
import sqlite3
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PHASES = (
    "b200_prefix_off_v1", "h100_prefix_off_v1",
    "h100_prefix_on_v1", "b200_prefix_on_v1",
)
RAM_BUDGET = 192_000_000_000
INITIAL_RESERVATION = 4_000_000_000
HOST_FREE_FLOOR = 48_000_000_000
DISK_FREE_FLOOR = 20 * 1024**3
MAX_WORKERS = 50


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp, path)


def _git(repo: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(repo), *args], text=True,
    ).strip()


def _process(pid: int) -> dict[str, Any] | None:
    try:
        proc = Path(f"/proc/{pid}")
        raw = (proc / "stat").read_text().rsplit(")", 1)[1].strip().split()
        args = [
            part.decode("utf-8", "replace")
            for part in (proc / "cmdline").read_bytes().split(b"\0") if part
        ]
        return {
            "pid": pid, "uid": proc.stat().st_uid, "start_ticks": int(raw[19]),
            "args": args, "cwd": str((proc / "cwd").resolve()),
        }
    except (OSError, ValueError, IndexError):
        return None


def _option(args: list[str], flag: str) -> str | None:
    try:
        return args[args.index(flag) + 1]
    except (ValueError, IndexError):
        return None


@dataclass(frozen=True)
class Config:
    root: Path
    controller_release: Path
    collector_release: Path
    inventory_file: Path
    inventory_sha256: str
    python: Path
    collector_output_dir: Path
    output_dir: Path
    poll_s: float
    collector_interval_s: float
    collector_timeout_s: float
    restart_backoff_s: float
    config_sha256: str

    @classmethod
    def load(cls, path: Path, *, check_releases: bool = True) -> "Config":
        data = _read(path)
        if data.get("schema_version") != "hbf-autonomous-supervisor-v1":
            raise ValueError("wrong supervisor config schema")
        root = Path(data["campaign_root"]).resolve(strict=True)
        if not root.is_relative_to(Path("/home/kyb/HBFidea")):
            raise ValueError("campaign root must stay under /home/kyb/HBFidea")
        controller = Path(data["controller_release"]).resolve(strict=True)
        collector = Path(data["collector_release"]).resolve(strict=True)
        inventory = Path(data["inventory_file"]).resolve(strict=True)
        # Keep the virtualenv executable path; resolving its symlink loses site-packages.
        python = Path(data["python"]).absolute()
        if not python.is_file():
            raise ValueError("configured Python executable is absent")
        output = Path(data["supervisor_output_dir"])
        result_output = Path(data["collector_output_dir"])
        for release in (controller, collector):
            if release.parent != (root / "releases").resolve():
                raise ValueError("only immutable campaign releases are accepted")
            if check_releases and (
                _git(release, "rev-parse", "HEAD") != release.name
                or _git(release, "status", "--porcelain")
            ):
                raise ValueError(f"release is not its exact clean commit: {release}")
        if inventory.parent != (root / "reports").resolve():
            raise ValueError("inventory must be an immutable campaign report")
        expected = data.get("inventory_sha256")
        if _sha(inventory) != expected:
            raise ValueError("frozen inventory raw SHA differs")
        for location in (output, result_output):
            if not location.is_relative_to(root / "reports"):
                raise ValueError("supervisor outputs must stay in campaign reports")
        intervals = {
            name: float(data[name]) for name in
            ("poll_s", "collector_interval_s", "collector_timeout_s",
             "restart_backoff_s")
        }
        if any(value <= 0 for value in intervals.values()):
            raise ValueError("supervisor intervals must be positive")
        return cls(
            root, controller, collector, inventory, expected, python,
            result_output, output, **intervals, config_sha256=_sha(path),
        )


class Supervisor:
    def __init__(self, config: Config) -> None:
        self.cfg = config
        self.inventory = _read(config.inventory_file)
        cases = self.inventory.get("cases") or []
        if (len(cases) != 512
                or len({case["run_key"] for case in cases}) != 512
                or {case["phase"] for case in cases} != set(PHASES)):
            raise ValueError("supervisor needs exact current 512-case inventory")
        self.cases = cases
        self.stop_requested = False
        self.last_collector_epoch_s = 0.0
        self.last_terminal_count = -1
        self.last_dispatch_attempt_s = 0.0
        self.last_collector: dict[str, Any] | None = None
        self.alerts: list[str] = []
        self.lock_handle = None

    def _acquire_lock(self) -> None:
        self.cfg.output_dir.mkdir(parents=True, exist_ok=True)
        handle = (self.cfg.output_dir / "supervisor.lock").open("a+")
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            handle.close()
            raise RuntimeError("another autonomous supervisor holds the control lock") from exc
        self.lock_handle = handle

    def _release_lock(self) -> None:
        if self.lock_handle is not None:
            fcntl.flock(self.lock_handle, fcntl.LOCK_UN)
            self.lock_handle.close()
            self.lock_handle = None

    def _dispatcher_pids(self) -> list[int]:
        found = []
        for item in Path("/proc").iterdir():
            if not item.name.isdigit():
                continue
            proc = _process(int(item.name))
            if (proc is not None and proc["uid"] == os.getuid()
                    and "research.hbf_campaign.queue" in proc["args"]
                    and _option(proc["args"], "--campaign-root") == str(self.cfg.root)):
                found.append(proc["pid"])
        return sorted(found)

    def _dispatcher_lock_held(self) -> bool:
        lock = self.cfg.root / "queue/dispatcher.lock"
        with lock.open("a+") as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
            fcntl.flock(handle, fcntl.LOCK_UN)
        return False

    def _dispatcher(self) -> dict[str, Any] | None:
        pids = self._dispatcher_pids()
        if len(pids) > 1:
            self.alerts.append("multiple campaign dispatchers seen; no new one started")
            return None
        if not pids:
            if self._dispatcher_lock_held():
                self.alerts.append("dispatcher lock held without visible owner; no new one started")
            return None
        proc = _process(pids[0])
        if (proc is None or proc["cwd"] != str(self.cfg.controller_release)
                or _option(proc["args"], "--batch-registry") !=
                   str(self.cfg.root / "queue/batches.json")
                or _option(proc["args"], "--max-workers") != str(MAX_WORKERS)
                or _option(proc["args"], "--ram-budget-bytes") != str(RAM_BUDGET)
                or _option(proc["args"], "--initial-reservation-bytes") !=
                   str(INITIAL_RESERVATION)
                or _option(proc["args"], "--host-free-floor-bytes") !=
                   str(HOST_FREE_FLOOR)
                or _option(proc["args"], "--min-free-disk-bytes") !=
                   str(DISK_FREE_FLOOR)):
            self.alerts.append("existing dispatcher identity/config differs; no new one started")
            return None
        return proc

    def _dispatcher_command(self) -> list[str]:
        root = self.cfg.root
        return [
            str(self.cfg.python), "-m", "research.hbf_campaign.queue",
            "--mode", "formal", "--campaign-root", str(root),
            "--batch-registry", str(root / "queue/batches.json"),
            "--max-workers", str(MAX_WORKERS),
            "--ram-budget-bytes", str(RAM_BUDGET),
            "--initial-reservation-bytes", str(INITIAL_RESERVATION),
            "--host-free-floor-bytes", str(HOST_FREE_FLOOR),
            "--min-free-disk-bytes", str(DISK_FREE_FLOOR),
            "--timeout-s", "86400", "--stale-progress-s", "900", "--poll-s", "15",
        ]

    def _spawn_dispatcher(self) -> None:
        if self._dispatcher_pids() or self._dispatcher_lock_held():
            return
        now = time.time()
        if now - self.last_dispatch_attempt_s < self.cfg.restart_backoff_s:
            return
        self.last_dispatch_attempt_s = now
        log = self.cfg.root / "logs" / f"autonomous_dispatcher_{int(now)}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        env.update({
            "PYTHONPATH": str(self.cfg.controller_release),
            "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1",
            "ARROW_NUM_THREADS": "1",
            "TMPDIR": str(self.cfg.root / "tmp"),
            "XDG_CACHE_HOME": str(self.cfg.root / "cache"),
        })
        try:
            with log.open("x", encoding="utf-8") as handle:
                child = subprocess.Popen(
                    self._dispatcher_command(), cwd=self.cfg.controller_release,
                    env=env, stdin=subprocess.DEVNULL, stdout=handle,
                    stderr=subprocess.STDOUT, start_new_session=True,
                )
        except OSError as exc:
            self.alerts.append(f"dispatcher control launch failed: {exc}")
            return
        self.alerts.append(f"dispatcher control launch PID {child.pid}; worker attempts unchanged")

    def _signal_dispatcher_on_stop(self) -> None:
        proc = self._dispatcher()
        if proc is None:
            return
        current = _process(proc["pid"])
        if current is None or current != proc:
            self.alerts.append("dispatcher changed before stop; no signal sent")
            return
        try:
            if hasattr(os, "pidfd_open") and hasattr(signal, "pidfd_send_signal"):
                fd = os.pidfd_open(proc["pid"])
                try:
                    if _process(proc["pid"]) != proc:
                        raise RuntimeError("dispatcher identity changed after pidfd open")
                    signal.pidfd_send_signal(fd, signal.SIGTERM)
                finally:
                    os.close(fd)
            else:
                if _process(proc["pid"]) != proc:
                    raise RuntimeError("dispatcher identity changed before signal")
                os.kill(proc["pid"], signal.SIGTERM)
            self.alerts.append("stopped dispatcher control only; no worker signal")
        except (OSError, RuntimeError) as exc:
            self.alerts.append(f"dispatcher stop needs attention: {exc}")

    def _db_states(self) -> tuple[dict[str, dict[str, int]], int, list[dict[str, Any]]]:
        db = sqlite3.connect(self.cfg.root / "queue/tasks.sqlite3")
        db.row_factory = sqlite3.Row
        states = {phase: {} for phase in PHASES}
        failures = []
        terminal = 0
        try:
            by_key = {
                row["run_key"]: row for row in db.execute(
                    "SELECT run_key,state,attempt,output_dir,reason FROM tasks_v2"
                )
            }
            for case in self.cases:
                row = by_key.get(case["run_key"])
                state = row["state"] if row is not None else "missing_registry_row"
                phase = case["phase"]
                bucket = states[phase]
                bucket[state] = bucket.get(state, 0) + 1
                if state not in {"pending", "running", "blocked", "deferred_for_exploration"}:
                    terminal += 1
                if state in {"failed", "incomplete_timeout", "blocked_resource",
                             "blocked", "superseded_unstarted",
                             "missing_registry_row", "workspace_infeasible",
                             "weight_infeasible", "unsupported_model_path",
                             "overloaded_with_backlog"}:
                    failures.append({
                        "case_id": case["case_id"], "state": state,
                        "reason": row["reason"] if row is not None else None,
                        "attempt": row["attempt"] if row is not None else None,
                        "output_dir": row["output_dir"] if row is not None else None,
                    })
        finally:
            db.close()
        return states, terminal, failures

    def _collect(self, *, now: float, terminal: int, inventory_matches: bool,
                 disk_free: int) -> None:
        elapsed = now - self.last_collector_epoch_s
        due = (self.last_collector_epoch_s == 0
               or elapsed >= self.cfg.collector_interval_s
               or (terminal != self.last_terminal_count and elapsed >= 300))
        if not due or not inventory_matches:
            return
        # This lightweight review produces the receipt needed for verified
        # archiving; the disk floor blocks scientific starts, not collection.
        command = [
            str(self.cfg.python), "-m",
            "research.hbf_campaign.autonomous_results",
            "--inventory", str(self.cfg.inventory_file),
            "--campaign-root", str(self.cfg.root),
            "--report-dir", str(self.cfg.collector_output_dir),
            "--once",
        ]
        env = os.environ.copy()
        env.update({
            "PYTHONPATH": str(self.cfg.collector_release),
            "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1",
            "ARROW_NUM_THREADS": "1",
            "TMPDIR": str(self.cfg.root / "tmp"),
            "XDG_CACHE_HOME": str(self.cfg.root / "cache"),
        })
        try:
            collector = subprocess.Popen(
                command, cwd=self.cfg.collector_release, env=env,
                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                stderr=subprocess.PIPE, text=True, start_new_session=True,
            )
        except OSError as exc:
            self.last_collector_epoch_s = now
            self.last_collector = {"epoch_s": time.time(), "state": "launch_failed"}
            self.alerts.append(f"collector launch failed: {exc}")
            return
        deadline = time.monotonic() + self.cfg.collector_timeout_s
        stdout = stderr = ""
        while True:
            try:
                stdout, stderr = collector.communicate(
                    timeout=min(5.0, max(0.1, deadline - time.monotonic()))
                )
                break
            except subprocess.TimeoutExpired:
                if self.stop_requested or time.monotonic() >= deadline:
                    # This targets only the collector process, never a case worker.
                    collector.terminate()
                    try:
                        stdout, stderr = collector.communicate(timeout=5)
                    except subprocess.TimeoutExpired:
                        collector.kill()
                        stdout, stderr = collector.communicate()
                    self.last_collector_epoch_s = now
                    state = "stopped_with_supervisor" if self.stop_requested else "timed_out"
                    self.last_collector = {"epoch_s": time.time(), "state": state}
                    if not self.stop_requested:
                        self.alerts.append("collector timed out; no case was restarted")
                    return
        self.last_collector = {
            "epoch_s": time.time(), "exit_code": collector.returncode,
            "stdout_tail": stdout[-1500:], "stderr_tail": stderr[-1500:],
        }
        self.last_collector_epoch_s = now
        if collector.returncode == 0:
            self.last_terminal_count = terminal
        else:
            self.alerts.append(f"collector exit {collector.returncode}; results kept for retry")

    def run_once(self, *, manage_dispatcher: bool = True,
                 collect: bool = True) -> dict[str, Any]:
        self.alerts = []
        now = time.time()
        try:
            disk_free = shutil.disk_usage(self.cfg.root).free
        except OSError as exc:
            disk_free = 0
            self.alerts.append(f"home disk availability unreadable: {exc}")
        if disk_free < DISK_FREE_FLOOR:
            self.alerts.append(
                "home disk below 20 GiB; new admissions blocked, keep workers and raw outputs; "
                "check local archive client and archived receipts"
            )
        heartbeat_path = self.cfg.root / "queue/dispatcher_status.json"
        heartbeat = _read(heartbeat_path) if heartbeat_path.exists() else {}
        heartbeat_age = now - heartbeat.get("updated_epoch_s", 0)
        if heartbeat_age > 120:
            self.alerts.append("dispatcher heartbeat stale; preserve workers and inspect control")
        inventory_matches = (
            heartbeat.get("batch_registry_sha256")
            == self.inventory.get("registry_sha256")
        )
        if not inventory_matches:
            self.alerts.append("frozen inventory differs from live registry; collector paused")
        admission_state = heartbeat.get("admission_control_state")
        if admission_state not in (None, "open"):
            self.alerts.append(
                f"new scientific starts paused: {admission_state}; existing workers continue"
            )
        states, terminal, failures = self._db_states()
        if failures:
            self.alerts.append(f"{len(failures)} failed/incomplete/blocked cases retained")
        live = self._dispatcher()
        total_pending = sum(bucket.get("pending", 0) for bucket in states.values())
        total_running = sum(bucket.get("running", 0) for bucket in states.values())
        if manage_dispatcher and live is None and (total_pending or total_running):
            if not self.alerts or all("failed/incomplete" in message for message in self.alerts):
                self._spawn_dispatcher()
            else:
                # A stale heartbeat is not permission to create a second leader.
                if (not self._dispatcher_pids() and not self._dispatcher_lock_held()
                        and inventory_matches):
                    self._spawn_dispatcher()
        if collect:
            self._collect(now=now, terminal=terminal,
                          inventory_matches=inventory_matches, disk_free=disk_free)
        result = {
            "schema_version": "hbf-autonomous-supervisor-status-v1",
            "updated_epoch_s": time.time(),
            "supervisor_pid": os.getpid(),
            "config_sha256": self.cfg.config_sha256,
            "inventory_file": str(self.cfg.inventory_file),
            "inventory_sha256": self.cfg.inventory_sha256,
            "registry_sha256": heartbeat.get("batch_registry_sha256"),
            "controller_release": str(self.cfg.controller_release),
            "dispatcher_pid": live["pid"] if live else None,
            "dispatcher_start_ticks": live["start_ticks"] if live else None,
            "phase_order": list(PHASES),
            "phase_states": states,
            "terminal_count": terminal,
            "failures": failures,
            "disk_free_bytes": disk_free,
            "disk_floor_bytes": DISK_FREE_FLOOR,
            "mem_available_bytes": heartbeat.get("mem_available_bytes"),
            "ram_budget_bytes": RAM_BUDGET,
            "committed_bytes_total": heartbeat.get("committed_bytes_total"),
            "stale_worker_alerts": heartbeat.get("stale_worker_alerts") or {},
            "admission_control_state": admission_state,
            "last_collector": self.last_collector,
            "alerts": list(self.alerts),
            "autonomous_review_label": "automated_independent_review",
        }
        _write(self.cfg.output_dir / "latest.json", result)
        self._write_markdown(result)
        return result

    def _write_markdown(self, status: dict[str, Any]) -> None:
        lines = [
            "# HBF campaign autonomous progress",
            "",
            f"Updated epoch: {status['updated_epoch_s']:.0f}",
            f"Dispatcher PID: {status['dispatcher_pid']}",
            "",
            "| Wave | Running | Pending | Completed/other |",
            "| --- | ---: | ---: | ---: |",
        ]
        for phase in PHASES:
            states = status["phase_states"][phase]
            lines.append(
                f"| {phase} | {states.get('running', 0)} | {states.get('pending', 0)} | "
                f"{128 - states.get('running', 0) - states.get('pending', 0)} |"
            )
        lines.extend([
            "",
            f"Home free: {status['disk_free_bytes']} B; floor {DISK_FREE_FLOOR} B.",
            f"Admission committed: {status['committed_bytes_total']} B; budget {RAM_BUDGET} B.",
            f"New-start control: {status['admission_control_state']}.",
            "",
            "Automated review receipts: campaign/autonomous/reviews/<run_key>.json.",
            "Local archive receipts: campaign/autonomous/archive_receipts/<run_key>.json.",
            "Full attempt data remains immutable until verified archive handling.",
            "",
            "Alerts:",
        ])
        lines.extend(f"- {alert}" for alert in status["alerts"])
        if not status["alerts"]:
            lines.append("- None")
        if status["stale_worker_alerts"]:
            lines.append(f"- Formal stale worker alerts: {len(status['stale_worker_alerts'])}")
        if status["failures"]:
            lines.extend(["", "Failed or incomplete cases:"])
            lines.extend(
                f"- {row['case_id']}: {row['state']}"
                for row in status["failures"][:20]
            )
            if len(status["failures"]) > 20:
                lines.append(f"- ... {len(status['failures']) - 20} more in latest.json")
        temp = self.cfg.output_dir / "progress.md.tmp"
        temp.write_text("\n".join(lines) + "\n", encoding="utf-8")
        os.replace(temp, self.cfg.output_dir / "progress.md")

    def run_forever(self) -> None:
        self._acquire_lock()
        def request_stop(_signum, _frame) -> None:
            self.stop_requested = True
        old_term = signal.signal(signal.SIGTERM, request_stop)
        old_int = signal.signal(signal.SIGINT, request_stop)
        try:
            while not self.stop_requested:
                self.run_once()
                if self.stop_requested:
                    break
                time.sleep(self.cfg.poll_s)
        finally:
            if self.stop_requested:
                self._signal_dispatcher_on_stop()
            signal.signal(signal.SIGTERM, old_term)
            signal.signal(signal.SIGINT, old_int)
            self._release_lock()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("run", "status", "once"))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--no-spawn", action="store_true")
    parser.add_argument("--no-collector", action="store_true")
    args = parser.parse_args()
    cfg = Config.load(args.config)
    if args.command == "status":
        path = cfg.output_dir / "latest.json"
        print(json.dumps(_read(path) if path.exists() else {
            "state": "not_started", "config_sha256": cfg.config_sha256,
        }, ensure_ascii=False))
        return
    supervisor = Supervisor(cfg)
    if args.command == "once":
        supervisor._acquire_lock()
        try:
            print(json.dumps(supervisor.run_once(
                manage_dispatcher=not args.no_spawn,
                collect=not args.no_collector,
            ), ensure_ascii=False))
        finally:
            supervisor._release_lock()
    else:
        supervisor.run_forever()


if __name__ == "__main__":
    main()
