"""Single-leader, resumable CPU dispatch queue for HBF campaign cases."""
from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import signal
import sqlite3
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .contracts.schema import SCHEMA_VERSION, validate_case, validate_manifest
from .run_case import _atomic_json, _git, _read, approval_errors
from .trace_plan import sha256_file

INITIAL_RESERVATION_BYTES = 8_000_000_000
RAM_BUDGET_BYTES = 192_000_000_000
HOST_FREE_FLOOR_BYTES = 48_000_000_000


def _mem_available_bytes() -> int:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024
    raise RuntimeError("MemAvailable missing from /proc/meminfo")


def _rss_bytes(pid: int) -> int:
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024
    except FileNotFoundError:
        pass
    return 0


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


@dataclass
class Active:
    case_id: str
    pid: int
    process: subprocess.Popen | None
    output: Path
    lease: Path
    reservation_bytes: int
    started_epoch_s: float
    termination_sent_epoch_s: float | None = None


class DispatchQueue:
    def __init__(self, *, mode: str, root: Path, repo: Path, max_workers: int = 20,
                 ram_budget_bytes: int = RAM_BUDGET_BYTES,
                 initial_reservation_bytes: int = INITIAL_RESERVATION_BYTES,
                 host_free_floor_bytes: int = HOST_FREE_FLOOR_BYTES,
                 manifest: Path | None = None, approval: Path | None = None,
                 pilot_config_dir: Path | None = None, timeout_s: float = 24 * 3600,
                 stale_progress_s: float = 900, poll_s: float = 15.0) -> None:
        if mode not in {"pilot", "formal"}:
            raise ValueError("queue mode must be pilot or formal")
        if max_workers < 1 or max_workers > (4 if mode == "pilot" else 24):
            raise ValueError("pilot <=4 workers; formal <=24 workers")
        if ram_budget_bytes <= 0 or initial_reservation_bytes <= 0:
            raise ValueError("RAM reservations must be positive")
        self.mode, self.root, self.repo = mode, root.resolve(strict=True), repo.resolve(strict=True)
        self.max_workers, self.ram_budget_bytes = max_workers, ram_budget_bytes
        self.initial_reservation_bytes = initial_reservation_bytes
        self.host_free_floor_bytes = host_free_floor_bytes
        self.timeout_s, self.stale_progress_s, self.poll_s = timeout_s, stale_progress_s, poll_s
        self.manifest_file, self.approval_file = manifest, approval
        self.manifest: dict[str, Any] | None = None
        self.manifest_file_sha256: str | None = None
        self.approval: dict[str, Any] | None = None
        self.case_by_id: dict[str, dict[str, Any]] = {}
        self.pilot_configs: dict[str, Path] = {}
        if mode == "formal":
            self._preflight_formal()
        else:
            self._preflight_pilot(pilot_config_dir)
        queue_dir = self.root / "queue"
        queue_dir.mkdir(parents=True, exist_ok=True)
        self.lock_handle = (queue_dir / "dispatcher.lock").open("a+")
        try:
            fcntl.flock(self.lock_handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            self.lock_handle.close()
            raise RuntimeError("another HBF campaign dispatcher holds the queue lease") from exc
        self.db = sqlite3.connect(queue_dir / "tasks.sqlite3")
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("""CREATE TABLE IF NOT EXISTS tasks (
            case_id TEXT PRIMARY KEY, mode TEXT NOT NULL, priority INTEGER NOT NULL,
            ordinal INTEGER NOT NULL, state TEXT NOT NULL, attempt INTEGER NOT NULL DEFAULT 0,
            pid INTEGER, output_dir TEXT, reason TEXT, peak_rss_bytes INTEGER,
            started_epoch_s REAL, finished_epoch_s REAL
        )""")
        self.db.commit()
        self.active: dict[str, Active] = {}
        self._populate()
        self._recover()

    def _preflight_formal(self) -> None:
        if self.manifest_file is None or self.approval_file is None:
            raise ValueError("formal queue requires manifest and manager approval")
        approvals = (self.root / "approvals").resolve(strict=True)
        if approvals not in self.approval_file.resolve(strict=True).parents:
            raise ValueError("formal approval must be manager-staged inside approvals/")
        self.manifest_file_sha256 = sha256_file(self.manifest_file)
        self.manifest = _read(self.manifest_file)
        errors = validate_manifest(self.manifest)
        if errors:
            raise ValueError("invalid manifest: " + "; ".join(errors[:10]))
        self.approval = _read(self.approval_file)
        allowed = self.approval.get("allowed_case_ids") or []
        if not allowed:
            raise ValueError("approval has no allowed cases")
        self.case_by_id = {case["case_id"]: case for case in self.manifest["cases"]}
        for cid in allowed:
            if cid not in self.case_by_id:
                raise ValueError(f"approved case {cid} absent from manifest")
            case = self.case_by_id[cid]
            problems = approval_errors(self.manifest, case, self.approval,
                                       self.manifest_file_sha256) + validate_case(case, formal=True)
            if problems:
                raise ValueError(f"approved case {cid} invalid: " + "; ".join(problems))
        commits = {self.case_by_id[cid]["code"]["commit"] for cid in allowed}
        if len(commits) != 1 or _git(self.repo, "rev-parse", "HEAD") not in commits:
            raise ValueError("formal release code commit differs from approval")
        if _git(self.repo, "status", "--porcelain"):
            raise ValueError("formal release checkout is dirty")

    def _preflight_pilot(self, config_dir: Path | None) -> None:
        if config_dir is None:
            raise ValueError("pilot queue requires pilot_config_dir")
        for path in sorted(config_dir.glob("*.json")):
            config = _read(path)
            if config.get("non_scientific") is not True or not (1 <= int(config.get("expected_requests", 0)) <= 2000):
                raise ValueError(f"invalid pilot config {path}")
            self.pilot_configs[path.stem] = path.resolve(strict=True)
        if not self.pilot_configs:
            raise ValueError("pilot config directory is empty")

    def _populate(self) -> None:
        if self.mode == "formal":
            allowed = set(self.approval["allowed_case_ids"])
            specs = [(case["case_id"], case["priority"], ordinal,
                      "pending" if case["case_id"] in allowed else "blocked")
                     for ordinal, case in enumerate(self.manifest["cases"])]
        else:
            specs = [(cid, 0, ordinal, "pending")
                     for ordinal, cid in enumerate(self.pilot_configs)]
        with self.db:
            for cid, priority, ordinal, state in specs:
                self.db.execute("""INSERT OR IGNORE INTO tasks
                    (case_id,mode,priority,ordinal,state) VALUES (?,?,?,?,?)""",
                                (cid, self.mode, priority, ordinal, state))
                # A later manager approval may admit a previously blocked case;
                # no successful/failed attempt is silently reset.
                if state == "pending":
                    self.db.execute("""UPDATE tasks SET state='pending' WHERE
                        case_id=? AND mode=? AND state='blocked'""", (cid, self.mode))

    def _recover(self) -> None:
        for cid, pid, output, started in self.db.execute(
            "SELECT case_id,pid,output_dir,started_epoch_s FROM tasks WHERE state='running' AND mode=?",
            (self.mode,)
        ):
            if pid and _alive(pid):
                self.active[cid] = Active(cid, pid, None, Path(output),
                                          self.root / "leases" / f"{cid}.json",
                                          self.initial_reservation_bytes, started or time.time())
            else:
                self._finish(cid, None, Path(output) if output else None,
                             default_reason="dispatcher recovered after worker exit")

    def _reservation(self, cid: str) -> int:
        model_id = self.case_by_id[cid]["model"]["id"] if self.mode == "formal" else cid
        samples = []
        for prior_cid, rss in self.db.execute(
            "SELECT case_id,peak_rss_bytes FROM tasks WHERE peak_rss_bytes IS NOT NULL AND mode=?",
            (self.mode,)
        ):
            prior_model = (self.case_by_id.get(prior_cid) or {}).get("model", {}).get("id")
            if prior_cid == cid or prior_model == model_id:
                samples.append(int(rss))
        if not samples:
            return self.initial_reservation_bytes
        samples.sort()
        p95 = samples[min(len(samples)-1, math.ceil(0.95 * len(samples))-1)]
        return max(self.initial_reservation_bytes, math.ceil(1.25 * p95))

    def _can_start(self, cid: str) -> tuple[bool, int]:
        reservation = self._reservation(cid)
        if reservation > self.ram_budget_bytes:
            raise ValueError(f"case {cid} reservation exceeds queue RAM budget")
        if len(self.active) >= self.max_workers:
            return False, reservation
        committed = sum(max(active.reservation_bytes, math.ceil(_rss_bytes(active.pid) * 1.25))
                        for active in self.active.values())
        if committed + reservation > self.ram_budget_bytes:
            return False, reservation
        if _mem_available_bytes() - reservation < self.host_free_floor_bytes:
            return False, reservation
        return True, reservation

    def _start(self, cid: str, reservation: int) -> None:
        row = self.db.execute("SELECT attempt FROM tasks WHERE case_id=?", (cid,)).fetchone()
        attempt = int(row[0]) + 1
        base = (self.root / "results" / cid if self.mode == "formal"
                else self.root / "tmp" / "pilots" / cid)
        base.mkdir(parents=True, exist_ok=True)
        output = base / f"attempt-{attempt:04d}"
        if output.exists():
            raise FileExistsError(f"attempt path already exists: {output}")
        lease_id = str(uuid.uuid4())
        lease = self.root / "leases" / f"{cid}.json"
        lease.parent.mkdir(parents=True, exist_ok=True)
        commit = (_git(self.repo, "rev-parse", "HEAD") if self.mode == "pilot"
                  else self.case_by_id[cid]["code"]["commit"])
        _atomic_json(lease, {"schema_version": "hbf-lease-v1", "status": "active",
                             "lease_id": lease_id, "case_id": cid, "code_commit": commit,
                             "manifest_file_sha256": self.manifest_file_sha256,
                             "expires_epoch_s": time.time() + max(600, self.poll_s * 10),
                             "dispatcher_pid": os.getpid()})
        command = [sys.executable, "-m", "research.hbf_campaign.run_case",
                   "--mode", self.mode, "--repo", str(self.repo),
                   "--output", str(output)]
        if self.mode == "formal":
            command += ["--manifest", str(self.manifest_file), "--case-id", cid,
                        "--approval", str(self.approval_file),
                        "--campaign-root", str(self.root), "--lease", str(lease)]
        else:
            command += ["--pilot-config", str(self.pilot_configs[cid])]
        env = os.environ.copy()
        for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                         "NUMEXPR_NUM_THREADS", "ARROW_NUM_THREADS"):
            env[variable] = "1"
        log_file = self.root / "logs" / f"{cid}-attempt-{attempt:04d}.launcher.log"
        log_file.parent.mkdir(parents=True, exist_ok=True)
        with log_file.open("w", encoding="utf-8") as log:
            process = subprocess.Popen(command, cwd=self.repo, env=env,
                                       stdout=log, stderr=subprocess.STDOUT,
                                       start_new_session=True)
        now = time.time()
        with self.db:
            self.db.execute("""UPDATE tasks SET state='running',attempt=?,pid=?,output_dir=?,
                reason=NULL,started_epoch_s=?,finished_epoch_s=NULL WHERE case_id=? AND state='pending'""",
                            (attempt, process.pid, str(output), now, cid))
        self.active[cid] = Active(cid, process.pid, process, output, lease, reservation, now)

    def _finish(self, cid: str, returncode: int | None, output: Path | None,
                default_reason: str | None = None) -> None:
        status_path = output / "status.json" if output else None
        if status_path and status_path.exists():
            status = _read(status_path)
            state = status.get("state", "failed")
            reason = status.get("reason")
            if state == "succeeded" and not status.get("session_check_valid"):
                state, reason = "failed", "session result check was not valid"
        else:
            state = "failed"
            reason = default_reason or f"worker exited without status, code={returncode}"
        runtime_path = output / "runtime.json" if output else None
        peak_rss = None
        if runtime_path and runtime_path.exists():
            peak_rss = _read(runtime_path).get("peak_rss_kib")
            peak_rss = int(peak_rss) * 1024 if peak_rss is not None else None
        with self.db:
            self.db.execute("""UPDATE tasks SET state=?,pid=NULL,reason=?,
                peak_rss_bytes=?,finished_epoch_s=? WHERE case_id=?""",
                            (state, reason, peak_rss, time.time(), cid))
        lease = self.root / "leases" / f"{cid}.json"
        if lease.exists():
            data = _read(lease)
            data.update({"status": "closed", "closed_epoch_s": time.time(),
                         "case_status": state})
            _atomic_json(lease, data)

    def _monitor(self) -> None:
        for cid, active in list(self.active.items()):
            process = active.process
            exited = (process.poll() is not None if process is not None else not _alive(active.pid))
            if exited:
                self._finish(cid, process.returncode if process is not None else None,
                             active.output)
                del self.active[cid]
                continue
            if active.lease.exists():
                lease = _read(active.lease)
                lease["expires_epoch_s"] = time.time() + max(600, self.poll_s * 10)
                _atomic_json(active.lease, lease)
            if time.time() - active.started_epoch_s <= self.timeout_s:
                continue
            progress = active.output / "progress.json"
            progress_age = time.time() - progress.stat().st_mtime if progress.exists() else time.time() - active.started_epoch_s
            if progress_age > self.stale_progress_s and active.termination_sent_epoch_s is None:
                os.kill(active.pid, signal.SIGTERM)
                active.termination_sent_epoch_s = time.time()
            elif (active.termination_sent_epoch_s is not None
                  and time.time() - active.termination_sent_epoch_s > 120):
                os.kill(active.pid, signal.SIGKILL)

    def _pending(self) -> list[str]:
        return [row[0] for row in self.db.execute(
            "SELECT case_id FROM tasks WHERE state='pending' AND mode=? ORDER BY priority,ordinal",
            (self.mode,)
        )]

    def _heartbeat(self) -> None:
        counts = {state: count for state, count in self.db.execute(
            "SELECT state,COUNT(*) FROM tasks WHERE mode=? GROUP BY state", (self.mode,)
        )}
        _atomic_json(self.root / "queue" / "dispatcher_status.json", {
            "mode": self.mode, "pid": os.getpid(), "updated_epoch_s": time.time(),
            "active_case_ids": list(self.active), "counts": counts,
            "max_workers": self.max_workers, "ram_budget_bytes": self.ram_budget_bytes,
            "host_free_floor_bytes": self.host_free_floor_bytes,
            "mem_available_bytes": _mem_available_bytes(),
            "rss_bytes_by_case": {cid: _rss_bytes(active.pid) for cid, active in self.active.items()},
        })

    def run(self) -> dict[str, int]:
        while True:
            self._monitor()
            pending = self._pending()
            for cid in pending:
                can_start, reservation = self._can_start(cid)
                if not can_start:
                    break
                self._start(cid, reservation)
            self._heartbeat()
            if not pending and not self.active:
                return {state: count for state, count in self.db.execute(
                    "SELECT state,COUNT(*) FROM tasks WHERE mode=? GROUP BY state", (self.mode,)
                )}
            time.sleep(self.poll_s)

    def close(self) -> None:
        self.db.close()
        fcntl.flock(self.lock_handle, fcntl.LOCK_UN)
        self.lock_handle.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("pilot", "formal"), required=True)
    parser.add_argument("--campaign-root", type=Path, required=True)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--approval", type=Path)
    parser.add_argument("--pilot-config-dir", type=Path)
    parser.add_argument("--max-workers", type=int, default=20)
    parser.add_argument("--ram-budget-bytes", type=int, default=RAM_BUDGET_BYTES)
    parser.add_argument("--initial-reservation-bytes", type=int, default=INITIAL_RESERVATION_BYTES)
    parser.add_argument("--host-free-floor-bytes", type=int, default=HOST_FREE_FLOOR_BYTES)
    parser.add_argument("--timeout-s", type=float, default=24 * 3600)
    parser.add_argument("--stale-progress-s", type=float, default=900)
    parser.add_argument("--poll-s", type=float, default=15)
    args = parser.parse_args()
    queue = DispatchQueue(mode=args.mode, root=args.campaign_root, repo=args.repo,
                          max_workers=args.max_workers, ram_budget_bytes=args.ram_budget_bytes,
                          initial_reservation_bytes=args.initial_reservation_bytes,
                          host_free_floor_bytes=args.host_free_floor_bytes,
                          manifest=args.manifest, approval=args.approval,
                          pilot_config_dir=args.pilot_config_dir,
                          timeout_s=args.timeout_s,
                          stale_progress_s=args.stale_progress_s, poll_s=args.poll_s)
    try:
        result = queue.run()
    finally:
        queue.close()
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
