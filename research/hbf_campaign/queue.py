"""Single-leader, resumable CPU dispatch queue for HBF campaign cases."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import signal
import shutil
import sqlite3
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .contracts.schema import TERMINAL_STATUSES, task_run_key, validate_case, validate_manifest
from .run_case import _atomic_json, _git, _read, approval_errors
from .prefix_formal import (PREFIX_ON_SCHEMA_VERSION, validate_prefix_on_case,
                            validate_prefix_on_external_evidence,
                            validate_prefix_on_manifest)
from .trace_plan import sha256_file

INITIAL_RESERVATION_BYTES = 8_000_000_000
RAM_BUDGET_BYTES = 192_000_000_000
HOST_FREE_FLOOR_BYTES = 48_000_000_000
MIN_FREE_DISK_BYTES = 20 * 1024**3
MATURE_AFTER_S = 900.0
PHASE_ORDER = {
    "b200_prefix_off_v1": 0,
    "h100_prefix_off_v1": 1,
    "h100_prefix_on_v1": 2,
    "b200_prefix_on_v1": 3,
}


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


def _process_identity(pid: int) -> tuple[int, int, str] | None:
    """Linux start tick + uid + argv identify one process beyond a reused PID."""
    try:
        proc = Path(f"/proc/{pid}")
        stat_tail = (proc / "stat").read_text().rsplit(")", 1)[1].strip().split()
        start_ticks = int(stat_tail[19])  # field 22, counting state as field 3
        uid = proc.stat().st_uid
        cmdline = (proc / "cmdline").read_bytes().replace(b"\x00", b" ").decode("utf-8", "replace")
        return start_ticks, uid, cmdline
    except (FileNotFoundError, PermissionError, ValueError, IndexError):
        return None


def _pidfd_for_identity(pid: int, start_ticks: int, uid: int) -> int | None:
    if not hasattr(os, "pidfd_open") or not hasattr(signal, "pidfd_send_signal"):
        return None
    try:
        fd = os.pidfd_open(pid)
    except OSError:
        return None
    current = _process_identity(pid)
    if current is None or current[:2] != (start_ticks, uid):
        os.close(fd)
        return None
    return fd


class AdmissionHeld(RuntimeError):
    """A pending run key became held before process launch."""


def _progress_evidence(output: Path) -> tuple[int, float | None, int]:
    """Saved worker high-water RSS and recent progress for reservation settling."""
    path = output / "progress.json"
    try:
        stat = path.stat()
        value = _read(path)
        peak_kib = value.get("peak_rss_kib")
        events = value.get("events")
        if (not isinstance(peak_kib, int) or peak_kib <= 0
                or not isinstance(events, int) or events <= 0):
            return 0, None, 0
        return peak_kib * 1024, stat.st_mtime, events
    except (OSError, ValueError, TypeError):
        return 0, None, 0


@dataclass
class Active:
    run_key: str
    case_id: str
    pid: int
    pid_start_ticks: int
    uid: int
    process: subprocess.Popen | None
    output: Path
    lease: Path
    reservation_bytes: int
    started_epoch_s: float
    pidfd: int | None = None
    termination_sent_epoch_s: float | None = None
    max_observed_rss_bytes: int = 0
    progress_mtime_s: float | None = None
    progress_events: int = 0


class DispatchQueue:
    def __init__(self, *, mode: str, root: Path, repo: Path | None = None, max_workers: int = 20,
                 ram_budget_bytes: int = RAM_BUDGET_BYTES,
                 initial_reservation_bytes: int = INITIAL_RESERVATION_BYTES,
                 host_free_floor_bytes: int = HOST_FREE_FLOOR_BYTES,
                 min_free_disk_bytes: int = MIN_FREE_DISK_BYTES,
                 manifest: Path | None = None, approval: Path | None = None,
                 batch_registry: Path | None = None,
                 pilot_config_dir: Path | None = None, timeout_s: float = 24 * 3600,
                 stale_progress_s: float = 900, poll_s: float = 15.0) -> None:
        if mode not in {"pilot", "formal"}:
            raise ValueError("queue mode must be pilot or formal")
        if max_workers < 1 or max_workers > (4 if mode == "pilot" else 50):
            raise ValueError("pilot <=4 workers; formal <=50 workers")
        if ram_budget_bytes <= 0 or initial_reservation_bytes <= 0:
            raise ValueError("RAM reservations must be positive")
        if min_free_disk_bytes < 0:
            raise ValueError("minimum free disk bytes must be non-negative")
        self.mode, self.root = mode, root.resolve(strict=True)
        self.repo = repo.resolve(strict=True) if repo is not None else None
        if mode == "formal" and (
            not self.root.is_relative_to(Path("/home/kyb"))
            or self.repo is not None and not self.repo.is_relative_to(Path("/home/kyb"))
        ):
            raise ValueError("formal campaign and code must reside under /home/kyb")
        self.max_workers, self.ram_budget_bytes = max_workers, ram_budget_bytes
        self.initial_reservation_bytes = initial_reservation_bytes
        self.host_free_floor_bytes = host_free_floor_bytes
        self.min_free_disk_bytes = min_free_disk_bytes
        self.timeout_s, self.stale_progress_s, self.poll_s = timeout_s, stale_progress_s, poll_s
        self.manifest_file, self.approval_file = manifest, approval
        self.manifest: dict[str, Any] | None = None
        self.manifest_file_sha256: str | None = None
        self.approval: dict[str, Any] | None = None
        self.case_by_id: dict[str, dict[str, Any]] = {}
        self.pilot_configs: dict[str, Path] = {}
        self.entries: dict[str, dict[str, Any]] = {}
        self.batch_registry = batch_registry.resolve(strict=True) if batch_registry is not None else None
        self.batch_registry_sha256: str | None = None
        self.batch_registry_failed_sha256: str | None = None
        self.batch_registry_error: str | None = None
        self.admission_hold_keys: set[str] = set()
        self.admission_holds_sha256: str | None = None
        self.admission_holds_error: str | None = None
        self.admission_control_state = "open"
        self.admission_control_sha256: str | None = None
        self.admission_control_error: str | None = None
        self.exploration_registry_sha256 = None
        self.exploration_registry_error = None
        self.formal_batches: list[dict[str, Any]] = []
        self._registered_descriptors: set[tuple[str, str, str]] = set()
        if mode == "formal":
            if self.batch_registry is not None:
                if self.batch_registry.parent != (self.root / "queue").resolve():
                    raise ValueError("batch registry must reside in the campaign queue directory")
                self._load_batch_registry()
            else:
                if self.repo is None:
                    raise ValueError("single formal queue requires repo")
                self._register_formal_batch(self.repo, manifest, approval)
        else:
            if self.repo is None or self.batch_registry is not None:
                raise ValueError("pilot queue requires one repo and no batch registry")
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
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("""CREATE TABLE IF NOT EXISTS tasks_v2 (
            run_key TEXT PRIMARY KEY, case_id TEXT NOT NULL, mode TEXT NOT NULL,
            manifest_file_sha256 TEXT, configuration_sha256 TEXT NOT NULL,
            code_commit TEXT NOT NULL, model_id TEXT,
            priority INTEGER NOT NULL, ordinal INTEGER NOT NULL,
            state TEXT NOT NULL, attempt INTEGER NOT NULL DEFAULT 0,
            pid INTEGER, pid_start_ticks INTEGER, uid INTEGER,
            output_dir TEXT, reason TEXT, peak_rss_bytes INTEGER,
            started_epoch_s REAL, finished_epoch_s REAL
        )""")
        self.db.commit()
        self.active: dict[str, Active] = {}
        self.stale_worker_alerts: dict[str, dict[str, Any]] = {}
        try:
            self._build_entries()
            self._load_exploration_registry()
            self._populate()
            self._recover()
        except Exception:
            self.close()
            raise

    def _register_formal_batch(self, repo: Path | None, manifest_file: Path | None,
                               approval_file: Path | None) -> None:
        if repo is None or manifest_file is None or approval_file is None:
            raise ValueError("formal batch requires repo, manifest and manager approval")
        repo = repo.resolve(strict=True)
        manifest_file = manifest_file.resolve(strict=True)
        approval_file = approval_file.resolve(strict=True)
        if not all(path.is_relative_to(Path("/home/kyb"))
                   for path in (repo, manifest_file, approval_file)):
            raise ValueError("formal batch files must reside under /home/kyb")
        descriptor = (str(repo), str(manifest_file), str(approval_file))
        if descriptor in self._registered_descriptors:
            return
        approvals = (self.root / "approvals").resolve(strict=True)
        if approvals not in approval_file.parents:
            raise ValueError("formal approval must be manager-staged inside approvals/")
        manifest_sha = sha256_file(manifest_file)
        manifest = _read(manifest_file)
        if (manifest.get("campaign_id") == "hbf_arch_v1"
                and manifest.get("phase") not in PHASE_ORDER):
            raise ValueError("unknown HBF campaign phase")
        is_prefix_on = manifest.get("schema_version") == PREFIX_ON_SCHEMA_VERSION
        errors = (validate_prefix_on_manifest(manifest) if is_prefix_on
                  else validate_manifest(manifest))
        if errors:
            raise ValueError("invalid manifest: " + "; ".join(errors[:10]))
        approval = _read(approval_file)
        allowed = approval.get("allowed_case_ids") or []
        if not allowed:
            raise ValueError("approval has no allowed cases")
        case_by_id = {case["case_id"]: case for case in manifest["cases"]}
        for cid in allowed:
            if cid not in case_by_id:
                raise ValueError(f"approved case {cid} absent from manifest")
            case = case_by_id[cid]
            problems = approval_errors(manifest, case, approval, manifest_sha)
            problems += (validate_prefix_on_case(case, formal=True) if is_prefix_on
                         else validate_case(case, formal=True))
            if is_prefix_on and cid not in manifest.get("formal_ready_case_ids", ()):
                problems.append("prefix-on case absent from formal-ready set")
            if is_prefix_on and not problems:
                problems += validate_prefix_on_external_evidence(
                    manifest, case, self.root
                )
            if problems:
                raise ValueError(f"approved case {cid} invalid: " + "; ".join(problems))
        commits = {case_by_id[cid]["code"]["commit"] for cid in allowed}
        if len(commits) != 1 or _git(repo, "rev-parse", "HEAD") not in commits:
            raise ValueError("formal release code commit differs from approval")
        if _git(repo, "status", "--porcelain"):
            raise ValueError("formal release checkout is dirty")
        batch = {"repo": repo, "manifest_file": manifest_file,
                 "approval_file": approval_file, "manifest_sha": manifest_sha,
                 "manifest": manifest, "approval": approval, "case_by_id": case_by_id,
                 "allowed": set(allowed), "order": len(self.formal_batches)}
        self.formal_batches.append(batch)
        self._registered_descriptors.add(descriptor)
        if self.manifest is None:
            # Keep these read-only aliases for single-batch clients and status.
            self.repo, self.manifest_file, self.approval_file = repo, manifest_file, approval_file
            self.manifest_file_sha256 = manifest_sha
            self.manifest, self.approval, self.case_by_id = manifest, approval, case_by_id

    def _load_batch_registry(self) -> None:
        registry = _read(self.batch_registry)
        if registry.get("schema_version") != "hbf-batch-registry-v1":
            raise ValueError("invalid batch registry schema")
        descriptors = registry.get("batches")
        if not isinstance(descriptors, list) or not descriptors:
            raise ValueError("batch registry must list at least one approved batch")
        for descriptor in descriptors:
            self._register_formal_batch(Path(descriptor["repo"]),
                                        Path(descriptor["manifest"]),
                                        Path(descriptor["approval"]))
        self.batch_registry_sha256 = sha256_file(self.batch_registry)

    def _refresh_batch_registry(self) -> None:
        if self.batch_registry is None:
            return
        current_sha = sha256_file(self.batch_registry)
        if current_sha in {self.batch_registry_sha256, self.batch_registry_failed_sha256}:
            return
        old_count = len(self.formal_batches)
        old_descriptors = self._registered_descriptors.copy()
        try:
            self._load_batch_registry()
        except Exception as exc:
            self.formal_batches = self.formal_batches[:old_count]
            self._registered_descriptors = old_descriptors
            self.batch_registry_failed_sha256 = current_sha
            self.batch_registry_error = f"{type(exc).__name__}: {exc}"
            _atomic_json(self.root / "queue" / "registry_error.json", {
                "batch_registry_sha256": current_sha, "reason": self.batch_registry_error,
                "updated_epoch_s": time.time(),
            })
            return
        self.batch_registry_failed_sha256 = None
        self.batch_registry_error = None
        self._build_entries()
        self._populate()

    def _load_exploration_registry(self) -> bool | None:
        if self.mode != "formal":
            return
        path = self.root / "queue/exploration_batches.json"
        if not path.exists():
            return
        digest = sha256_file(path)
        if digest == self.exploration_registry_sha256:
            return
        data = _read(path)
        if data.get("schema_version") != "hbf-exploration-registry-v1":
            raise ValueError("invalid exploration registry")
        entries = {}
        for ordinal, descriptor in enumerate(data["cases"]):
            config = Path(descriptor["config"])
            if not config.resolve().is_relative_to(self.root / "exploration"):
                raise ValueError("exploration config outside experiment namespace")
            if sha256_file(config) != descriptor["config_sha256"]:
                raise ValueError("exploration config hash differs")
            cfg = _read(config)
            from .exploration import validate_config
            repo = Path(descriptor["repo"])
            validate_config(cfg, repo)
            key = task_run_key("exploration", cfg["case_id"], descriptor["config_sha256"], cfg["code_commit"])
            entries[key] = {"case_id":cfg["case_id"], "priority":cfg.get("priority",0),
                "ordinal":ordinal,"batch_order":0,"phase_order":-1,"state":"pending",
                "model_id":cfg["model_id"],"manifest_sha":None,"config_sha":descriptor["config_sha256"],
                "commit":cfg["code_commit"],"repo":repo,"manifest_file":None,"approval_file":None,
                "mode":"exploration","pilot_config":config,"timeout_s":cfg["timeout_s"]}
        self.entries.update(entries)
        self.exploration_registry_sha256 = digest
        self.exploration_registry_error = None
        return True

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

    def _build_entries(self) -> None:
        if self.mode == "formal":
            for batch in self.formal_batches:
                for ordinal, case in enumerate(batch["manifest"]["cases"]):
                    cid, config_sha = case["case_id"], case["configuration_sha256"]
                    key = task_run_key("formal", cid, batch["manifest_sha"],
                                       config_sha, case["code"]["commit"])
                    allowed = cid in batch["allowed"]
                    if key in self.entries:
                        # A later manager approval may expand a fixed manifest's
                        # case set. Keep the original run identity and attempts.
                        if allowed:
                            self.entries[key]["state"] = "pending"
                            self.entries[key]["approval_file"] = batch["approval_file"]
                        continue
                    self.entries[key] = {
                        "case_id": cid, "priority": case["priority"],
                        "ordinal": ordinal, "batch_order": batch["order"],
                        "phase_order": PHASE_ORDER.get(batch["manifest"].get("phase"), 0),
                        "state": "pending" if allowed else "blocked",
                        "model_id": case["model"]["id"],
                        "manifest_sha": batch["manifest_sha"],
                        "config_sha": config_sha, "commit": case["code"]["commit"],
                        "repo": batch["repo"],
                        "manifest_file": batch["manifest_file"],
                        "approval_file": batch["approval_file"] if allowed else None,
                    }
        else:
            commit = _git(self.repo, "rev-parse", "HEAD")
            for ordinal, (cid, path) in enumerate(self.pilot_configs.items()):
                config_sha = sha256_file(path)
                key = task_run_key("pilot", cid, config_sha, commit)
                self.entries[key] = {"case_id": cid, "priority": 0, "ordinal": ordinal,
                                     "batch_order": 0, "phase_order": 0,
                                     "state": "pending", "model_id": cid,
                                     "manifest_sha": None, "config_sha": config_sha,
                                     "commit": commit, "repo": self.repo,
                                     "manifest_file": None, "approval_file": None}

    def _populate(self) -> None:
        with self.db:
            for key, spec in self.entries.items():
                self.db.execute("""INSERT OR IGNORE INTO tasks_v2
                    (run_key,case_id,mode,manifest_file_sha256,configuration_sha256,
                     code_commit,model_id,priority,ordinal,state)
                    VALUES (?,?,?,?,?,?,?,?,?,?)""",
                    (key, spec["case_id"], spec.get("mode", self.mode), spec["manifest_sha"],
                     spec["config_sha"], spec["commit"], spec["model_id"],
                     spec["priority"], spec["ordinal"], spec["state"]))
                if spec["state"] == "pending":
                    self.db.execute("UPDATE tasks_v2 SET state='pending' WHERE run_key=? AND state='blocked'",
                                    (key,))

    @staticmethod
    def _matches_task(row: sqlite3.Row) -> bool:
        identity = _process_identity(row["pid"]) if row["pid"] else None
        if identity is None or row["pid_start_ticks"] is None or row["uid"] is None:
            return False
        ticks, uid, command = identity
        return (ticks == row["pid_start_ticks"] and uid == row["uid"]
                and uid == os.getuid() and "research.hbf_campaign.run_case" in command
                and str(row["output_dir"]) in command
                and f"--mode {row['mode']}" in command)

    def _recover(self) -> None:
        rows = list(self.db.execute("SELECT * FROM tasks_v2 WHERE state='running'"))
        for row in rows:
            key = row["run_key"]
            if self._matches_task(row):
                if key not in self.entries:
                    raise RuntimeError("older manifest has a live worker; finish it before starting a new queue")
                output = Path(row["output_dir"])
                peak, progress_mtime, events = _progress_evidence(output)
                self.active[key] = Active(
                    key, row["case_id"], row["pid"], row["pid_start_ticks"],
                    row["uid"], None, output,
                    self.root / "leases" / f"{key}.json",
                    self.initial_reservation_bytes,
                    row["started_epoch_s"] or time.time(),
                    pidfd=_pidfd_for_identity(row["pid"], row["pid_start_ticks"], row["uid"]),
                    max_observed_rss_bytes=max(peak, _rss_bytes(row["pid"])),
                    progress_mtime_s=progress_mtime,
                    progress_events=events,
                )
            else:
                self._finish(key, None, default_reason="dead worker or process identity mismatch")

    def _reservation(self, key: str) -> int:
        model_id = self.entries[key]["model_id"]
        samples = sorted(int(row[0]) for row in self.db.execute(
            "SELECT peak_rss_bytes FROM tasks_v2 WHERE peak_rss_bytes IS NOT NULL AND model_id=? AND mode=?",
            (model_id, self.entries[key].get("mode", self.mode))))
        if not samples:
            return self.initial_reservation_bytes
        p95 = samples[min(len(samples)-1, math.ceil(0.95 * len(samples))-1)]
        return max(self.initial_reservation_bytes, math.ceil(1.25 * p95))

    def _active_commitment(self, active: Active, *, now: float | None = None) -> tuple[int, bool]:
        """Use saved peak+25% after a worker is mature and actively progressing."""
        now = time.time() if now is None else now
        observed_peak = max(active.max_observed_rss_bytes, _rss_bytes(active.pid))
        measured = math.ceil(1.25 * observed_peak)
        mature = (
            self.mode == "formal"
            and now - active.started_epoch_s >= MATURE_AFTER_S
            and active.progress_mtime_s is not None
            and 0 <= now - active.progress_mtime_s <= min(self.stale_progress_s, 900.0)
            and active.progress_events > 0
            and observed_peak > 0
        )
        return (measured if mature else max(active.reservation_bytes, measured),
                mature)

    def _can_start(self, key: str) -> tuple[bool, int]:
        reservation = self._reservation(key)
        if self.admission_control_state != "open":
            return False, reservation
        if len(self.active) >= self.max_workers:
            return False, reservation
        now = time.time()
        committed = sum(self._active_commitment(active, now=now)[0]
                        for active in self.active.values())
        if committed + reservation > self.ram_budget_bytes:
            return False, reservation
        if _mem_available_bytes() - reservation < self.host_free_floor_bytes:
            return False, reservation
        try:
            if shutil.disk_usage(self.root).free < self.min_free_disk_bytes:
                return False, reservation
        except OSError:
            return False, reservation
        return True, reservation

    def _start(self, key: str, reservation: int) -> None:
        try:
            held = self._load_admission_holds()
        except (OSError, ValueError, TypeError) as exc:
            raise AdmissionHeld(f"admission hold file invalid before launch: {exc}") from exc
        if key in held:
            raise AdmissionHeld(f"run key {key} has an admission hold")
        spec = self.entries[key]
        cid = spec["case_id"]
        row = self.db.execute("SELECT attempt FROM tasks_v2 WHERE run_key=?", (key,)).fetchone()
        attempt = int(row[0]) + 1
        base = (self.root / "exploration/results" / cid if spec.get("mode") == "exploration"
                else self.root / "results" / cid if self.mode == "formal"
                else self.root / "tmp" / "pilots" / cid) / key
        base.mkdir(parents=True, exist_ok=True)
        output = base / f"attempt-{attempt:04d}"
        if output.exists():
            raise FileExistsError(f"attempt path already exists: {output}")
        lease = self.root / "leases" / f"{key}.json"
        lease.parent.mkdir(parents=True, exist_ok=True)
        _atomic_json(lease, {"schema_version": "hbf-lease-v1", "status": "active",
                             "lease_id": str(uuid.uuid4()), "run_key": key,
                             "case_id": cid, "code_commit": spec["commit"],
                             "manifest_file_sha256": spec["manifest_sha"],
                             "configuration_sha256": spec["config_sha"],
                             "expires_epoch_s": time.time() + max(600, self.poll_s * 10),
                             "dispatcher_pid": os.getpid()})
        worker_mode = spec.get("mode", self.mode)
        command = [sys.executable, "-m", "research.hbf_campaign.run_case",
                   "--mode", worker_mode, "--repo", str(spec["repo"]),
                   "--output", str(output)]
        if worker_mode == "formal":
            command += ["--manifest", str(spec["manifest_file"]), "--case-id", cid,
                        "--approval", str(spec["approval_file"]),
                        "--campaign-root", str(self.root), "--lease", str(lease)]
        else:
            command += ["--case-id", cid, "--pilot-config", str(
                spec["pilot_config"] if worker_mode == "exploration" else self.pilot_configs[cid])]
        env = os.environ.copy()
        for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                         "NUMEXPR_NUM_THREADS", "ARROW_NUM_THREADS"):
            env[variable] = "1"
        for subdir in ("tmp", "cache", "cache/pip", "cache/matplotlib"):
            (self.root / subdir).mkdir(parents=True, exist_ok=True)
        env.update({"TMPDIR": str(self.root / "tmp"),
                    "XDG_CACHE_HOME": str(self.root / "cache"),
                    "PIP_CACHE_DIR": str(self.root / "cache" / "pip"),
                    "MPLCONFIGDIR": str(self.root / "cache" / "matplotlib"),
                    "PYTHONPATH": str(spec["repo"])})
        log_file = self.root / "logs" / f"{cid}-{key[:12]}-attempt-{attempt:04d}.launcher.log"
        log_file.parent.mkdir(parents=True, exist_ok=True)
        with log_file.open("w", encoding="utf-8") as log:
            process = subprocess.Popen(command, cwd=spec["repo"], env=env,
                                       stdout=log, stderr=subprocess.STDOUT,
                                       start_new_session=True)
        identity = _process_identity(process.pid)
        ticks, uid = (identity[0], identity[1]) if identity else (-1, os.getuid())
        now = time.time()
        with self.db:
            updated = self.db.execute("""UPDATE tasks_v2 SET state='running',attempt=?,pid=?,
                pid_start_ticks=?,uid=?,output_dir=?,reason=NULL,started_epoch_s=?,
                finished_epoch_s=NULL WHERE run_key=? AND state='pending'""",
                (attempt, process.pid, ticks, uid, str(output), now, key))
            if updated.rowcount != 1:
                raise RuntimeError("task was no longer pending at dispatch")
        self.active[key] = Active(key, cid, process.pid, ticks, uid, process,
                                  output, lease, reservation, now,
                                  pidfd=_pidfd_for_identity(process.pid, ticks, uid))

    def _signal_verified(self, active: Active, sig: signal.Signals,
                         row: sqlite3.Row) -> bool:
        if not self._matches_task(row):
            return False
        try:
            if active.pidfd is not None:
                signal.pidfd_send_signal(active.pidfd, sig)
            else:
                # Fallback on kernels without pidfd: recheck just before use.
                if not self._matches_task(row):
                    return False
                os.kill(active.pid, sig)
            return True
        except ProcessLookupError:
            return False

    def _finish(self, key: str, returncode: int | None,
                default_reason: str | None = None,
                forced_state: str | None = None) -> None:
        row = self.db.execute("SELECT * FROM tasks_v2 WHERE run_key=?", (key,)).fetchone()
        output = Path(row["output_dir"]) if row["output_dir"] else None
        status_path = output / "status.json" if output else None
        status = _read(status_path) if status_path and status_path.exists() else {}
        state = status.get("state")
        reason = status.get("reason")
        if state not in TERMINAL_STATUSES:
            state = forced_state or "failed"
            reason = default_reason or f"worker exited before a terminal status, code={returncode}"
            if status_path:
                status.update({"state": state, "reason": reason,
                               "queue_recovery": True, "finished_epoch_s": time.time()})
                output.mkdir(parents=True, exist_ok=True)
                _atomic_json(status_path, status)
        elif state == "succeeded" and (not status.get("session_check_valid") or returncode not in (None, 0)):
            state, reason = "failed", "success status conflicts with checker or process exit"
            status.update({"state": state, "reason": reason, "queue_recovery": True})
            _atomic_json(status_path, status)
        runtime_path = output / "runtime.json" if output else None
        peak_rss = None
        if runtime_path and runtime_path.exists():
            peak_kib = _read(runtime_path).get("peak_rss_kib")
            peak_rss = int(peak_kib) * 1024 if peak_kib is not None else None
        active = self.active.get(key)
        if peak_rss is None and active:
            peak_rss = active.max_observed_rss_bytes or None
        with self.db:
            self.db.execute("""UPDATE tasks_v2 SET state=?,pid=NULL,pid_start_ticks=NULL,
                uid=NULL,reason=?,peak_rss_bytes=?,finished_epoch_s=? WHERE run_key=?""",
                (state, reason, peak_rss, time.time(), key))
        lease = self.root / "leases" / f"{key}.json"
        if lease.exists():
            data = _read(lease)
            data.update({"status": "closed", "closed_epoch_s": time.time(),
                         "case_status": state, "case_reason": reason})
            _atomic_json(lease, data)

    def _monitor(self) -> None:
        self.stale_worker_alerts = {}
        for key, active in list(self.active.items()):
            process = active.process
            exited = (process.poll() is not None if process is not None else not _alive(active.pid))
            if exited:
                forced = "incomplete_timeout" if active.termination_sent_epoch_s else None
                self._finish(key, process.returncode if process is not None else None,
                             default_reason="worker ended after timeout signal" if forced else None,
                             forced_state=forced)
                if active.pidfd is not None:
                    os.close(active.pidfd)
                del self.active[key]
                continue
            row = self.db.execute("SELECT * FROM tasks_v2 WHERE run_key=?", (key,)).fetchone()
            if not self._matches_task(row):
                self._finish(key, None, default_reason="process identity changed; no signal sent",
                             forced_state="failed")
                if active.pidfd is not None:
                    os.close(active.pidfd)
                del self.active[key]
                continue
            peak, progress_mtime, events = _progress_evidence(active.output)
            active.max_observed_rss_bytes = max(
                active.max_observed_rss_bytes, _rss_bytes(active.pid), peak
            )
            active.progress_mtime_s = progress_mtime
            active.progress_events = events
            if active.lease.exists():
                lease = _read(active.lease)
                lease["expires_epoch_s"] = time.time() + max(600, self.poll_s * 10)
                _atomic_json(active.lease, lease)
            limit = self.entries[key].get("timeout_s", self.timeout_s)
            if time.time() - active.started_epoch_s <= limit:
                continue
            if row["mode"] == "exploration":
                if active.termination_sent_epoch_s is None:
                    if self._signal_verified(active, signal.SIGTERM, row):
                        active.termination_sent_epoch_s = time.time()
                elif time.time() - active.termination_sent_epoch_s > 120:
                    self._signal_verified(active, signal.SIGKILL, row)
                continue
            progress = active.output / "progress.json"
            progress_age = time.time() - progress.stat().st_mtime if progress.exists() else time.time() - active.started_epoch_s
            if self.mode == "formal":
                # Old workers do not refresh event progress while validating
                # large completed outputs. A stale file is not proof of a
                # stalled process: preserve formal work for manager diagnosis.
                if progress_age > self.stale_progress_s:
                    has_closed_events = (active.output / "event_counts.json").exists()
                    has_engine_result = (active.output / "engine" / "result_4.0.json").exists()
                    self.stale_worker_alerts[key] = {
                        "case_id": active.case_id, "pid": active.pid,
                        "worker_age_s": time.time() - active.started_epoch_s,
                        "progress_age_s": progress_age,
                        "stage_hint": ("output_validation" if has_closed_events and has_engine_result
                                       else "simulation_or_finalization"),
                        "action": "preserve_worker_manager_review_required",
                    }
                continue
            if progress_age > self.stale_progress_s and active.termination_sent_epoch_s is None:
                if self._signal_verified(active, signal.SIGTERM, row):
                    active.termination_sent_epoch_s = time.time()
            elif (active.termination_sent_epoch_s is not None
                  and time.time() - active.termination_sent_epoch_s > 120):
                self._signal_verified(active, signal.SIGKILL, row)

    def _load_admission_holds(self) -> set[str]:
        path = self.root / "queue" / "admission_holds.json"
        if not path.exists():
            self.admission_hold_keys = set()
            self.admission_holds_sha256 = None
            self.admission_holds_error = None
            return set()
        try:
            raw = path.read_bytes()
            payload = json.loads(raw)
            if not isinstance(payload, dict):
                raise ValueError("admission hold document must be an object")
            keys = payload.get("hold_run_keys")
            if payload.get("schema_version") != "hbf-admission-holds-v1":
                raise ValueError("wrong admission hold schema")
            if (not isinstance(keys, list) or len(keys) != len(set(keys))
                    or any(not isinstance(key, str) or len(key) != 64
                           or any(char not in "0123456789abcdef" for char in key)
                           for key in keys)):
                raise ValueError("admission holds require unique SHA256 run keys")
            self.admission_hold_keys = set(keys)
            self.admission_holds_sha256 = hashlib.sha256(raw).hexdigest()
            self.admission_holds_error = None
            return set(keys)
        except (OSError, ValueError, TypeError) as exc:
            self.admission_holds_error = f"{type(exc).__name__}: {exc}"
            raise

    def _pending(self) -> list[str]:
        keys = [row["run_key"] for row in self.db.execute(
            "SELECT run_key FROM tasks_v2 WHERE state='pending' AND (mode=? OR (mode='exploration' AND ?='formal'))",
            (self.mode, self.mode)) if row["run_key"] in self.entries]
        return sorted(keys, key=lambda key: (
            self.entries[key]["phase_order"],
            self.entries[key]["priority"], self.entries[key]["batch_order"],
            self.entries[key]["ordinal"]
        ))

    def _refresh_admission_control(self) -> None:
        """A small local file pauses only new starts, never existing workers."""
        path = self.root / "queue/admission_control.json"
        try:
            if path.exists():
                raw = path.read_bytes()
                data = json.loads(raw)
                if (data.get("schema_version") != "hbf-admission-control-v1"
                        or not isinstance(data.get("allow_new_starts"), bool)):
                    raise ValueError("invalid admission control document")
                self.admission_control_sha256 = hashlib.sha256(raw).hexdigest()
                allow = data["allow_new_starts"]
            else:
                self.admission_control_sha256 = None
                allow = True
            self.admission_control_state = (
                "open" if allow else "paused_by_operator"
            )
            self.admission_control_error = None
        except (OSError, ValueError, TypeError) as exc:
            self.admission_control_state = "invalid_file_new_starts_blocked"
            self.admission_control_error = f"{type(exc).__name__}: {exc}"

    def _dispatchable_pending(self) -> list[str]:
        self._refresh_admission_control()
        try:
            holds = self._load_admission_holds()
        except (OSError, ValueError, TypeError):
            # Fail closed for new admissions while continuing to monitor and
            # renew leases for already running workers.
            return []
        if self.admission_control_state != "open":
            return []
        pending = [key for key in self._pending() if key not in holds]
        if self.mode == "formal":
            # Finish the entire current wave, including its running checks,
            # before admitting the next. Existing workers are never interrupted.
            unfinished = [self.entries[row["run_key"]]["phase_order"]
                          for row in self.db.execute(
                              "SELECT run_key FROM tasks_v2 WHERE mode IN ('formal','exploration') "
                              "AND state IN ('pending','running','deferred_for_exploration')")
                          if row["run_key"] in self.entries]
            if unfinished:
                phase = min(unfinished)
                pending = [key for key in pending
                           if self.entries[key]["phase_order"] == phase]
        return pending

    def _counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for row in self.db.execute("SELECT run_key,state FROM tasks_v2"):
            if row["run_key"] in self.entries:
                counts[row["state"]] = counts.get(row["state"], 0) + 1
        return counts

    def _heartbeat(self) -> None:
        now = time.time()
        commitments = {
            key: self._active_commitment(active, now=now)
            for key, active in self.active.items()
        }
        try:
            disk_free = shutil.disk_usage(self.root).free
        except OSError:
            disk_free = None
        disk_blocked = disk_free is None or disk_free < self.min_free_disk_bytes
        _atomic_json(self.root / "queue" / "dispatcher_status.json", {
            "mode": self.mode, "pid": os.getpid(), "updated_epoch_s": time.time(),
            "manifest_file_sha256": self.manifest_file_sha256,
            "batch_manifest_file_sha256s": [batch["manifest_sha"] for batch in self.formal_batches],
            "batch_registry_sha256": self.batch_registry_sha256,
            "batch_registry_error": self.batch_registry_error,
            "exploration_registry_sha256": self.exploration_registry_sha256,
            "exploration_registry_error": self.exploration_registry_error,
            "admission_holds_sha256": self.admission_holds_sha256,
            "admission_holds_error": self.admission_holds_error,
            "admission_hold_run_keys": sorted(self.admission_hold_keys),
            "admission_control_state": self.admission_control_state,
            "admission_control_sha256": self.admission_control_sha256,
            "admission_control_error": self.admission_control_error,
            "active_run_keys": list(self.active), "counts": self._counts(),
            "max_workers": self.max_workers, "ram_budget_bytes": self.ram_budget_bytes,
            "initial_reservation_bytes": self.initial_reservation_bytes,
            "host_free_floor_bytes": self.host_free_floor_bytes,
            "mem_available_bytes": _mem_available_bytes(),
            "min_free_disk_bytes": self.min_free_disk_bytes,
            "home_disk_free_bytes": disk_free,
            "disk_admission": (
                "blocked_new_starts_preserve_workers_and_outputs"
                if disk_blocked else "open"
            ),
            "rss_bytes_by_run_key": {key: _rss_bytes(active.pid) for key, active in self.active.items()},
            "committed_bytes_by_run_key": {key: value[0] for key, value in commitments.items()},
            "committed_bytes_total": sum(value[0] for value in commitments.values()),
            "mature_worker_count": sum(value[1] for value in commitments.values()),
            "reservation_policy": "initial_reservation_then_saved_peak_RSS_plus_25pct_after_900s_recent_progress",
            "stale_worker_policy": "alert_only" if self.mode == "formal" else "terminate",
            "stale_worker_alerts": self.stale_worker_alerts,
        })

    def run(self) -> dict[str, int]:
        while True:
            self._monitor()
            self._refresh_batch_registry()
            try:
                if self._load_exploration_registry():
                    self._populate()
            except Exception as exc:
                self.exploration_registry_error = str(exc)
            pending = [] if self.exploration_registry_error else self._dispatchable_pending()
            for key in pending:
                reservation = self._reservation(key)
                if reservation > self.ram_budget_bytes:
                    with self.db:
                        self.db.execute("UPDATE tasks_v2 SET state='blocked_resource',reason=? WHERE run_key=?",
                                        ("reservation exceeds queue RAM budget", key))
                    continue
                can_start, reservation = self._can_start(key)
                if can_start:
                    try:
                        self._start(key, reservation)
                    except AdmissionHeld:
                        # A hold changed after pending selection. Keep monitoring
                        # existing workers and their leases; retry next poll.
                        continue
                # A high-RSS case waiting for space does not block a later
                # eligible case; priority still governs selection among fits.
            self._heartbeat()
            if not self._pending() and not self.active and not self.admission_holds_error:
                return self._counts()
            time.sleep(self.poll_s)

    def close(self) -> None:
        for active in self.active.values():
            if active.pidfd is not None:
                os.close(active.pidfd)
                active.pidfd = None
        self.db.close()
        fcntl.flock(self.lock_handle, fcntl.LOCK_UN)
        self.lock_handle.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("pilot", "formal"), required=True)
    parser.add_argument("--campaign-root", type=Path, required=True)
    parser.add_argument("--repo", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--approval", type=Path)
    parser.add_argument("--batch-registry", type=Path,
                        help="Append-only JSON list of approved immutable formal batches")
    parser.add_argument("--pilot-config-dir", type=Path)
    parser.add_argument("--max-workers", type=int, default=20)
    parser.add_argument("--ram-budget-bytes", type=int, default=RAM_BUDGET_BYTES)
    parser.add_argument("--initial-reservation-bytes", type=int, default=INITIAL_RESERVATION_BYTES)
    parser.add_argument("--host-free-floor-bytes", type=int, default=HOST_FREE_FLOOR_BYTES)
    parser.add_argument("--min-free-disk-bytes", type=int, default=MIN_FREE_DISK_BYTES)
    parser.add_argument("--timeout-s", type=float, default=24 * 3600)
    parser.add_argument("--stale-progress-s", type=float, default=900)
    parser.add_argument("--poll-s", type=float, default=15)
    args = parser.parse_args()
    queue = DispatchQueue(mode=args.mode, root=args.campaign_root, repo=args.repo,
                          max_workers=args.max_workers, ram_budget_bytes=args.ram_budget_bytes,
                          initial_reservation_bytes=args.initial_reservation_bytes,
                          host_free_floor_bytes=args.host_free_floor_bytes,
                          min_free_disk_bytes=args.min_free_disk_bytes,
                          manifest=args.manifest, approval=args.approval,
                          batch_registry=args.batch_registry,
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
