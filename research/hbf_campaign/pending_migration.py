"""Guarded two-stage migration of never-started approved campaign cases.

This module never signals a worker or dispatcher. It requires a manager-signed
exact plan for each stage. Run off before on; on plans bind the actual captured
mixed off inventories. No operation runs from proposal-only files.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import time
from pathlib import Path
from typing import Any

from .contracts.schema import task_run_key, validate_case, validate_manifest
from .prefix_formal import (PREFIX_ON_SCHEMA_VERSION, validate_prefix_on_case,
                            validate_prefix_on_external_evidence,
                            validate_prefix_on_manifest)
from .run_case import approval_errors

ROOT = Path("/home/kyb/HBFidea/campaigns/hbf_arch_v1")
PHASES = ("h100_prefix_off_v1", "h100_prefix_on_v1",
          "b200_prefix_off_v1", "b200_prefix_on_v1")
TERMINAL = {"succeeded", "unsupported_model_path", "weight_infeasible",
            "workspace_infeasible", "capacity_limited", "overloaded_with_backlog",
            "failed", "incomplete_timeout"}
DISK_FLOOR = 20 * 1024**3


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_new(path: Path, value: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    if temporary.exists():
        raise FileExistsError(temporary)
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _replace_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    if temporary.exists():
        raise FileExistsError(temporary)
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _db() -> sqlite3.Connection:
    db = sqlite3.connect(ROOT / "queue/tasks.sqlite3")
    db.row_factory = sqlite3.Row
    return db


def _identity(pid: int) -> tuple[int, int, list[str], str]:
    proc = Path(f"/proc/{pid}")
    fields = (proc / "stat").read_text().rsplit(")", 1)[1].strip().split()
    args = [part.decode("utf-8", "replace")
            for part in (proc / "cmdline").read_bytes().split(b"\0") if part]
    return int(fields[19]), proc.stat().st_uid, args, str((proc / "cwd").resolve())


def _option(args: list[str], name: str) -> str | None:
    try:
        return args[args.index(name) + 1]
    except (ValueError, IndexError):
        return None


class Migration:
    def __init__(self, *, plan_file: Path, approval_file: Path,
                 expected_approval_sha256: str) -> None:
        self.plan_file = Path(plan_file)
        self.approval_file = Path(approval_file)
        self.plan = _read(self.plan_file)
        self.approval = _read(self.approval_file)
        if (self.plan.get("schema_version") != "hbf-pending-migration-stage-v1"
                or self.plan.get("status") != "approved_for_execution"
                or self.plan.get("stage") not in {"off", "on"}
                or self.plan.get("campaign_root") != str(ROOT)
                or not self.plan.get("operation_id")):
            raise ValueError("migration plan is not exact approved execution input")
        if (expected_approval_sha256 == "MANAGER_TO_FILL"
                or _sha(self.approval_file) != expected_approval_sha256
                or self.approval.get("schema_version")
                   != "hbf-pending-migration-operation-approval-v1"
                or self.approval.get("status") != "approved"
                or self.approval.get("reviewer") != "manager"
                or self.approval.get("plan_sha256") != _sha(self.plan_file)
                or self.approval.get("operation_id") != self.plan["operation_id"]
                or self.approval.get("worker_signals_allowed") is not False):
            raise ValueError("exact manager operational approval differs")
        self.receipts = ROOT / "reports" / f"migration_{self.plan['operation_id']}"
        self.registry = ROOT / "queue/batches.json"
        self.hold = ROOT / "queue/admission_holds.json"
        self.status = ROOT / "queue/dispatcher_status.json"

    def _receipt(self, action: str, value: dict[str, Any]) -> None:
        _write_new(Path(str(self.receipts) + f"_{action}.json"), {
            "operation_id": self.plan["operation_id"],
            "stage": self.plan["stage"], "action": action,
            "captured_epoch_s": time.time(), **value,
            "worker_signal_sent": False,
        })

    def _require_receipt(self, action: str) -> dict[str, Any]:
        return _read(Path(str(self.receipts) + f"_{action}.json"))

    def _controller(self) -> dict[str, Any]:
        heartbeat = _read(self.status)
        pause_file = ROOT / "queue/admission_control.json"
        expected_pause = self.plan.get("expected_admission_control_sha256")
        if (not expected_pause or not pause_file.is_file()
                or _sha(pause_file) != expected_pause
                or heartbeat.get("admission_control_state") != "paused_by_operator"
                or heartbeat.get("admission_control_sha256") != expected_pause):
            raise RuntimeError("exact new-start pause missing during migration")
        pid = heartbeat.get("pid")
        if not isinstance(pid, int):
            raise RuntimeError("sole dispatcher PID absent")
        tick, uid, args, cwd = _identity(pid)
        expected = self.plan["controller"]
        if (pid != expected["pid"] or tick != expected["start_ticks"]
                or uid != expected["uid"] or uid != os.getuid()
                or cwd != expected["release"]
                or "research.hbf_campaign.queue" not in args
                or _option(args, "--campaign-root") != str(ROOT)
                or _option(args, "--batch-registry") != str(self.registry)
                or _option(args, "--max-workers") != "50"
                or _option(args, "--ram-budget-bytes") != "192000000000"
                or _option(args, "--host-free-floor-bytes") != "48000000000"
                or _option(args, "--min-free-disk-bytes") != str(DISK_FLOOR)
                or heartbeat.get("batch_registry_error")
                or heartbeat.get("admission_holds_error")
                or time.time() - heartbeat.get("updated_epoch_s", 0) > 90):
            raise RuntimeError("approved sole dispatcher identity/config differs")
        with (ROOT / "queue/dispatcher.lock").open("a+") as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                pass
            else:
                fcntl.flock(handle, fcntl.LOCK_UN)
                raise RuntimeError("dispatcher flock not held")
        return heartbeat

    def _resources(self) -> dict[str, int]:
        home = shutil.disk_usage(ROOT).free
        available = int(next(line.split()[1] for line in Path("/proc/meminfo").read_text().splitlines()
                             if line.startswith("MemAvailable:"))) * 1024
        if home < DISK_FLOOR or available < 48_000_000_000:
            raise RuntimeError("home disk/host available floor failed; no new action")
        return {"home_free_bytes": home, "mem_available_bytes": available}

    def _old_rows(self, *, require_pending: bool) -> list[dict[str, Any]]:
        db = _db()
        try:
            rows = []
            for item in self.plan["old_pending"]:
                row = db.execute("SELECT * FROM tasks_v2 WHERE run_key=?",
                                 (item["run_key"],)).fetchone()
                if row is None or row["case_id"] != item["case_id"]:
                    raise RuntimeError(f"old task missing: {item['case_id']}")
                if require_pending and (
                    row["state"] != "pending" or row["attempt"] != 0
                    or any(row[field] is not None for field in
                           ("pid", "pid_start_ticks", "uid", "output_dir"))
                ):
                    raise RuntimeError(f"old task started/changed: {item['case_id']}")
                rows.append(dict(row))
            return rows
        finally:
            db.close()

    def _started_unchanged(self) -> int:
        db = _db()
        try:
            for item in self.plan["started_untouched"]:
                row = db.execute("SELECT * FROM tasks_v2 WHERE run_key=?",
                                 (item["run_key"],)).fetchone()
                if (row is None or row["attempt"] != item["attempt"]
                        or row["output_dir"] != item["output_dir"]
                        or row["case_id"] != item["case_id"]
                        or row["state"] in {"pending", "superseded_unstarted", "blocked"}):
                    raise RuntimeError(f"started case identity changed: {item['case_id']}")
                if row["state"] == "running":
                    tick, uid, _, _ = _identity(row["pid"])
                    if (row["pid"] != item["pid"]
                            or tick != row["pid_start_ticks"]
                            or uid != row["uid"]):
                        raise RuntimeError(f"running worker replaced: {item['case_id']}")
                elif row["state"] in TERMINAL:
                    status_file = Path(row["output_dir"]) / "status.json"
                    lease_file = ROOT / "leases" / f"{item['run_key']}.json"
                    status, lease = _read(status_file), _read(lease_file)
                    if (status.get("state") != row["state"]
                            or lease.get("status") != "closed"):
                        raise RuntimeError(f"terminal case output/lease differs: {item['case_id']}")
                else:
                    raise RuntimeError(f"started case state unknown: {item['case_id']}")
            return len(self.plan["started_untouched"])
        finally:
            db.close()

    def _batch(self, batch: dict[str, Any]) -> tuple[dict[str, str], str]:
        repo = Path(batch["repo"]).resolve(strict=True)
        manifest_file = Path(batch["manifest"]).resolve(strict=True)
        approval_file = Path(batch["approval"]).resolve(strict=True)
        if (repo.parent != (ROOT / "releases").resolve()
                or manifest_file.parent != (ROOT / "queue/manifests").resolve()
                or approval_file.parent != (ROOT / "approvals").resolve()
                or _sha(manifest_file) != batch["manifest_sha256"]
                or _sha(approval_file) != batch["approval_sha256"]):
            raise ValueError("signed batch release/manifest/approval location or SHA differs")
        if (subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"],
                                    text=True).strip() != repo.name
                or subprocess.check_output(["git", "-C", str(repo), "status", "--porcelain"],
                                           text=True).strip()):
            raise ValueError("batch release not exact clean commit")
        manifest, approval = _read(manifest_file), _read(approval_file)
        is_on = manifest.get("schema_version") == PREFIX_ON_SCHEMA_VERSION
        errors = (validate_prefix_on_manifest(manifest) if is_on
                  else validate_manifest(manifest))
        if approval.get("status") != "approved" or approval.get("reviewer") != "manager":
            errors.append("manager science approval absent")
        selected = {case["case_id"]: case for case in manifest["cases"]
                    if case["case_id"] in set(approval.get("allowed_case_ids") or ())}
        if len(selected) != len(approval.get("allowed_case_ids") or ()):
            errors.append("approved case set missing/duplicated")
        keys = {}
        for cid, case in selected.items():
            issues = approval_errors(manifest, case, approval, _sha(manifest_file))
            issues += (validate_prefix_on_case(case, formal=True) if is_on
                       else validate_case(case, formal=True))
            if is_on and not issues:
                issues += validate_prefix_on_external_evidence(manifest, case, ROOT)
            errors.extend(f"{cid}: {issue}" for issue in issues)
            keys[cid] = task_run_key("formal", cid, _sha(manifest_file),
                                     case["configuration_sha256"],
                                     case["code"]["commit"])
        if errors:
            raise ValueError("approved batch invalid: " + "; ".join(errors[:8]))
        if keys != batch["run_keys"]:
            raise ValueError("manager plan new run keys differ")
        return {"repo": str(repo), "manifest": str(manifest_file),
                "approval": str(approval_file)}, _sha(manifest_file)

    def preflight(self) -> dict[str, Any]:
        heartbeat = self._controller()
        resources = self._resources()
        if (_sha(self.registry) != self.plan["expected_registry_sha256"]
                or _sha(self.hold) != self.plan["expected_hold_sha256"]):
            raise RuntimeError("registry or hold changed before stage")
        old = self._old_rows(require_pending=True)
        db = _db()
        try:
            for item in self.plan.get("companion_hold", []):
                row = db.execute("SELECT * FROM tasks_v2 WHERE run_key=?",
                                 (item["run_key"],)).fetchone()
                if (row is None or row["case_id"] != item["case_id"]
                        or row["state"] != "pending" or row["attempt"] != 0
                        or any(row[field] is not None for field in
                               ("pid", "pid_start_ticks", "uid", "output_dir"))):
                    raise RuntimeError(f"companion on case started/changed: {item['case_id']}")
        finally:
            db.close()
        started = self._started_unchanged()
        batches = [self._batch(item) for item in self.plan["new_batches"]]
        result = {
            "old_pending_count": len(old),
            "companion_hold_count": len(self.plan.get("companion_hold", [])),
            "started_untouched_count": started,
            "new_batch_count": len(batches),
            "new_run_key_count": sum(len(item["run_keys"]) for item in self.plan["new_batches"]),
            "registry_sha256": _sha(self.registry),
            "hold_sha256": _sha(self.hold),
            "admission_control_sha256":
                self.plan["expected_admission_control_sha256"],
            "dispatcher_pid": heartbeat["pid"], **resources,
        }
        return result

    def hold_pending(self) -> None:
        before = self.preflight()
        old_hold = _read(self.hold)
        if old_hold.get("schema_version") != "hbf-admission-holds-v1":
            raise RuntimeError("old hold schema differs")
        keys = set(old_hold["hold_run_keys"])
        keys.update(item["run_key"] for item in self.plan["old_pending"])
        keys.update(item["run_key"] for item in self.plan.get("companion_hold", []))
        keys.update(key for batch in self.plan["new_batches"]
                    for key in batch["run_keys"].values())
        new_hold = {"schema_version": "hbf-admission-holds-v1",
                    "hold_run_keys": sorted(keys),
                    "reason": f"approved never-started {self.plan['stage']} migration"}
        self._receipt("before_hold", {**before,
                      "old_hold_bytes_sha256": _sha(self.hold)})
        _replace_json(self.hold, new_hold)
        digest = _sha(self.hold)
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            status = _read(self.status)
            if status.get("admission_holds_sha256") == digest:
                self._receipt("hold", {"hold_sha256": digest,
                              "held_run_keys": sorted(keys)})
                return
            time.sleep(0.25)
        raise RuntimeError("dispatcher did not observe exact admission hold; leave it in place")

    def append_batches(self) -> None:
        held = self._require_receipt("hold")
        if _sha(self.hold) != held["hold_sha256"]:
            raise RuntimeError("hold changed before batch append")
        if _sha(self.registry) != self.plan["expected_registry_sha256"]:
            raise RuntimeError("registry changed before batch append")
        self._started_unchanged()
        descriptors = [self._batch(item)[0] for item in self.plan["new_batches"]]
        registry = _read(self.registry)
        if any(item in registry["batches"] for item in descriptors):
            raise RuntimeError("new descriptor already registered; no automatic retry")
        registry["batches"].extend(descriptors)
        _replace_json(self.registry, registry)
        new_sha = _sha(self.registry)
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            status = _read(self.status)
            if status.get("batch_registry_error"):
                raise RuntimeError("dispatcher rejected new batch; keep holds")
            if status.get("batch_registry_sha256") == new_sha:
                db = _db()
                try:
                    rows = {row["run_key"]: row for row in db.execute(
                        "SELECT run_key,state,attempt,pid,pid_start_ticks,uid,output_dir "
                        "FROM tasks_v2 WHERE mode='formal'"
                    )}
                finally:
                    db.close()
                expected = {key for batch in self.plan["new_batches"]
                            for key in batch["run_keys"].values()}
                if expected <= set(rows):
                    for key in expected:
                        row = rows[key]
                        if (row["state"] != "pending" or row["attempt"] != 0
                                or any(row[field] is not None for field in
                                       ("pid", "pid_start_ticks", "uid", "output_dir"))):
                            raise RuntimeError("new held task started before retirement")
                    self._receipt("append", {"registry_sha256_before":
                                  self.plan["expected_registry_sha256"],
                                  "registry_sha256_after": new_sha,
                                  "new_run_keys": sorted(expected)})
                    return
            time.sleep(0.5)
        raise RuntimeError("dispatcher did not load exact new cases; keep holds")

    def retire_old(self) -> None:
        appended = self._require_receipt("append")
        if _sha(self.registry) != appended["registry_sha256_after"]:
            raise RuntimeError("registry changed before old retirement")
        held = self._require_receipt("hold")
        if _sha(self.hold) != held["hold_sha256"]:
            raise RuntimeError("hold changed before old retirement")
        self._started_unchanged()
        db = _db()
        try:
            db.execute("BEGIN IMMEDIATE")
            for item in self.plan["old_pending"]:
                row = db.execute("SELECT * FROM tasks_v2 WHERE run_key=?",
                                 (item["run_key"],)).fetchone()
                if row is None or row["case_id"] != item["case_id"]:
                    raise RuntimeError(f"old pending row missing: {item['case_id']}")
                if (row["state"] != "pending" or row["attempt"] != 0
                        or any(row[field] is not None for field in
                               ("pid", "pid_start_ticks", "uid", "output_dir"))):
                    raise RuntimeError(f"old case started before retirement: {item['case_id']}")
                changed = db.execute(
                    "UPDATE tasks_v2 SET state='superseded_unstarted',reason=? WHERE run_key=?",
                    (f"manager-approved {self.plan['operation_id']}", item["run_key"]),
                )
                if changed.rowcount != 1:
                    raise RuntimeError("guarded retirement row count mismatch")
            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()
        self._receipt("retire", {"retired_old_run_keys":
                      sorted(item["run_key"] for item in self.plan["old_pending"]),
                      "retired_count": len(self.plan["old_pending"]),
                      "registry_sha256": _sha(self.registry)})

    def capture_off(self) -> None:
        if self.plan["stage"] != "off":
            raise ValueError("off selection capture only after off stage")
        self._require_receipt("retire")
        registry = _read(self.registry)
        db = _db()
        try:
            by_phase = {phase: {} for phase in
                        ("b200_prefix_off_v1", "h100_prefix_off_v1")}
            for batch_index, descriptor in enumerate(registry["batches"]):
                manifest_file = Path(descriptor["manifest"])
                approval_file = Path(descriptor["approval"])
                manifest, approval = _read(manifest_file), _read(approval_file)
                phase = manifest.get("phase")
                if phase not in by_phase:
                    continue
                manifest_sha = _sha(manifest_file)
                approval_sha = _sha(approval_file)
                source = {case["case_id"]: case for case in manifest["cases"]}
                for cid in approval["allowed_case_ids"]:
                    case = source[cid]
                    key = task_run_key("formal", cid, manifest_sha,
                                       case["configuration_sha256"],
                                       case["code"]["commit"])
                    row = db.execute("SELECT * FROM tasks_v2 WHERE run_key=?",
                                     (key,)).fetchone()
                    if row is None or row["state"] in {"blocked", "superseded_unstarted"}:
                        continue
                    if cid in by_phase[phase]:
                        raise RuntimeError(f"two live off identities for {cid}")
                    by_phase[phase][cid] = {
                        "case_id": cid, "model": case["model"]["id"],
                        "architecture": case["architecture"]["id"],
                        "trace": case["trace"]["id"],
                        "priority": case["priority"], "batch_index": batch_index,
                        "manifest_file": str(manifest_file),
                        "manifest_file_sha256": manifest_sha,
                        "approval_file": str(approval_file),
                        "approval_file_sha256": approval_sha,
                        "approval_id": approval["approval_id"],
                        "code_commit": case["code"]["commit"],
                        "configuration_sha256": case["configuration_sha256"],
                        "run_key": key, "task_state": row["state"],
                        "attempt": row["attempt"], "pid": row["pid"],
                        "output_dir": row["output_dir"],
                        "plan_sha256": case["trace"]["plan_sha256"],
                        "source_sha256": case["trace"]["source_sha256"],
                    }
            if any(len(items) != 128 for items in by_phase.values()):
                raise RuntimeError("mixed off inventory is not 128 per platform")
        finally:
            db.close()
        outputs = {}
        for phase, items in by_phase.items():
            platform = "B200" if phase.startswith("b200") else "H100"
            payload = {
                "schema_version": "hbf-current-approved-off-inventory-v1",
                "status": "identity_inventory_pending_manager_prefix_selection_review",
                "platform": platform, "captured_epoch_s": time.time(),
                "batch_registry_sha256": _sha(self.registry),
                "current_logical_case_count": 128,
                "current_cases": list(items.values()),
                "superseded_historical": [], "errors": [],
            }
            path = ROOT / "reports" / (
                f"migration_{self.plan['operation_id']}_{platform.lower()}_off_inventory.json"
            )
            _write_new(path, payload)
            outputs[platform] = {"file": str(path), "sha256": _sha(path)}
        self._receipt("capture", {"off_inventories": outputs,
                      "registry_sha256": _sha(self.registry)})

    def release_holds(self) -> None:
        self._require_receipt("retire")
        held = self._require_receipt("hold")
        if _sha(self.hold) != held["hold_sha256"]:
            raise RuntimeError("hold changed before release")
        if self.plan["stage"] == "off":
            self._require_receipt("capture")
        current = _read(self.hold)
        remove = {item["run_key"] for item in self.plan["old_pending"]}
        remove.update(key for batch in self.plan["new_batches"]
                      for key in batch["run_keys"].values())
        remaining = set(current["hold_run_keys"]) - remove
        if set(current["hold_run_keys"]) != set(held["held_run_keys"]):
            raise RuntimeError("held run-key set changed before release")
        _replace_json(self.hold, {"schema_version": "hbf-admission-holds-v1",
                                  "hold_run_keys": sorted(remaining),
                                  "reason": "remaining approved migration hold"})
        digest = _sha(self.hold)
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            status = _read(self.status)
            if status.get("admission_holds_sha256") == digest:
                self._receipt("release", {"hold_sha256_after": digest,
                              "remaining_hold_run_keys": sorted(remaining)})
                return
            time.sleep(0.25)
        raise RuntimeError("dispatcher did not observe hold release; do not retry blindly")


    def final_inventory(self) -> None:
        if self.plan["stage"] != "on":
            raise ValueError("final 512 inventory only follows on stage")
        self._require_receipt("release")
        registry_sha = _sha(self.registry)
        registry = _read(self.registry)
        db = _db()
        current: dict[tuple[str, str], dict[str, Any]] = {}
        history = []
        try:
            for descriptor in registry["batches"]:
                manifest_file = Path(descriptor["manifest"])
                approval_file = Path(descriptor["approval"])
                manifest, approval = _read(manifest_file), _read(approval_file)
                phase = manifest.get("phase")
                if phase not in PHASES:
                    raise RuntimeError(f"unknown phase {phase}")
                manifest_sha, approval_sha = _sha(manifest_file), _sha(approval_file)
                cases = {case["case_id"]: case for case in manifest["cases"]}
                for cid in approval["allowed_case_ids"]:
                    case = cases[cid]
                    code, config = case["code"]["commit"], case["configuration_sha256"]
                    key = task_run_key("formal", cid, manifest_sha, config, code)
                    row = db.execute("SELECT * FROM tasks_v2 WHERE run_key=?", (key,)).fetchone()
                    if row is None:
                        raise RuntimeError(f"approved case lacks queue row: {cid}")
                    model, arch, trace, serving = (
                        case[name] for name in ("model", "architecture", "trace", "serving")
                    )
                    item = {
                        "phase": phase, "case_id": cid, "run_key": key,
                        "model": model["id"], "architecture": arch["id"],
                        "trace": trace["id"], "priority": case["priority"],
                        "prefix_cache": serving["prefix_cache"],
                        "platform": arch["platform"],
                        "target_qps_node": serving["target_qps_node"],
                        "total_gpus": serving["total_gpus"],
                        "model_precision": model["precision"],
                        "tp": model["tp"], "dp": model["dp"], "pp": model["pp"],
                        "fabric_profile_sha256": case["fabric"]["profile_sha256"],
                        "plan_sha256": trace["plan_sha256"],
                        "source_sha256": trace["source_sha256"],
                        "manifest_file": str(manifest_file),
                        "manifest_sha256": manifest_sha,
                        "approval_file": str(approval_file),
                        "approval_sha256": approval_sha,
                        "code_commit": code, "configuration_sha256": config,
                        "state": row["state"], "attempt": row["attempt"],
                        "pid": row["pid"], "output_dir": row["output_dir"],
                        "expected_capacity_preflight":
                            case.get("expected_capacity_preflight") is not None,
                    }
                    if row["state"] in {"superseded_unstarted", "blocked"}:
                        history.append(item)
                        continue
                    identity = (phase, cid)
                    if identity in current:
                        raise RuntimeError(f"two current approved run keys for {phase}:{cid}")
                    current[identity] = item
            counts = {phase: sum(item["phase"] == phase for item in current.values())
                      for phase in PHASES}
            if len(current) != 512 or any(value != 128 for value in counts.values()):
                raise RuntimeError(f"final logical coverage incomplete: {counts}")
        finally:
            db.close()
        cases = [item for phase in PHASES for item in current.values()
                 if item["phase"] == phase]
        capacity = sorted(item["case_id"] for item in cases
                          if item["expected_capacity_preflight"])
        if capacity != ["h100-off-p3-m7-a0-tracea-q4",
                        "h100-on-p3-m7-a0-tracea-q4"]:
            raise RuntimeError("capacity outcome scope differs")
        result = {
            "schema_version": "hbf-campaign-512-registration-inventory-v1",
            "status": "all_512_registered_auto_dispatch_active",
            "captured_epoch_s": time.time(),
            "campaign_root": str(ROOT), "results_root": str(ROOT / "results"),
            "registry_file": str(self.registry), "registry_sha256": registry_sha,
            "batch_count": len(registry["batches"]),
            "phase_order": list(PHASES), "phase_case_counts": counts,
            "current_logical_case_count": 512,
            "capacity_declaration_case_ids": capacity,
            "historical_superseded_or_blocked_approved_count": len(history),
            "cases": cases, "historical_approved": history,
            "errors": [],
            "scope_note": "approved registration identities; automated reviews follow",
        }
        path = ROOT / "reports" / f"approved_512_inventory_{registry_sha}.json"
        _write_new(path, result)
        self._receipt("final", {"inventory_file": str(path),
                      "inventory_sha256": _sha(path), "case_count": 512,
                      "phase_case_counts": counts})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("preflight", "hold", "append",
                                        "retire", "capture-off", "release", "final"))
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--approval", type=Path, required=True)
    parser.add_argument("--approval-sha256", required=True)
    args = parser.parse_args()
    operation = Migration(plan_file=args.plan, approval_file=args.approval,
                          expected_approval_sha256=args.approval_sha256)
    try:
        if args.mode == "preflight":
            print(json.dumps(operation.preflight(), sort_keys=True))
        elif args.mode == "hold":
            operation.hold_pending()
        elif args.mode == "append":
            operation.append_batches()
        elif args.mode == "retire":
            operation.retire_old()
        elif args.mode == "capture-off":
            operation.capture_off()
        elif args.mode == "release":
            operation.release_holds()
        else:
            operation.final_inventory()
    except Exception as exc:
        if args.mode != "preflight":
            error_path = Path(str(operation.receipts) + f"_{args.mode}_error.json")
            if not error_path.exists():
                _write_new(error_path, {
                    "operation_id": operation.plan["operation_id"],
                    "stage": operation.plan["stage"], "mode": args.mode,
                    "failed_epoch_s": time.time(),
                    "error": f"{type(exc).__name__}: {exc}",
                    "action": "Preserve holds, registry, workers and outputs; inspect before any retry",
                    "worker_signal_sent": False,
                })
        raise
    if args.mode != "preflight":
        print(json.dumps({"operation_id": operation.plan["operation_id"],
                          "stage": operation.plan["stage"], "mode": args.mode,
                          "receipt_prefix": str(operation.receipts)}))


if __name__ == "__main__":
    main()
