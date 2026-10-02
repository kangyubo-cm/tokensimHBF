"""Automated second review and four-wave reports for the frozen 512-case inventory.

This module never dispatches work. It reads the approved inventory, queue and
completed attempts, then writes a separate machine-review receipt. Existing
session checks remain the first check; this review independently checks the
request table against manifest, event and engine totals and causal timestamps.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import io
import json
import math
import os
import sqlite3
from collections import Counter
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from .aggregate import _distribution
from .capacity_outcome import receipt_errors
from .contracts.schema import digest, task_run_key
from .prefix_pair import METRICS, _metrics
from .run_case import approval_errors
from .trace_plan import sha256_file

SCHEMA = "hbf-autonomous-results-v1"
REVIEWER_REVISION = "hbf-autonomous-reviewer-v2"
INVENTORY_SCHEMA = "hbf-campaign-512-registration-inventory-v1"
WAVES = (
    ("b200_prefix_off_v1", "B200 prefix off"),
    ("h100_prefix_off_v1", "H100 prefix off"),
    ("h100_prefix_on_v1", "H100 prefix on"),
    ("b200_prefix_on_v1", "B200 prefix on"),
)
STATES = ("waiting", "running", "validating", "review_passed",
          "capacity_limited", "failed")
REQUEST_COLUMNS = (
    "request_id", "status", "requested_input_tokens", "requested_output_tokens",
    "produced_output_tokens", "source_arrival_s", "arrival_s", "session_root_id",
    "first_scheduled_s",
    "first_token_s", "completion_s", "ttft_s", "tpot_s", "e2e_s",
)
SMALL_EVIDENCE = ("manifest.json", "status.json", "session_check.json",
                  "event_counts.json", "runtime.json", "engine/result_4.0.json",
                  "capacity_preflight.json")


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"JSON object required: {path}")
    return value


def _utc() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _atomic_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("wb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    _atomic_bytes(path, (json.dumps(value, indent=2, ensure_ascii=False,
                                   sort_keys=True, allow_nan=False) + "\n").encode("utf-8"))


def _finite_number(value: Any, *, nonnegative: bool = False) -> bool:
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value) and (not nonnegative or value >= 0))


def _near(left: Any, right: Any) -> bool:
    return (_finite_number(left) and _finite_number(right)
            and math.isclose(float(left), float(right), rel_tol=1e-9, abs_tol=1e-7))


def _file_signature(path: Path) -> list[int] | None:
    if not path.is_file():
        return None
    stat = path.stat()
    return [stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]


def _fingerprint(attempt: Path) -> dict[str, list[int] | None]:
    # Stat signatures make unchanged accepted results O(1) per file on later
    # passes. The source writer's immutable attempt directory is an invariant;
    # content is independently read on first review or when any file changes.
    return {name: _file_signature(attempt / name)
            for name in (*SMALL_EVIDENCE, "requests.parquet")}


def _inventory(inventory_file: Path, campaign_root: Path,
               expected_cells: int) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    inventory = _read(inventory_file)
    if (inventory.get("schema_version") != INVENTORY_SCHEMA
            or inventory.get("current_logical_case_count") != expected_cells
            or len(inventory.get("cases") or ()) != expected_cells
            or Path(inventory.get("campaign_root", "")).resolve() != campaign_root.resolve()
            or Path(inventory.get("results_root", "")).resolve()
               != (campaign_root / "results").resolve()):
        raise ValueError("frozen current inventory header/root/count differs")
    registry = Path(inventory.get("registry_file", ""))
    if registry.resolve() != (campaign_root / "queue" / "batches.json").resolve():
        raise ValueError("inventory registry is outside this campaign")
    if sha256_file(registry) != inventory.get("registry_sha256"):
        raise ValueError("inventory is stale relative to approved registry")
    rows = inventory["cases"]
    expected_per_wave = expected_cells // len(WAVES)
    if expected_cells % len(WAVES) or expected_per_wave < 1:
        raise ValueError("inventory needs four equally sized waves")
    count = Counter(row.get("phase") for row in rows)
    if (set(count) != {name for name, _ in WAVES}
            or any(count[name] != expected_per_wave for name, _ in WAVES)):
        raise ValueError("inventory does not contain four complete waves")
    if len({row.get("case_id") for row in rows}) != expected_cells or len({
            row.get("run_key") for row in rows}) != expected_cells:
        raise ValueError("current inventory has repeated case or run key")
    manifest_cache: dict[Path, tuple[str, dict[str, Any], dict[str, Any]]] = {}
    approval_cache: dict[Path, tuple[str, dict[str, Any]]] = {}
    selected: dict[str, dict[str, Any]] = {}
    for row in rows:
        manifest_file = Path(row.get("manifest_file", ""))
        approval_file = Path(row.get("approval_file", ""))
        if manifest_file.parent.resolve() != (campaign_root / "queue" / "manifests").resolve():
            raise ValueError(f"{row.get('case_id')}: manifest outside campaign")
        if approval_file.parent.resolve() != (campaign_root / "approvals").resolve():
            raise ValueError(f"{row.get('case_id')}: approval outside campaign")
        if manifest_file not in manifest_cache:
            sha = sha256_file(manifest_file)
            manifest = _read(manifest_file)
            by_id = {case["case_id"]: case for case in manifest.get("cases") or ()}
            if len(by_id) != len(manifest.get("cases") or ()):
                raise ValueError("manifest repeats case ID")
            manifest_cache[manifest_file] = (sha, manifest, by_id)
        manifest_sha, manifest, by_id = manifest_cache[manifest_file]
        if manifest_sha != row.get("manifest_sha256"):
            raise ValueError(f"{row.get('case_id')}: manifest SHA differs")
        case = by_id.get(row.get("case_id"))
        if case is None or manifest.get("phase") != row.get("phase"):
            raise ValueError(f"{row.get('case_id')}: manifest identity differs")
        if approval_file not in approval_cache:
            approval_cache[approval_file] = (sha256_file(approval_file), _read(approval_file))
        approval_sha, approval = approval_cache[approval_file]
        if (approval_sha != row.get("approval_sha256")
                or approval_errors(manifest, case, approval, manifest_sha)):
            raise ValueError(f"{row.get('case_id')}: unapproved or stale case")
        if manifest.get("formal_ready_case_ids") is not None and row["case_id"] not in manifest["formal_ready_case_ids"]:
            raise ValueError(f"{row['case_id']}: prefix case not formal-ready")
        code = case["code"]["commit"]
        config = case["configuration_sha256"]
        if config != digest({key: value for key, value in case.items()
                            if key != "configuration_sha256"}):
            raise ValueError(f"{row['case_id']}: configuration digest differs")
        expected_key = task_run_key("formal", row["case_id"], manifest_sha, config, code)
        model, arch, trace, serving = (case[key] for key in
                                       ("model", "architecture", "trace", "serving"))
        exact = {
            "run_key": expected_key, "configuration_sha256": config,
            "code_commit": code, "model": model["id"],
            "architecture": arch["id"], "platform": arch["platform"],
            "trace": trace["id"], "prefix_cache": serving["prefix_cache"],
            "priority": case["priority"],
            "target_qps_node": serving["target_qps_node"],
            "total_gpus": serving["total_gpus"], "tp": model["tp"],
            "dp": model["dp"], "pp": model["pp"],
            "plan_sha256": trace["plan_sha256"],
            "source_sha256": trace["source_sha256"],
            "fabric_profile_sha256": case["fabric"]["profile_sha256"],
            "expected_capacity_preflight": case.get("expected_capacity_preflight") is not None,
        }
        if any(row.get(key) != value for key, value in exact.items()):
            raise ValueError(f"{row['case_id']}: inventory/manifest field differs")
        if (serving["target_qps_node"] != 4 or serving["total_gpus"] != 8
                or (row["phase"].startswith("h100_") != (arch["platform"] == "H100"))
                or ("_prefix_on_" in row["phase"]) != bool(serving["prefix_cache"])):
            raise ValueError(f"{row['case_id']}: wave controls differ")
        selected[row["run_key"]] = {"inventory": row, "case": case,
                                    "manifest_sha": manifest_sha,
                                    "approval_sha": approval_sha,
                                    "approval_id": approval.get("approval_id")}
    capacity = {item["inventory"]["case_id"] for item in selected.values()
                if item["case"].get("expected_capacity_preflight") is not None}
    if capacity != set(inventory.get("capacity_declaration_case_ids") or ()):
        raise ValueError("capacity declarations differ from current inventory")
    return inventory, selected


def _queue_snapshot(campaign_root: Path) -> dict[str, dict[str, Any]]:
    database = campaign_root / "queue" / "tasks.sqlite3"
    if not database.is_file():
        raise FileNotFoundError(f"queue snapshot missing: {database}")
    connection = sqlite3.connect(f"file:{database}?mode=ro", uri=True, timeout=10)
    connection.row_factory = sqlite3.Row
    try:
        connection.execute("PRAGMA query_only=ON")
        rows = connection.execute(
            "SELECT run_key,case_id,mode,manifest_file_sha256,configuration_sha256,"
            "code_commit,state,attempt,output_dir,reason FROM tasks_v2"
        )
        return {row["run_key"]: dict(row) for row in rows}
    finally:
        connection.close()


def _plan_index(case: dict[str, Any], cache: dict[tuple[str, str], dict[int, tuple]]) -> dict[int, tuple]:
    trace = case["trace"]
    path = Path(trace["plan_file"])
    identity = (str(path), trace["plan_sha256"])
    if identity in cache:
        return cache[identity]
    checksum = hashlib.sha256()
    expected: dict[int, tuple] = {}
    with path.open("rb") as handle:
        for raw in handle:
            checksum.update(raw)
            if not raw.strip():
                continue
            item = json.loads(raw)
            rid = int(item["request_id"])
            if rid in expected:
                raise ValueError("approved plan repeats request ID")
            expected[rid] = (int(item["input_length"]), int(item["output_length"]),
                             float(item["timestamp"]), float(item["source_timestamp"]),
                             str(item["session_root_id"]))
    if checksum.hexdigest() != trace["plan_sha256"]:
        raise ValueError("approved plan content SHA differs")
    if len(expected) != trace["request_count"]:
        raise ValueError("approved plan request count differs")
    cache[identity] = expected
    return expected


def _request_metrics(path: Path, *, case: dict[str, Any],
                     plan: dict[int, tuple]) -> tuple[dict[str, Any], list[str]]:
    errors: list[str] = []
    def issue(message: str) -> None:
        if len(errors) < 50:
            errors.append(message)
    count = input_tokens = wanted_output = produced_output = 0
    seen: set[int] = set()
    values = {field: [] for field in ("ttft_s", "tpot_s", "e2e_s")}
    last_completion = 0.0
    parquet = pq.ParquetFile(path)
    for batch in parquet.iter_batches(batch_size=8192, columns=REQUEST_COLUMNS):
        for row in batch.to_pylist():
            count += 1
            rid = row["request_id"]
            if not isinstance(rid, int) or isinstance(rid, bool) or rid in seen:
                issue("request IDs repeat or are invalid")
            else:
                seen.add(rid)
            expected_row = plan.get(rid)
            if expected_row is None:
                issue(f"request {rid} absent from approved plan")
            asked_in, asked_out, produced = (row[key] for key in
                                             ("requested_input_tokens", "requested_output_tokens",
                                              "produced_output_tokens"))
            if (row["status"] != "succeeded"
                    or any(not isinstance(value, int) or isinstance(value, bool) or value < 0
                           for value in (asked_in, asked_out, produced))
                    or produced != asked_out):
                issue(f"request {rid} output/status differs")
                continue
            input_tokens += asked_in
            wanted_output += asked_out
            produced_output += produced
            if (expected_row is not None and
                    (asked_in != expected_row[0] or asked_out != expected_row[1]
                     or not _near(row["arrival_s"], expected_row[2])
                     or not _near(row["source_arrival_s"], expected_row[3])
                     or row["session_root_id"] != expected_row[4])):
                issue(f"request {rid} differs from approved plan")
            arrival, scheduled, first, completion = (row[key] for key in
                ("arrival_s", "first_scheduled_s", "first_token_s", "completion_s"))
            if (not all(_finite_number(value, nonnegative=True) for value in
                        (arrival, scheduled, first, completion))
                    or not arrival - 1e-9 <= scheduled <= first + 1e-9 <= completion + 1e-9):
                issue(f"request {rid} timestamps are not causal")
                continue
            last_completion = max(last_completion, completion)
            if not _near(row["ttft_s"], first - arrival):
                issue(f"request {rid} TTFT differs from timestamps")
            if not _near(row["e2e_s"], completion - arrival):
                issue(f"request {rid} E2E differs from timestamps")
            if asked_out == 1:
                if row["tpot_s"] is not None:
                    issue(f"request {rid} one-token TPOT must be null")
            elif asked_out > 1 and not _near(row["tpot_s"], (completion - first) / (asked_out - 1)):
                issue(f"request {rid} TPOT differs from timestamps")
            for field in values:
                value = row[field]
                if value is not None and _finite_number(value, nonnegative=True):
                    values[field].append(float(value))
    trace = case["trace"]
    if seen != set(plan):
        issue("request IDs differ from approved plan")
    if (count != trace["request_count"] or input_tokens != trace["input_tokens"]
            or wanted_output != trace["output_tokens"]
            or produced_output != trace["output_tokens"]):
        issue("request count/input/output totals differ from approved trace")
    metrics = {"completed_requests": count, "input_tokens": input_tokens,
               "output_tokens": produced_output, "last_completion_s": last_completion,
               **{field: _distribution(items) for field, items in values.items()}}
    return metrics, errors[:50]


def _review_success(attempt: Path, selected: dict[str, Any],
                    plan_cache: dict[tuple[str, str], dict[int, tuple]]) -> tuple[dict[str, Any] | None, list[str]]:
    case = selected["case"]
    errors: list[str] = []
    try:
        status = _read(attempt / "status.json")
        check = _read(attempt / "session_check.json")
        events = _read(attempt / "event_counts.json")
        runtime = _read(attempt / "runtime.json")
        engine = _read(attempt / "engine" / "result_4.0.json")
        attempt_manifest = _read(attempt / "manifest.json")
    except (OSError, ValueError) as exc:
        return None, [f"missing/invalid success metadata: {type(exc).__name__}: {exc}"]
    identity = attempt_manifest.get("identity") or {}
    expected_identity = {
        "manifest_file_sha256": selected["manifest_sha"],
        "approval_file_sha256": selected["approval_sha"],
    }
    if (attempt_manifest.get("mode") != "formal" or attempt_manifest.get("case") != case
            or identity.get("case") != case
            or any(identity.get(key) != value for key, value in expected_identity.items())
            or ("approval_id" in identity
                and identity["approval_id"] != selected["approval_id"])
            or ("code_commit" in identity
                and identity["code_commit"] != case["code"]["commit"])
            or status.get("mode") != "formal" or status.get("case_id") != case["case_id"]
            or status.get("identity") != {key: value for key, value in identity.items()
                                           if key != "case"}):
        errors.append("attempt manifest/status identity differs from approved case")
    if (status.get("state") != "succeeded" or status.get("session_check_valid") is not True
            or check.get("valid") is not True or check.get("error_count") != 0
            or check.get("terminal_status") != "succeeded"
            or events.get("terminal_status") != "succeeded"
            or runtime.get("session_check_valid") is not True):
        errors.append("success status/check/event/runtime conflict")
    expected = case["trace"]["request_count"]
    for label, actual in (
        ("check.planned_requests", check.get("planned_requests")),
        ("check.arrived_requests", check.get("arrived_requests")),
        ("check.final_requests", check.get("final_requests")),
        ("check.succeeded_requests", check.get("succeeded_requests")),
        ("events.expected_requests", events.get("expected_requests")),
        ("events.observed_arrivals", events.get("observed_arrivals")),
        ("events.final_records", events.get("final_records")),
        ("engine.request_count", engine.get("request_count")),
    ):
        if actual != expected:
            errors.append(f"{label} differs from approved request count")
    if (check.get("unreached_requests") != 0 or events.get("not_arrived") != 0
            or (events.get("final_status_counts") or {}).get("succeeded") != expected
            or engine.get("notdone") != []):
        errors.append("successful case has missing or non-successful requests")
    counts = events.get("event_counts") or {}
    if (counts.get("request_arrival") != expected
            or counts.get("request_final") != expected
            or counts.get("step") != check.get("step_count")
            or any(not isinstance(value, int) or isinstance(value, bool) or value < 0
                   for value in counts.values())
            or not isinstance(events.get("last_sequence"), int)
            or events["last_sequence"] < sum(
                value for value in counts.values() if isinstance(value, int))):
        errors.append("event type/step/sequence counts conflict")
    if runtime.get("event_counts") != events:
        errors.append("runtime event counts differ from writer receipt")
    expected_engine_file = (attempt / "engine" / "result_4.0.json").resolve()
    for label, value in (("status.engine_result_file", status.get("engine_result_file")),
                         ("runtime.engine_result_file", runtime.get("engine_result_file"))):
        if value is not None and Path(value).resolve() != expected_engine_file:
            errors.append(f"{label} points outside this attempt")
    config = engine.get("simulation_config") or {}
    expected_config = {
        "model_config_path": case["runtime"]["model_psla_file"],
        "cluster_path": case["runtime"]["cluster_file"],
        "request_count": expected,
        "max_num_batched_tokens": case["serving"]["max_step_tokens"],
        "prefix_cache_setting": "on" if case["serving"]["prefix_cache"] else "off",
        "memory_system_profile": case["runtime"]["memory_system_profile_file"],
    }
    if any(config.get(key) != value for key, value in expected_config.items()):
        errors.append("engine effective model/cluster/plan/prefix identity differs")
    parallel = config.get("parallel_config") or {}
    if any(parallel.get(key) != case["model"][expected_key] for key, expected_key in
           (("tensor_parallel_size", "tp"), ("data_parallel_size", "dp"),
            ("pipeline_parallel_size", "pp"))):
        errors.append("engine parallel mapping differs")
    request_file = attempt / "requests.parquet"
    if not request_file.is_file():
        return None, errors + ["requests.parquet missing"]
    try:
        plan = _plan_index(case, plan_cache)
        metrics, request_errors = _request_metrics(request_file, case=case, plan=plan)
        errors.extend(request_errors)
    except (OSError, ValueError, KeyError) as exc:
        return None, errors + [f"request projection invalid: {type(exc).__name__}: {exc}"]
    for label, actual, wanted in (
        ("check.arrived_input_tokens", check.get("arrived_input_tokens"), metrics["input_tokens"]),
        ("check.arrived_output_tokens", check.get("arrived_output_tokens"), metrics["output_tokens"]),
        ("check.produced_output_tokens", check.get("produced_output_tokens"), metrics["output_tokens"]),
        ("check.visible_output_tokens_total", check.get("visible_output_tokens_total"), metrics["output_tokens"]),
        ("events.arrived_input_tokens", events.get("arrived_input_tokens"), metrics["input_tokens"]),
        ("events.arrived_output_tokens", events.get("arrived_output_tokens"), metrics["output_tokens"]),
        ("events.completed_output_tokens", events.get("completed_output_tokens"), metrics["output_tokens"]),
    ):
        if actual != wanted:
            errors.append(f"{label} differs from request table")
    lengths = (("prefill_lens", metrics["input_tokens"]),
               ("decode_lens", metrics["output_tokens"]))
    for label, wanted in lengths:
        value = engine.get(label)
        if (not isinstance(value, list) or len(value) != expected
                or any(not isinstance(item, int) or isinstance(item, bool) or item < 0
                       for item in value)
                or sum(value) != wanted):
            errors.append(f"engine {label} differs from request table")
    duration = engine.get("duration")
    if (not _finite_number(duration, nonnegative=True)
            or duration + 1e-7 < metrics["last_completion_s"]):
        errors.append("engine duration precedes request completion")
    if errors:
        return None, errors[:50]
    window = float(case["trace"]["arrival_window_s"])
    visible = check.get("visible_output_tokens_within_arrival_window")
    if not isinstance(visible, int) or not 0 <= visible <= metrics["output_tokens"]:
        return None, ["visible output window count invalid"]
    overall = max(window, duration, float(check.get("last_visible_output_s") or 0))
    metrics.update({
        "arrival_window_s": window, "simulated_duration_s": duration,
        "output_tokens_per_arrival_window_s": visible / window,
        "output_tokens_per_overall_s": metrics["output_tokens"] / overall,
        "input_tokens_per_overall_s": metrics["input_tokens"] / overall,
        "energy": engine.get("energy"),
        "prefix_cache_hit_rate": engine.get("prefix_cache_hit_rate"),
    })
    return metrics, []


def _review_capacity(attempt: Path, selected: dict[str, Any]) -> list[str]:
    case = selected["case"]
    if case.get("expected_capacity_preflight") is None:
        return ["capacity terminal without approved declaration"]
    try:
        status = _read(attempt / "status.json")
        check = _read(attempt / "session_check.json")
        events = _read(attempt / "event_counts.json")
        attempt_manifest = _read(attempt / "manifest.json")
    except (OSError, ValueError) as exc:
        return [f"missing/invalid capacity metadata: {type(exc).__name__}: {exc}"]
    errors = []
    identity = attempt_manifest.get("identity") or {}
    if (attempt_manifest.get("mode") != "formal" or attempt_manifest.get("case") != case
            or identity.get("case") != case
            or identity.get("manifest_file_sha256")
               != selected["manifest_sha"]
            or identity.get("approval_file_sha256")
               != selected["approval_sha"]
            or ("approval_id" in identity
                and identity["approval_id"] != selected["approval_id"])
            or ("code_commit" in identity
                and identity["code_commit"] != case["code"]["commit"])
            or status.get("mode") != "formal" or status.get("case_id") != case["case_id"]
            or status.get("identity") != {key: value for key, value in identity.items()
                                           if key != "case"}
            or status.get("state") != "capacity_limited"
            or status.get("session_check_valid") is not True
            or check.get("valid") is not True or check.get("terminal_status") != "capacity_limited"
            or events.get("terminal_status") != "capacity_limited"):
        errors.append("capacity attempt identity/status/check conflict")
    expected = case["trace"]["request_count"]
    if (check.get("planned_requests") != expected
            or check.get("arrived_requests") != 0
            or check.get("final_requests") != 0
            or check.get("unreached_requests") != expected
            or any(check.get(key) != 0 for key in
                   ("arrived_input_tokens", "arrived_output_tokens", "produced_output_tokens",
                    "step_count", "visible_output_tokens_total"))
            or events.get("expected_requests") != expected
            or events.get("observed_arrivals") != 0
            or events.get("final_records") != 0
            or events.get("completed_output_tokens") != 0
            or (attempt / "engine" / "result_4.0.json").exists()):
        errors.append("capacity result contains execution or performance data")
    try:
        errors.extend(receipt_errors(case, Path(case["trace"]["plan_file"]), attempt))
    except (OSError, ValueError, KeyError) as exc:
        errors.append(f"capacity receipt verification failed: {type(exc).__name__}: {exc}")
    return errors[:50]


def _review_receipt(*, selected: dict[str, Any], attempt: Path,
                    terminal: str, review_root: Path,
                    plan_cache: dict[tuple[str, str], dict[int, tuple]]) -> dict[str, Any]:
    row, case = selected["inventory"], selected["case"]
    path = review_root / "reviews" / f"{row['run_key']}.json"
    fingerprint = _fingerprint(attempt)
    identity = {"case_id": row["case_id"], "run_key": row["run_key"],
                "configuration_sha256": row["configuration_sha256"],
                "code_commit": row["code_commit"],
                "manifest_sha256": row["manifest_sha256"]}
    if path.is_file():
        old = _read(path)
        if (all(old.get(key) == value for key, value in identity.items())
                and old.get("attempt_path") == str(attempt)
                and old.get("queue_terminal_state") == terminal
                and old.get("fingerprint") == fingerprint
                and old.get("reviewer") == "automated"
                and old.get("reviewer_revision") == REVIEWER_REVISION
                and old.get("review_scope") == "automated_independent_review"):
            return old
    metrics: dict[str, Any] | None = None
    if terminal == "succeeded":
        if case.get("expected_capacity_preflight") is not None:
            errors = ["declared capacity case cannot become a performance success"]
        else:
            metrics, errors = _review_success(attempt, selected, plan_cache)
        state = "accepted" if not errors else "rejected"
    elif terminal == "capacity_limited":
        errors = _review_capacity(attempt, selected)
        state = "capacity_limited" if not errors else "rejected"
    else:
        errors = [f"terminal state {terminal} is not a successful full result"]
        state = "rejected"
    receipt = {"schema_version": SCHEMA, "reviewer": "automated",
               "reviewer_revision": REVIEWER_REVISION,
               "review_scope": "automated_independent_review",
               "reviewed_utc": _utc(), **identity,
               "attempt_path": str(attempt), "queue_terminal_state": terminal,
               "state": state, "fingerprint": fingerprint,
               "metrics": metrics if state == "accepted" else None,
               "errors": errors,
               "science_scope": "simulation_output_only_no_real_hardware_accuracy_claim"}
    _atomic_json(path, receipt)
    return receipt


def _current_row(*, selected: dict[str, Any], queue: dict[str, Any] | None,
                 campaign_root: Path, review_root: Path,
                 plan_cache: dict[tuple[str, str], dict[int, tuple]]) -> dict[str, Any]:
    inventory = selected["inventory"]
    row = {key: inventory[key] for key in
           ("case_id", "run_key", "phase", "model", "architecture", "trace",
            "platform", "prefix_cache", "target_qps_node", "code_commit",
            "configuration_sha256")}
    row["manifest_sha256"] = inventory["manifest_sha256"]
    if selected["case"].get("paired_off") is not None:
        row["paired_off"] = selected["case"]["paired_off"]
    row.update({"state": "waiting", "reason": None, "metrics": None,
                "attempt_path": None, "review_receipt": None})
    if queue is None:
        row.update(state="failed", reason="current approved run key absent from queue")
        return row
    for key, expected in (("case_id", inventory["case_id"]), ("mode", "formal"),
                          ("manifest_file_sha256", inventory["manifest_sha256"]),
                          ("configuration_sha256", inventory["configuration_sha256"]),
                          ("code_commit", inventory["code_commit"])):
        if queue.get(key) != expected:
            row.update(state="failed", reason=f"queue {key} differs from frozen inventory")
            return row
    queue_state = queue.get("state")
    row["queue_state"] = queue_state
    if queue_state in {"pending", "blocked", "blocked_resource", "deferred_for_exploration"}:
        if queue_state == "deferred_for_exploration":
            row["reason"] = queue.get("reason")
        return row
    output = queue.get("output_dir")
    attempt_number = queue.get("attempt")
    if (not isinstance(output, str) or not isinstance(attempt_number, int)
            or isinstance(attempt_number, bool) or attempt_number < 1):
        row.update(state="failed", reason="queue attempt path/number invalid")
        return row
    expected_path = (campaign_root / "results" / inventory["case_id"] /
                     inventory["run_key"] / f"attempt-{attempt_number:04d}")
    if Path(output).resolve() != expected_path.resolve():
        row.update(state="failed", reason="queue attempt path/number invalid")
        return row
    row["attempt_path"] = str(expected_path)
    if queue_state == "running":
        progress_file = expected_path / "progress.json"
        phase = _read(progress_file).get("phase") if progress_file.is_file() else None
        row["state"] = ("validating" if phase in {"finalizing", "validating", "terminal"}
                        or (expected_path / "event_counts.json").is_file()
                        else "running")
        return row
    if queue_state not in {"succeeded", "capacity_limited", "failed",
                           "incomplete_timeout", "unsupported_model_path",
                           "weight_infeasible", "workspace_infeasible",
                           "overloaded_with_backlog"}:
        row.update(state="failed", reason=f"unknown queue state {queue_state}")
        return row
    receipt = _review_receipt(selected=selected, attempt=expected_path,
                              terminal=queue_state, review_root=review_root,
                              plan_cache=plan_cache)
    row["review_receipt"] = str(review_root / "reviews" / f"{inventory['run_key']}.json")
    if receipt["state"] == "accepted":
        row.update(state="review_passed", metrics=receipt["metrics"])
    elif receipt["state"] == "capacity_limited":
        row["state"] = "capacity_limited"
    else:
        row.update(state="failed", reason="; ".join(receipt["errors"][:3]))
    archive = review_root / "archive_receipts" / f"{inventory['run_key']}.json"
    if archive.is_file():
        marker = _read(archive)
        verified_archive = (
            marker.get("run_key") == inventory["run_key"]
            and marker.get("attempt_path") == str(expected_path)
            and marker.get("state") in {
                "archived_verified_pending_release", "archived_verified"
            }
            and marker.get("verified") is True
            and marker.get("review_sha256") == sha256_file(
                review_root / "reviews" / f"{inventory['run_key']}.json"
            )
        )
        row["archive_state"] = marker.get("state") if verified_archive else "invalid_marker"
        row["archived_large_tables"] = (
            verified_archive and marker["state"] == "archived_verified"
        )
    return row


def _paired_progress(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Use prefix_pair metric semantics only when provenance is directly comparable."""
    by_id = {row["case_id"]: row for row in rows}
    pairs = []
    for on in rows:
        if not on["prefix_cache"]:
            continue
        off_id = on["case_id"].replace("-on-", "-off-", 1)
        off = by_id.get(off_id)
        reference = on.get("paired_off") or {}
        pair = {"off_case_id": off_id, "on_case_id": on["case_id"],
                "platform": on["platform"], "model": on["model"],
                "architecture": on["architecture"], "trace": on["trace"],
                "metrics": None}
        provenance_matches = off is not None and (
            reference.get("reference_state") == "manager_selected_approved_off"
            and reference.get("run_key_if_formal") == off["run_key"]
            and reference.get("manifest_file_sha256") == off["manifest_sha256"]
            and reference.get("configuration_sha256") == off["configuration_sha256"]
            and reference.get("code_commit") == off["code_commit"]
        )
        if off is None or off["state"] != on["state"]:
            pair["state"] = "incomplete_pair"
        elif on["state"] == "capacity_limited":
            pair["state"] = ("capacity_limited_pair" if provenance_matches
                             else "off_provenance_unverified")
        elif on["state"] != "review_passed":
            pair["state"] = "incomplete_pair"
        elif not provenance_matches:
            pair["state"] = "off_provenance_unverified"
        elif on["code_commit"] != off["code_commit"]:
            # A separate manager code-equivalence review is required before
            # comparing different science commits; never infer it here.
            pair["state"] = "code_equivalence_review_required"
        else:
            pair["state"] = "directly_comparable"
            pair["metrics"] = _metrics(off["metrics"], on["metrics"])
        pairs.append(pair)
    return pairs


def _report(*, rows: list[dict[str, Any]], inventory_sha: str,
            report_dir: Path) -> dict[str, Any]:
    waves = []
    for phase, title in WAVES:
        matching = [row for row in rows if row["phase"] == phase]
        count = Counter(row["state"] for row in matching)
        waves.append({"phase": phase, "title": title, "total": len(matching),
                      **{state: count[state] for state in STATES}})
    next_wave = next((item["phase"] for item in waves
                      if item["review_passed"] + item["capacity_limited"] < item["total"]), None)
    pairs = _paired_progress(rows)
    summary = {"schema_version": SCHEMA, "generated_utc": _utc(),
               "review_scope": "automated_independent_review",
               "inventory_sha256": inventory_sha, "case_count": len(rows),
               "wave_order": [name for name, _ in WAVES],
               "next_incomplete_wave": next_wave,
               "waves": waves,
               "totals": {state: sum(item[state] for item in waves) for state in STATES},
               "pair_metric_contract": sorted(METRICS),
               "pair_progress_file": str(report_dir / "prefix_pair_progress.json"),
               "case_results_file": str(report_dir / "case_results.json")}
    _atomic_json(report_dir / "four_wave_progress.json", summary)
    _atomic_json(report_dir / "case_results.json", {
        "schema_version": SCHEMA, "inventory_sha256": inventory_sha,
        "cases": rows,
    })
    _atomic_json(report_dir / "prefix_pair_progress.json", {
        "schema_version": SCHEMA, "inventory_sha256": inventory_sha,
        "pair_count": len(pairs), "pairs": pairs,
        "comparability_note": "different code commits require explicit manager equivalence review",
    })
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=("phase", "total", *STATES))
    writer.writeheader()
    writer.writerows({key: item[key] for key in writer.fieldnames} for item in waves)
    _atomic_bytes(report_dir / "four_wave_progress.csv", output.getvalue().encode("utf-8"))
    output = io.StringIO()
    fields = ("phase", "case_id", "run_key", "state", "reason", "attempt_path",
              "model", "architecture", "trace", "platform", "prefix_cache",
              "code_commit", "completed_requests", "output_tokens",
              "output_tokens_per_arrival_window_s", "tpot_mean_s")
    writer = csv.DictWriter(output, fieldnames=fields)
    writer.writeheader()
    for row in rows:
        metrics = row.get("metrics") or {}
        writer.writerow({**{key: row.get(key) for key in fields},
                         "completed_requests": metrics.get("completed_requests"),
                         "output_tokens": metrics.get("output_tokens"),
                         "output_tokens_per_arrival_window_s":
                             metrics.get("output_tokens_per_arrival_window_s"),
                         "tpot_mean_s": (metrics.get("tpot_s") or {}).get("mean")})
    _atomic_bytes(report_dir / "case_results.csv", output.getvalue().encode("utf-8"))
    markdown = ["# HBF campaign automatic result progress", "",
                "Machine review only; no per-case human manager approval or hardware-accuracy claim.",
                "", "| Wave | Total | Waiting | Running | Validating | Reviewed | Capacity | Failed |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for item in waves:
        markdown.append(
            f"| {item['title']} | {item['total']} | {item['waiting']} | {item['running']} "
            f"| {item['validating']} | {item['review_passed']} | {item['capacity_limited']} "
            f"| {item['failed']} |"
        )
    markdown.extend(("", f"Next incomplete wave: {next_wave or 'none'}.",
                     "Accepted metrics are in case_results.json/csv; capacity and failures carry no performance metrics.", ""))
    _atomic_bytes(report_dir / "four_wave_progress.md", "\n".join(markdown).encode("utf-8"))
    return summary


def run_once(*, inventory_file: Path, campaign_root: Path,
             report_dir: Path | None = None, expected_cells: int = 512) -> dict[str, Any]:
    """Run one read-only collection pass over queue/results, writing separate receipts/reports."""
    inventory_file = Path(inventory_file)
    campaign_root = Path(campaign_root)
    report_dir = Path(report_dir) if report_dir else campaign_root / "reports" / "autonomous_results"
    inventory, selected = _inventory(inventory_file, campaign_root, expected_cells)
    queue = _queue_snapshot(campaign_root)
    review_root = campaign_root / "autonomous"
    plan_cache: dict[tuple[str, str], dict[int, tuple]] = {}
    rows = []
    for item in inventory["cases"]:
        try:
            current = _current_row(selected=selected[item["run_key"]],
                                   queue=queue.get(item["run_key"]),
                                   campaign_root=campaign_root,
                                   review_root=review_root,
                                   plan_cache=plan_cache)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            current = {key: item[key] for key in
                       ("case_id", "run_key", "phase", "model", "architecture",
                        "trace", "platform", "prefix_cache", "target_qps_node",
                        "code_commit")}
            current.update(state="failed", metrics=None, attempt_path=None,
                           reason=f"review input error: {type(exc).__name__}: {exc}")
        rows.append(current)
    order = {phase: position for position, (phase, _) in enumerate(WAVES)}
    rows.sort(key=lambda row: (order[row["phase"]], row["case_id"]))
    summary = _report(rows=rows, inventory_sha=sha256_file(inventory_file),
                      report_dir=report_dir)
    from .exploration import collect_results
    collect_results(campaign_root, report_dir)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--campaign-root", type=Path, required=True)
    parser.add_argument("--report-dir", type=Path)
    parser.add_argument("--once", action="store_true", help="Run one pass for an external supervisor")
    args = parser.parse_args()
    if not args.once:
        parser.error("use --once; scheduling belongs to the external supervisor")
    summary = run_once(inventory_file=args.inventory, campaign_root=args.campaign_root,
                       report_dir=args.report_dir)
    print(json.dumps({"case_count": summary["case_count"],
                      "totals": summary["totals"],
                      "next_incomplete_wave": summary["next_incomplete_wave"]},
                     sort_keys=True))


if __name__ == "__main__":
    main()
