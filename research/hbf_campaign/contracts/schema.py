"""Versioned campaign identities and invariants shared with the core team."""
from __future__ import annotations

import hashlib
import json
import math
from typing import Any

from ..capacity_outcome import declaration_errors

SCHEMA_VERSION = "hbf-campaign-v1"
EVENT_VERSION = "hbf-event-v1"
SOURCE_WINDOW_S = 7200
TOTAL_GPUS = 8
TARGET_QPS = 4
MODEL_TP_DP = {
    "M1": (2, 4), "M2": (8, 1), "M3": (2, 4), "M4": (1, 8),
    "M5": (4, 2), "M6": (8, 1), "M7": (8, 1), "M8": (8, 1),
}
ARCHITECTURES = {"A0", "A1", "A2", "A3"}
PLATFORM_A3_SHARED_BW = {"B200": 8000000000000, "H100": 3350000000000}
OFF_PHASE_PLATFORM = {"b200_prefix_off_v1": "B200", "h100_prefix_off_v1": "H100"}
TRACES = {"traceA", "traceB", "coder", "thinking"}
TRACE_EXPECTED = {
    "traceA": (43058, 100382715, 18535289),
    "traceB": (172800, 158029113, 15833228),
    "coder": (43011, 247212429, 34763950),
    "thinking": (10812, 51496311, 39472157),
}
TERMINAL_STATUSES = {
    "succeeded", "unsupported_model_path", "weight_infeasible",
    "workspace_infeasible", "capacity_limited", "overloaded_with_backlog",
    "failed", "incomplete_timeout",
}
EVENT_TYPES = {
    "request_arrival", "request_final", "step", "operator", "resource",
    "counter", "capability", "detail",
}


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")


def digest(value: Any) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def task_run_key(*parts: str) -> str:
    """A queue identity that changes with manifest, config, or code."""
    return hashlib.sha256("\x00".join(parts).encode("utf-8")).hexdigest()


def expected_priority(model_id: str, arch_id: str) -> int:
    if model_id in {"M7", "M8"}:
        return 3
    return 1 if arch_id in {"A2", "A3"} else 2


def validate_case(case: dict[str, Any], *, formal: bool = False) -> list[str]:
    """Return all errors; never turn missing scientific inputs into defaults."""
    errors: list[str] = []
    model = case.get("model") or {}
    arch = case.get("architecture") or {}
    trace = case.get("trace") or {}
    serving = case.get("serving") or {}
    runtime = case.get("runtime") or {}
    observability = case.get("required_observability") or {}
    code = case.get("code") or {}
    mid, aid, tid = model.get("id"), arch.get("id"), trace.get("id")
    platform = arch.get("platform")
    if platform not in PLATFORM_A3_SHARED_BW:
        errors.append("architecture.platform must be B200 or H100")
    elif mid in MODEL_TP_DP and aid in ARCHITECTURES and tid in TRACES:
        expected_id = (f"{platform.lower()}-off-p{expected_priority(mid, aid)}-"
                       f"{mid.lower()}-{aid.lower()}-{tid.lower()}-q4")
        if case.get("case_id") != expected_id:
            errors.append("case ID differs from platform/model/architecture/trace/QPS")
    if mid not in MODEL_TP_DP:
        errors.append("model.id must be M1..M8")
    if aid not in ARCHITECTURES:
        errors.append("architecture.id must be A0..A3")
    if tid not in TRACES:
        errors.append("trace.id must be one of the four full traces")
    if mid in MODEL_TP_DP:
        tp, dp = MODEL_TP_DP[mid]
        if (model.get("tp"), model.get("dp"), model.get("pp"), model.get("ep")) != (tp, dp, 1, 1):
            errors.append("TP/DP/PP/EP differs from the approved eight-GPU mapping")
    if serving.get("total_gpus") != TOTAL_GPUS or serving.get("target_qps_node") != TARGET_QPS:
        errors.append("case must use eight GPUs and four QPS for the whole node")
    if serving.get("prefix_cache") is not False or serving.get("open_loop") is not True:
        errors.append("first phase requires prefix-off open-loop arrivals")
    for key, value in {"block_tokens": 16, "max_context_tokens": 131072,
                       "max_active_per_replica": 256, "max_step_tokens": 8192,
                       "seed": 0}.items():
        if serving.get(key) != value:
            errors.append(f"serving.{key} must equal {value}")
    if serving.get("trace_timestamp_scale") is not None or serving.get("trace_target_qps") is not None:
        errors.append("prepared plan must not be scaled again")
    if case.get("fabric", {}).get("id") != "common_fabric_v1":
        errors.append("common_fabric_v1 is required in every case")
    if mid in MODEL_TP_DP and aid in ARCHITECTURES and case.get("priority") != expected_priority(mid, aid):
        errors.append("priority differs from P1/P2/P3 plan")
    n = trace.get("request_count")
    if isinstance(n, int) and n > 0:
        want = n / TARGET_QPS
        if not _close(trace.get("arrival_window_s"), want):
            errors.append("arrival window must be N/4, retaining source window tail")
        if not _close(trace.get("scale"), n / (SOURCE_WINDOW_S * TARGET_QPS)):
            errors.append("timestamp scale must be N/(7200*4)")
    else:
        errors.append("trace.request_count must be positive")
    if trace.get("source_window_s") != SOURCE_WINDOW_S:
        errors.append("trace source window must be 7200 seconds")
    if trace.get("order_preserved") is not True or trace.get("lengths_preserved") is not True:
        errors.append("trace order and full token lengths must be preserved")
    errors.extend(declaration_errors(case))
    if (formal and platform == "H100" and mid == "M7" and aid == "A0"
            and tid == "traceA" and case.get("expected_capacity_preflight") is None):
        errors.append("formal H100 M7 A0 traceA requires declared capacity preflight outcome")
    cd = case.get("configuration_sha256")
    if cd is not None and cd != digest({k: v for k, v in case.items() if k != "configuration_sha256"}):
        errors.append("case configuration_sha256 mismatch")
    if formal:
        if not cd:
            errors.append("formal case lacks configuration_sha256")
        if not _git_commit(code.get("commit")) or code.get("dirty") is not False:
            errors.append("formal case requires clean integrated code commit")
        if not _sha(trace.get("source_sha256")):
            errors.append("formal trace lacks source_sha256")
        for label, item in (("model", model), ("architecture", arch),
                            ("fabric", case.get("fabric") or {}), ("trace plan", trace)):
            key = "plan_sha256" if label == "trace plan" else "profile_sha256"
            if not _sha(item.get(key)):
                errors.append(f"formal {label} lacks a valid {key}")
        if not isinstance(model.get("revision"), str) or not model["revision"]:
            errors.append("formal model lacks source revision identity")
        arch_spec = arch.get("spec") or {}
        if aid == "A1" and arch_spec.get("ssd_small_io_curve") is None:
            errors.append("formal A1 lacks a reviewed SSD small-I/O service curve")
        expected_a3_bw = PLATFORM_A3_SHARED_BW.get(platform)
        if aid == "A3" and (arch_spec.get("hbm_array_read_Bps_per_gpu") is None
                             or arch_spec.get("hbm_array_write_Bps_per_gpu") is None
                             or arch_spec.get("hbm_array_shared_read_write_Bps_per_gpu") != expected_a3_bw
                             or arch_spec.get("shared_gpu_entry_shared_read_write_Bps") != expected_a3_bw
                             or arch_spec.get("hbm_array_bus_semantics") != "shared_read_write_total_cap"):
            errors.append("formal A3 lacks independent HBM array bandwidth")
        for key in ("model_psla_sha256", "cluster_sha256"):
            if not _sha(runtime.get(key)):
                errors.append(f"formal runtime lacks {key}")
        if aid in {"A0", "A1", "A2", "A3"}:
            if not _sha(runtime.get("memory_system_profile_sha256")):
                errors.append("formal finite memory case lacks memory system profile SHA256")
            if runtime.get("latency_backend") != "analytical":
                errors.append("formal finite memory path requires analytical kernel backend")
        if not _sha((case.get("tensor_residency_ledger") or {}).get("sha256")):
            errors.append("formal case lacks tensor residency ledger SHA256")
        if case.get("capability", {}).get("state") != "supported":
            errors.append("formal case is not marked supported after core review")
        if (observability.get("schema_version") != "hbf-observability-v1"
                or observability.get("status") != "frozen"):
            errors.append("formal case lacks frozen observability requirements")
        for required_list in ("event_types", "operator_phases", "resource_kinds",
                              "tensor_classes", "counter_names", "required_capabilities"):
            if not observability.get(required_list):
                errors.append(f"formal case lacks {required_list} requirements")
    return errors


def _close(value: Any, expected: float) -> bool:
    try:
        x = float(value)
    except (TypeError, ValueError):
        return False
    return math.isfinite(x) and math.isclose(x, expected, rel_tol=1e-12, abs_tol=1e-9)


def _sha(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _git_commit(value: Any) -> bool:
    # The current repository is SHA-1. Keep Git object IDs distinct from SHA256
    # content hashes so an approved 40-character commit is not rejected.
    return isinstance(value, str) and len(value) == 40 and all(c in "0123456789abcdef" for c in value)


def validate_event(event: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    if event.get("schema_version") != EVENT_VERSION:
        errors.append("wrong event schema_version")
    if event.get("event_type") not in EVENT_TYPES:
        errors.append("unknown event_type")
    if not isinstance(event.get("sequence"), int) or event["sequence"] < 0:
        errors.append("sequence must be a nonnegative integer")
    t = event.get("sim_time_s")
    if not isinstance(t, (int, float)) or not math.isfinite(t) or t < 0:
        errors.append("sim_time_s must be finite and nonnegative")
    if not isinstance(event.get("payload"), dict):
        errors.append("payload must be an object")
    return errors


def validate_manifest(manifest: dict[str, Any], *, formal: bool = False) -> list[str]:
    """Check the complete factorial design and shared controls, not just rows."""
    errors: list[str] = []
    if manifest.get("schema_version") != SCHEMA_VERSION:
        errors.append("wrong manifest schema_version")
    platform = OFF_PHASE_PLATFORM.get(manifest.get("phase"))
    if platform is None:
        errors.append("unknown prefix-off platform phase")
    followup = manifest.get("prefix_followup") or {}
    if followup.get("state") != "required_pending" or followup.get("paired_case_count") != 128:
        errors.append("mandatory paired prefix-on phase is missing")
    cases = manifest.get("cases")
    if not isinstance(cases, list) or len(cases) != 128:
        return errors + ["manifest must contain exactly 128 cases"]
    ids: set[str] = set()
    cells: set[tuple[str, str, str]] = set()
    priority_counts = {1: 0, 2: 0, 3: 0}
    fabric_hashes: set[str] = set()
    fabric_specs: set[bytes] = set()
    commits: set[str] = set()
    trace_identities: dict[str, tuple[Any, ...]] = {}
    model_identities: dict[str, bytes] = {}
    arch_identities: dict[str, bytes] = {}
    for index, case in enumerate(cases):
        label = f"case[{index}]"
        errors.extend(f"{label}: {error}" for error in validate_case(case, formal=formal))
        if platform is not None and case.get("architecture", {}).get("platform") != platform:
            errors.append(f"{label}: architecture platform differs from manifest phase")
        cid = case.get("case_id")
        if not isinstance(cid, str) or not cid or cid in ids:
            errors.append(f"{label}: absent or repeated case_id")
        else:
            ids.add(cid)
        mid = (case.get("model") or {}).get("id")
        aid = (case.get("architecture") or {}).get("id")
        model_identity = canonical_bytes(case.get("model") or {})
        arch_identity = canonical_bytes(case.get("architecture") or {})
        if mid in model_identities and model_identities[mid] != model_identity:
            errors.append(f"{label}: inconsistent model spec/revision for {mid}")
        model_identities[mid] = model_identity
        if aid in arch_identities and arch_identities[aid] != arch_identity:
            errors.append(f"{label}: inconsistent architecture spec for {aid}")
        arch_identities[aid] = arch_identity
        trace = case.get("trace") or {}
        tid = trace.get("id")
        cell = (mid, aid, tid)
        if cell in cells:
            errors.append(f"{label}: repeated model/architecture/trace cell")
        cells.add(cell)
        priority = case.get("priority")
        if priority in priority_counts:
            priority_counts[priority] += 1
        fabric = case.get("fabric") or {}
        if fabric.get("profile_sha256") is not None:
            fabric_hashes.add(fabric["profile_sha256"])
        if fabric.get("spec") is not None:
            fabric_specs.add(canonical_bytes(fabric["spec"]))
        commits.add((case.get("code") or {}).get("commit"))
        identity = (trace.get("source_sha256"), trace.get("plan_sha256"),
                    trace.get("request_count"), trace.get("input_tokens"),
                    trace.get("output_tokens"), trace.get("scale"),
                    trace.get("arrival_window_s"))
        if tid in trace_identities and trace_identities[tid] != identity:
            errors.append(f"{label}: inconsistent {tid} plan identity across cases")
        trace_identities[tid] = identity
        if tid in TRACE_EXPECTED and (trace.get("request_count"), trace.get("input_tokens"),
                                      trace.get("output_tokens")) != TRACE_EXPECTED[tid]:
            errors.append(f"{label}: {tid} count/token totals differ from audited source")
    expected = {(m, a, t) for m in MODEL_TP_DP for a in ARCHITECTURES for t in TRACES}
    if cells != expected:
        errors.append(f"factorial cells incomplete: missing={len(expected-cells)} extra={len(cells-expected)}")
    if priority_counts != {1: 48, 2: 48, 3: 32}:
        errors.append(f"priority counts wrong: {priority_counts}")
    if len(fabric_specs) != 1 or (formal and len(fabric_hashes) != 1):
        errors.append("common fabric content/hash differs across cases")
    if len(commits) != 1:
        errors.append("cases bind multiple code commits")
    return errors
