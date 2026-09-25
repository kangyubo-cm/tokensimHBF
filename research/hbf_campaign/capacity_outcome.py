"""Narrow H100 M7 A0 traceA preflight capacity outcome contract."""
from __future__ import annotations

import hashlib
import json
import re
import traceback
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "hbf-expected-capacity-preflight-v1"
RECEIPT_VERSION = "hbf-capacity-preflight-outcome-v1"
ERROR = re.compile(
    r"^request (?P<request_id>\d+) cannot fit on (?P<role>prefill|decode) "
    r"worker (?P<worker>\d+): required_blocks=(?P<required_blocks>\d+) "
    r"\(token=(?P<token_blocks>\d+), state=(?P<state_blocks>\d+)\), "
    r"available_blocks=(?P<available_blocks>\d+), "
    r"prefill_len=(?P<input_tokens>\d+), decode_len=(?P<output_tokens>\d+), "
    r"block_size=(?P<block_size>\d+)$"
)


def sha256_file(path: Path) -> str:
    value = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(4 * 1024 * 1024):
            value.update(chunk)
    return value.hexdigest()


def declaration_errors(case: dict[str, Any]) -> list[str]:
    decl = case.get("expected_capacity_preflight")
    if decl is None:
        return []
    model, arch, trace, code = (case.get(key) or {} for key in
                                ("model", "architecture", "trace", "code"))
    expected_id = ("h100-on-p3-m7-a0-tracea-q4" if case.get("serving", {}).get("prefix_cache")
                   else "h100-off-p3-m7-a0-tracea-q4")
    errors = []
    if (case.get("case_id") != expected_id or model.get("id") != "M7"
            or arch.get("id") != "A0" or arch.get("platform") != "H100"
            or trace.get("id") != "traceA"
            or case.get("serving", {}).get("target_qps_node") != 4):
        errors.append("capacity declaration is outside exact H100 M7 A0 traceA off/on scope")
    if (decl.get("schema_version") != SCHEMA_VERSION
            or decl.get("classification") != "capacity_limited"
            or decl.get("case_id") != case.get("case_id")
            or decl.get("code_commit") != code.get("commit")
            or decl.get("plan_sha256") != trace.get("plan_sha256")
            or decl.get("model_id") != model.get("id")
            or decl.get("architecture_id") != arch.get("id")
            or decl.get("platform") != arch.get("platform")
            or decl.get("trace_id") != trace.get("id")
            or decl.get("request_count") != trace.get("request_count")
            or decl.get("block_size") != case.get("serving", {}).get("block_tokens")
            or decl.get("available_blocks") != 4932
            or decl.get("block_size") != 16
            or decl.get("preflight_origin") != "LLMEngine.validate_request_capacity_before_env_run"):
        errors.append("capacity declaration case/code/plan/block identity differs")
    if (not isinstance(decl.get("review_file"), str)
            or not isinstance(decl.get("review_sha256"), str)
            or len(decl["review_sha256"]) != 64):
        errors.append("capacity declaration lacks manager review file/hash")
    rows = decl.get("oversized_requests")
    if (not isinstance(rows, list) or len(rows) != 4
            or len({row.get("request_id") for row in rows}) != 4):
        errors.append("capacity declaration requires four distinct original requests")
    else:
        for row in rows:
            if (not all(isinstance(row.get(key), int) for key in
                        ("request_id", "source_index", "input_tokens", "output_tokens", "total_tokens"))
                    or row["input_tokens"] + row["output_tokens"] != row["total_tokens"]
                    or row["total_tokens"] <= 4932 * 16):
                errors.append("capacity declaration oversized request lengths/bound differ")
                break
    return errors


def verify_declared_inputs(case: dict[str, Any], plan_file: Path) -> list[str]:
    errors = declaration_errors(case)
    if errors:
        return errors
    decl = case.get("expected_capacity_preflight")
    if decl is None:
        return ["case has no expected capacity declaration"]
    plan_file = Path(plan_file)
    if sha256_file(plan_file) != decl["plan_sha256"]:
        errors.append("capacity preflight plan SHA differs")
    review_file = Path(decl["review_file"])
    try:
        if sha256_file(review_file) != decl["review_sha256"]:
            errors.append("capacity manager review SHA differs")
        review = json.loads(review_file.read_text())
    except (OSError, ValueError) as exc:
        return errors + [f"capacity manager review unavailable: {type(exc).__name__}: {exc}"]
    if (review.get("status") != "capacity_bound_confirmed_not_full_runtime_case_result"
            or review.get("platform") != "H100" or review.get("model") != "M7"
            or review.get("architecture") != "A0"
            or review.get("trace_plan_sha256_reused") != decl["plan_sha256"]
            or review.get("reported_allocator_bound") != decl["available_blocks"] * 16
            or review.get("independently_located_oversized_requests") !=
               decl["oversized_requests"]):
        errors.append("capacity declaration differs from manager independent review")
    observed = []
    count = 0
    with plan_file.open("r", encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            if not line.strip():
                continue
            row = json.loads(line)
            count += 1
            total = int(row["input_length"]) + int(row["output_length"])
            if total > decl["available_blocks"] * decl["block_size"]:
                observed.append({
                    "request_id": int(row["request_id"]),
                    "source_index": index,
                    "input_tokens": int(row["input_length"]),
                    "output_tokens": int(row["output_length"]),
                    "total_tokens": total,
                })
    if count != decl["request_count"] or observed != decl["oversized_requests"]:
        errors.append("full trace oversized request identities/lengths differ from declaration")
    return errors


def parse_capacity_error(message: str) -> dict[str, int | str] | None:
    matched = ERROR.fullmatch(message)
    if matched is None:
        return None
    value: dict[str, int | str] = matched.groupdict()
    for name in matched.groupdict():
        if name not in {"role"}:
            value[name] = int(value[name])
    return value


def parsed_error_matches(case: dict[str, Any], parsed: dict[str, Any] | None) -> bool:
    required = {"request_id", "role", "worker", "required_blocks", "token_blocks",
                "state_blocks", "available_blocks", "input_tokens", "output_tokens",
                "block_size"}
    if not isinstance(parsed, dict) or not required <= set(parsed):
        return False
    decl = case["expected_capacity_preflight"]
    selected = next((row for row in decl["oversized_requests"]
                     if row["request_id"] == parsed["request_id"]), None)
    if selected is None:
        return False
    block = decl["block_size"]
    expected_token_blocks = (
        (selected["input_tokens"] + block - 1) // block
        if parsed["role"] == "prefill"
        else (selected["total_tokens"] + block - 1) // block
    )
    return (
        parsed["available_blocks"] == decl["available_blocks"]
        and parsed["block_size"] == block
        and parsed["input_tokens"] == selected["input_tokens"]
        and parsed["output_tokens"] == selected["output_tokens"]
        and 0 <= parsed["worker"] < case["serving"]["total_gpus"]
        and parsed["state_blocks"] == 0
        and parsed["token_blocks"] == expected_token_blocks
        and parsed["required_blocks"] == parsed["token_blocks"] + parsed["state_blocks"]
        and parsed["required_blocks"] > parsed["available_blocks"]
    )


def classify_expected_preflight(
    *, case: dict[str, Any] | None, plan_file: Path, exception: Exception,
    event_count: int, event_type_counts: dict[str, int],
    result_file: Path | None,
) -> dict[str, Any] | None:
    if case is None or case.get("expected_capacity_preflight") is None:
        return None
    if (result_file is not None
            or event_count != sum(event_type_counts.values())
            or any(kind != "capability" for kind in event_type_counts)):
        return None
    try:
        if verify_declared_inputs(case, plan_file):
            return None
    except (OSError, ValueError, TypeError, KeyError):
        return None
    if (type(exception).__name__ != "ConfigurationError"
            or type(exception).__module__ != "TokenSim.errors"):
        return None
    frames = traceback.extract_tb(exception.__traceback__)
    if not frames or frames[-1].name != "validate_request_capacity":
        return None
    origin = Path(frames[-1].filename)
    if tuple(origin.parts[-3:]) != ("TokenSim", "llm", "llm_engine.py"):
        return None
    if any(frame.name == "run" and frame.filename.endswith("/TokenSim/llm/llm_engine.py")
           for frame in frames):
        return None
    parsed = parse_capacity_error(str(exception))
    if not parsed_error_matches(case, parsed):
        return None
    decl = case["expected_capacity_preflight"]
    return {
        "schema_version": RECEIPT_VERSION,
        "classification": "capacity_limited",
        "case_id": case["case_id"],
        "code_commit": case["code"]["commit"],
        "plan_sha256": decl["plan_sha256"],
        "review_sha256": decl["review_sha256"],
        "original_exception_type": f"{type(exception).__module__}.{type(exception).__name__}",
        "original_exception_message": str(exception),
        "origin_file": str(origin),
        "origin_function": frames[-1].name,
        "engine_event_count": event_count,
        "preflight_event_type_counts": dict(event_type_counts),
        "inference_event_count": 0,
        "engine_result_file": None,
        "parsed_error": parsed,
        "oversized_requests": decl["oversized_requests"],
    }


def receipt_errors(case: dict[str, Any], plan_file: Path, output_dir: Path) -> list[str]:
    errors = verify_declared_inputs(case, plan_file)
    path = Path(output_dir) / "capacity_preflight.json"
    try:
        receipt = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        return errors + [f"capacity preflight receipt missing/invalid: {type(exc).__name__}: {exc}"]
    decl = case["expected_capacity_preflight"]
    if (receipt.get("schema_version") != RECEIPT_VERSION
            or receipt.get("classification") != "capacity_limited"
            or receipt.get("case_id") != case["case_id"]
            or receipt.get("code_commit") != case["code"]["commit"]
            or receipt.get("plan_sha256") != decl["plan_sha256"]
            or receipt.get("review_sha256") != decl["review_sha256"]
            or receipt.get("oversized_requests") != decl["oversized_requests"]
            or not isinstance(receipt.get("engine_event_count"), int)
            or receipt["engine_event_count"] < 0
            or receipt.get("engine_event_count")
               != sum((receipt.get("preflight_event_type_counts") or {}).values())
            or any(kind != "capability" for kind in
                   (receipt.get("preflight_event_type_counts") or {}))
            or receipt.get("inference_event_count") != 0
            or receipt.get("engine_result_file") is not None
            or receipt.get("original_exception_type") != "TokenSim.errors.ConfigurationError"
            or receipt.get("origin_function") != "validate_request_capacity"
            or tuple(Path(receipt.get("origin_file", "")).parts[-3:])
               != ("TokenSim", "llm", "llm_engine.py")
            or receipt.get("parsed_error") != parse_capacity_error(
                receipt.get("original_exception_message", ""))
            or not parsed_error_matches(case, receipt.get("parsed_error"))):
        errors.append("capacity preflight receipt identity/error differs")
    event_file = Path(output_dir) / "event_counts.json"
    if event_file.exists():
        actual_counts = json.loads(event_file.read_text()).get("event_counts")
        if actual_counts != receipt.get("preflight_event_type_counts"):
            errors.append("capacity preflight capability event counts differ from writer")
    else:
        errors.append("capacity preflight event counts missing")
    if (Path(output_dir) / "engine" / "result_4.0.json").exists():
        errors.append("capacity preflight cannot have engine performance result")
    return errors

def build_declaration(
    case: dict[str, Any], *, review_content_file: Path,
    published_review_file: Path | None = None,
) -> dict[str, Any]:
    review_content_file = Path(review_content_file)
    review = json.loads(review_content_file.read_text())
    if (review.get("status") != "capacity_bound_confirmed_not_full_runtime_case_result"
            or review.get("platform") != "H100" or review.get("model") != "M7"
            or review.get("architecture") != "A0"
            or review.get("trace_plan_sha256_reused") != case["trace"]["plan_sha256"]
            or review.get("reported_allocator_bound") != 4932 * 16
            or len(review.get("independently_located_oversized_requests") or []) != 4):
        raise ValueError("H100 capacity review differs from exact selected model/plan/bound")
    declaration = {
        "schema_version": SCHEMA_VERSION,
        "classification": "capacity_limited",
        "case_id": case["case_id"],
        "code_commit": case["code"]["commit"],
        "model_id": case["model"]["id"],
        "architecture_id": case["architecture"]["id"],
        "platform": case["architecture"]["platform"],
        "trace_id": case["trace"]["id"],
        "plan_sha256": case["trace"]["plan_sha256"],
        "request_count": case["trace"]["request_count"],
        "review_file": str(published_review_file or review_content_file),
        "review_sha256": sha256_file(review_content_file),
        "block_size": 16,
        "available_blocks": 4932,
        "preflight_origin": "LLMEngine.validate_request_capacity_before_env_run",
        "oversized_requests": review["independently_located_oversized_requests"],
    }
    candidate = {**case, "expected_capacity_preflight": declaration}
    errors = declaration_errors(candidate)
    if errors:
        raise ValueError("invalid H100 capacity declaration: " + "; ".join(errors))
    return declaration
