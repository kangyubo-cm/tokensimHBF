"""Prepare a complete open-loop Qwen trace using the fixed 7200 s window rule.

No request filtering, truncation, resampling, sorting, or implicit target-QPS
logic is allowed here. The source is read only and the plan is written once.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any, Iterator

from .contracts.schema import SOURCE_WINDOW_S, TARGET_QPS


def _rows(path: Path) -> Iterator[tuple[int, dict[str, Any]]]:
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_no}: row is not an object")
            yield line_no, row


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def scan_source(source: Path) -> dict[str, Any]:
    count = input_tokens = output_tokens = 0
    first = last = None
    max_total = max_input = max_output = 0
    sessions: set[str] = set()
    roots: dict[str, Any] = {}
    child_count = 0
    for line_no, row in _rows(source):
        try:
            t = float(row["timestamp"])
            pin, pout = int(row["input_length"]), int(row["output_length"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{source}:{line_no}: missing/invalid time or length") from exc
        if not math.isfinite(t) or t < 0 or pin <= 0 or pout < 0:
            raise ValueError(f"{source}:{line_no}: invalid time or token length")
        if first is None:
            first = t
        if last is not None and t < last:
            raise ValueError(f"{source}:{line_no}: nonmonotonic arrivals")
        if t - first > SOURCE_WINDOW_S + 1e-6:
            raise ValueError(f"{source}:{line_no}: arrival exceeds 7200 s source window")
        last = t
        count += 1
        input_tokens += pin
        output_tokens += pout
        max_total = max(max_total, pin + pout)
        max_input = max(max_input, pin)
        max_output = max(max_output, pout)
        if row.get("chat_id") is not None:
            chat_id = row["chat_id"]
            key = str(chat_id)
            if key in roots:
                raise ValueError(f"{source}:{line_no}: duplicate chat_id")
            parent = row.get("parent_chat_id")
            if parent is None or str(parent) == "-1":
                roots[key] = chat_id
            else:
                parent_key = str(parent)
                if parent_key not in roots:
                    raise ValueError(f"{source}:{line_no}: parent not earlier in trace")
                roots[key] = roots[parent_key]
                child_count += 1
            sessions.add(str(roots[key]))
    if count < 2 or first is None or last is None or last <= first:
        raise ValueError(f"{source}: need at least two positive-span requests")
    return {
        "request_count": count,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "max_total_tokens": max_total,
        "max_input_tokens": max_input,
        "max_output_tokens": max_output,
        "session_count": len(sessions),
        "session_child_count": child_count,
        "source_t0_s": first,
        "source_t_last_s": last,
        "source_active_span_s": last - first,
        "source_active_qps": (count - 1) / (last - first),
        "source_window_s": SOURCE_WINDOW_S,
        "source_window_qps": count / SOURCE_WINDOW_S,
    }


def prepare_plan(source: Path, destination: Path, *, trace_id: str,
                 target_qps: float = TARGET_QPS) -> dict[str, Any]:
    source = source.resolve(strict=True)
    if not math.isfinite(target_qps) or target_qps <= 0:
        raise ValueError("target_qps must be finite and positive")
    if destination.exists() or destination.with_suffix(destination.suffix + ".meta.json").exists():
        raise FileExistsError(f"plan already exists: {destination}")
    scan = scan_source(source)
    if scan["max_total_tokens"] > 131072:
        raise ValueError(f"trace contains total length {scan['max_total_tokens']} > 131072")
    scale = scan["request_count"] / (SOURCE_WINDOW_S * target_qps)
    source_sha = sha256_file(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".plan-", suffix=".jsonl", dir=destination.parent)
    tmp = Path(tmp_name)
    written = 0
    roots: dict[str, Any] = {}
    try:
        with os.fdopen(fd, "w", encoding="utf-8", buffering=1024 * 1024) as out:
            for _, row in _rows(source):
                original_t = float(row["timestamp"])
                if any(k in row for k in ("source_timestamp", "source_index", "request_id", "session_root_id")):
                    raise ValueError("source contains reserved plan fields")
                chat_id = row.get("chat_id")
                if chat_id is None:
                    root_id = written
                else:
                    parent = row.get("parent_chat_id")
                    root_id = chat_id if parent is None or str(parent) == "-1" else roots[str(parent)]
                    roots[str(chat_id)] = root_id
                row["timestamp"] = (original_t - scan["source_t0_s"]) * scale
                row["source_timestamp"] = original_t
                row["source_index"] = written
                row["request_id"] = written
                row["session_root_id"] = root_id
                out.write(json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")
                written += 1
            out.flush()
            os.fsync(out.fileno())
        if written != scan["request_count"]:
            raise RuntimeError("source changed between the two passes")
        plan_sha = sha256_file(tmp)
        metadata = {
            "schema_version": "hbf-trace-plan-v1",
            "trace_id": trace_id,
            "source_path": str(source),
            "source_sha256": source_sha,
            "plan_path": str(destination.resolve()),
            "plan_sha256": plan_sha,
            "target_qps_node": target_qps,
            "scale": scale,
            "arrival_window_s": scan["request_count"] / target_qps,
            "arrival_last_s": scan["source_active_span_s"] * scale,
            "arrival_window_tail_s": (SOURCE_WINDOW_S - scan["source_active_span_s"]) * scale,
            "target_active_qps": (scan["request_count"] - 1) / (scan["source_active_span_s"] * scale),
            "open_loop": True,
            "order_preserved": True,
            "lengths_preserved": True,
            "hashes_preserved": True,
            "no_second_scaling": True,
            **scan,
        }
        meta_path = destination.with_suffix(destination.suffix + ".meta.json")
        meta_tmp = meta_path.with_suffix(meta_path.suffix + ".tmp")
        with meta_tmp.open("w", encoding="utf-8") as out:
            json.dump(metadata, out, indent=2, ensure_ascii=False, allow_nan=False)
            out.write("\n")
            out.flush()
            os.fsync(out.fileno())
        os.replace(tmp, destination)
        os.replace(meta_tmp, meta_path)
        return metadata
    finally:
        if tmp.exists():
            tmp.unlink()


def audit_plan(source: Path, plan: Path, metadata: dict[str, Any]) -> dict[str, Any]:
    """Independent, streaming comparison of the complete source and plan."""
    if sha256_file(source) != metadata.get("source_sha256"):
        raise ValueError("source SHA256 mismatch")
    if sha256_file(plan) != metadata.get("plan_sha256"):
        raise ValueError("plan SHA256 mismatch")
    source_rows, plan_rows = _rows(source), _rows(plan)
    matched = 0
    roots: dict[str, Any] = {}
    for src_item, dst_item in zip(source_rows, plan_rows, strict=True):
        _, src = src_item
        _, dst = dst_item
        source_t = float(src["timestamp"])
        if dst.pop("source_index") != matched or dst.pop("request_id") != matched:
            raise ValueError(f"request order/id changed at {matched}")
        if dst.pop("source_timestamp") != source_t:
            raise ValueError(f"source timestamp changed at {matched}")
        chat_id = src.get("chat_id")
        if chat_id is None:
            root_id = matched
        else:
            parent = src.get("parent_chat_id")
            root_id = chat_id if parent is None or str(parent) == "-1" else roots[str(parent)]
            roots[str(chat_id)] = root_id
        if dst.pop("session_root_id") != root_id:
            raise ValueError(f"session root changed at {matched}")
        scaled = dst.pop("timestamp")
        if not math.isclose(scaled, (source_t - metadata["source_t0_s"]) * metadata["scale"],
                            rel_tol=1e-12, abs_tol=1e-9):
            raise ValueError(f"scaled timestamp wrong at {matched}")
        src.pop("timestamp")
        if dst != src:
            raise ValueError(f"source row content changed at {matched}")
        matched += 1
    if matched != metadata["request_count"]:
        raise ValueError("request count mismatch")
    return {"trace_id": metadata["trace_id"], "matched_requests": matched,
            "source_sha256": metadata["source_sha256"], "plan_sha256": metadata["plan_sha256"],
            "verified": True}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--trace-id", required=True)
    parser.add_argument("--target-qps", type=float, default=TARGET_QPS)
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    metadata = prepare_plan(args.source, args.out, trace_id=args.trace_id,
                            target_qps=args.target_qps)
    if args.audit:
        metadata["audit"] = audit_plan(args.source, args.out, metadata)
    print(json.dumps(metadata, sort_keys=True))


if __name__ == "__main__":
    main()
