"""Align simulation input to the actual client sends recorded by a real replay."""
from __future__ import annotations
import math


def observed_plan(plan: list[dict], real: list[dict]) -> list[dict]:
    by_id = {}
    for row in real:
        key = row["id"]
        if key in by_id:
            raise ValueError(f"duplicate recorded request id {key}")
        by_id[key] = row
    if set(by_id) != set(range(len(plan))):
        raise ValueError("recorded sends must include every planned request, including failed requests")
    result = []
    for idx, row in enumerate(plan):
        actual = by_id[idx]
        if (actual["prefill_len"], actual["decode_len"]) != (row["input_length"], row["output_length"]):
            raise ValueError(f"recorded request {idx} does not match planned lengths")
        when = actual.get("send_offset")
        if not isinstance(when, (int, float)) or not math.isfinite(when) or when < 0:
            raise ValueError(f"request {idx} has no valid observed send time")
        result.append({**row, "request_id": idx, "planned_timestamp": row.get("timestamp"), "timestamp": when})
    return result
