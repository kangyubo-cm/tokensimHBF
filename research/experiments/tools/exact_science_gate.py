#!/usr/bin/env python3
"""Fail-closed scientific-equivalence gate for TokenSimHBF executor optimizations.

The gate deliberately compares the scientific streams, not just E2E/TTFT/TBT.
Executor/provenance metadata may differ; simulated behavior may not.
"""
from __future__ import annotations
import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

STREAMS = (
    "requests.jsonl",
    "dynamic_batch_windows.jsonl",
    "operator_windows.jsonl",
    "memory_link_windows.jsonl",
    "counter_windows.jsonl",
    "capabilities.jsonl",
)

# These counters describe the host implementation of an otherwise identical
# simulated wave. They are not simulated memory-system state.
EXECUTION_ONLY_KEYS = {
    "resource_wave_template_hits",
    "resource_wave_template_misses",
    "resource_wave_busy_fallbacks",
}

SUMMARY_SCIENCE_KEYS = (
    "requests",
    "input_tokens",
    "output_tokens",
    "virtual_duration_s",
    "stream_checks",
    "node_counter_sum",
    "storage",
    "policy",
)

def read_json(path: Path) -> Any:
    return json.loads(path.read_text())

def read_jsonl(path: Path) -> list[Any]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]

def strip_execution_only(x: Any) -> Any:
    if isinstance(x, dict):
        return {
            k: strip_execution_only(v)
            for k, v in x.items()
            if k not in EXECUTION_ONLY_KEYS
        }
    if isinstance(x, list):
        return [strip_execution_only(v) for v in x]
    return x

def scientific_case_projection(c: dict[str, Any]) -> dict[str, Any]:
    runtime = c.get("runtime", {})
    trace = c.get("trace", {})
    model = c.get("model", {})
    arch = c.get("architecture", {})
    fabric = c.get("fabric", {})
    ledger = c.get("tensor_residency_ledger", {})
    return {
        "model": {
            "id": model.get("id"),
            "name": model.get("name"),
            "group": model.get("group"),
            "precision": model.get("precision"),
            "tp": model.get("tp"),
            "dp": model.get("dp"),
            "pp": model.get("pp"),
            "ep": model.get("ep"),
            "approved_spec": model.get("approved_spec"),
            "approved_spec_sha256": model.get("approved_spec_sha256"),
            "profile_sha256": model.get("profile_sha256"),
            "revision": model.get("revision"),
        },
        "architecture": {
            "id": arch.get("id"),
            "platform": arch.get("platform"),
            "spec": arch.get("spec"),
            "approved_spec_sha256": arch.get("approved_spec_sha256"),
            "profile_sha256": arch.get("profile_sha256"),
        },
        "fabric": {
            "id": fabric.get("id"),
            "spec": fabric.get("spec"),
            "approved_spec_sha256": fabric.get("approved_spec_sha256"),
            "profile_sha256": fabric.get("profile_sha256"),
        },
        "trace": {
            "id": trace.get("id") or trace.get("trace_id"),
            "plan_sha256": trace.get("plan_sha256"),
            "source_sha256": trace.get("source_sha256"),
            "request_count": trace.get("request_count"),
            "input_tokens": trace.get("input_tokens"),
            "output_tokens": trace.get("output_tokens"),
            "arrival_window_s": trace.get("arrival_window_s"),
        },
        "serving": c.get("serving"),
        "runtime_science": {
            "model_psla_sha256": runtime.get("model_psla_sha256"),
            "cluster_sha256": runtime.get("cluster_sha256"),
            "memory_system_profile_sha256": runtime.get("memory_system_profile_sha256"),
            "latency_backend": runtime.get("latency_backend"),
            "latency_fallback": runtime.get("latency_fallback"),
            "operator_backend": runtime.get("operator_backend"),
            "decode_attention_grouping": runtime.get("decode_attention_grouping"),
        },
        "recording": c.get("recording"),
        "required_observability": c.get("required_observability"),
        "tensor_residency_ledger_sha256": ledger.get("sha256"),
        "policy": c.get("policy"),
        "storage_assumptions": c.get("storage_assumptions"),
    }

def diff(a: Any, b: Any, path: str, rtol: float, atol: float, out: list[dict[str, Any]], limit: int) -> None:
    if len(out) >= limit:
        return
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            out.append({
                "path": path + ".keys",
                "baseline_only": sorted(set(a) - set(b)),
                "candidate_only": sorted(set(b) - set(a)),
            })
            return
        for k in sorted(a):
            diff(a[k], b[k], f"{path}.{k}", rtol, atol, out, limit)
        return
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append({"path": path + ".len", "baseline": len(a), "candidate": len(b)})
            return
        for i, (x, y) in enumerate(zip(a, b)):
            diff(x, y, f"{path}[{i}]", rtol, atol, out, limit)
        return
    if (
        isinstance(a, (int, float))
        and isinstance(b, (int, float))
        and not isinstance(a, bool)
        and not isinstance(b, bool)
    ):
        if not math.isclose(float(a), float(b), rel_tol=rtol, abs_tol=atol):
            out.append({"path": path, "baseline": a, "candidate": b})
        return
    if a != b:
        out.append({"path": path, "baseline": a, "candidate": b})

def compare(label: str, a: Any, b: Any, args: argparse.Namespace, report: dict[str, Any]) -> None:
    differences: list[dict[str, Any]] = []
    diff(
        strip_execution_only(a),
        strip_execution_only(b),
        label,
        args.rtol,
        args.atol,
        differences,
        args.max_differences,
    )
    report[label] = {
        "match": not differences,
        "difference_count_shown": len(differences),
        "differences": differences,
    }

def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("baseline", type=Path)
    p.add_argument("candidate", type=Path)
    p.add_argument("--rtol", type=float, default=1e-10)
    p.add_argument("--atol", type=float, default=1e-11)
    p.add_argument("--max-differences", type=int, default=100)
    p.add_argument("--report", type=Path)
    args = p.parse_args()

    report: dict[str, Any] = {
        "schema": "tokensimhbf-exact-science-gate-v1",
        "baseline": str(args.baseline.resolve()),
        "candidate": str(args.candidate.resolve()),
        "rtol": args.rtol,
        "atol": args.atol,
        "execution_only_ignored_keys": sorted(EXECUTION_ONLY_KEYS),
        "checks": {},
    }
    checks = report["checks"]

    for root in (args.baseline, args.candidate):
        required = ["case.json", "summary.json", *STREAMS]
        missing = [x for x in required if not (root / x).is_file()]
        if missing:
            checks[f"required_files:{root}"] = {"match": False, "missing": missing}

    if all((args.baseline / "case.json").is_file() and (args.candidate / "case.json").is_file() for _ in [0]):
        compare(
            "case_science",
            scientific_case_projection(read_json(args.baseline / "case.json")),
            scientific_case_projection(read_json(args.candidate / "case.json")),
            args,
            checks,
        )

    for name in STREAMS:
        a, b = args.baseline / name, args.candidate / name
        if a.is_file() and b.is_file():
            compare(name, read_jsonl(a), read_jsonl(b), args, checks)

    sa, sb = args.baseline / "summary.json", args.candidate / "summary.json"
    if sa.is_file() and sb.is_file():
        xa, xb = read_json(sa), read_json(sb)
        pa = {k: xa.get(k) for k in SUMMARY_SCIENCE_KEYS}
        pb = {k: xb.get(k) for k in SUMMARY_SCIENCE_KEYS}
        compare("summary_science", pa, pb, args, checks)
        report["wall_time"] = {
            "baseline_s": xa.get("wall_s"),
            "candidate_s": xb.get("wall_s"),
            "speedup": (
                float(xa["wall_s"]) / float(xb["wall_s"])
                if xa.get("wall_s") and xb.get("wall_s")
                else None
            ),
        }

    ok = bool(checks) and all(v.get("match", False) for v in checks.values())
    report["science_equivalent"] = ok
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.report:
        args.report.write_text(text)
    print(text, end="")
    return 0 if ok else 1

if __name__ == "__main__":
    raise SystemExit(main())
