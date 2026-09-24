#!/usr/bin/env python3
"""Compare matched real/simulated requests with an explicit accuracy boundary.

The input JSONL schema is hardware-independent: id, arrival, prefill_len,
decode_len, ttft, tpot and e2e (seconds). Real replays may also contain
send_offset, completion_tokens and error. No calibration is fitted here.
"""
from __future__ import annotations

import argparse
from bisect import bisect_right
import json
import math
from pathlib import Path

METRICS = ("ttft", "tpot", "e2e")
STATS = ("mean", "p50", "p90", "p99", "max")


def load(path: str) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def pct(values: list[float], q: float) -> float:
    xs = sorted(values)
    if not xs:
        raise ValueError("percentile requires at least one observation")
    k = (len(xs) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def _index(rows: list[dict], label: str) -> dict:
    result = {}
    for row in rows:
        key = row["id"]
        if key in result:
            raise ValueError(f"duplicate request id {key!r} in {label}")
        result[key] = row
    return result


def _relative(real: float | None, sim: float | None) -> float | None:
    if real is None or sim is None:
        return None
    if real == 0:
        return 0.0 if sim == 0 else None
    return (sim - real) / real


def _finite(value) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(value) and value >= 0


def cdf_distance(real: list[float], sim: list[float]) -> float:
    """Two-sample empirical CDF distance (KS statistic, no fitted parameters)."""
    a, b = sorted(real), sorted(sim)
    return max(abs(bisect_right(a, x) / len(a) - bisect_right(b, x) / len(b))
               for x in set(a + b))


def assess(report: dict, threshold: float = 0.05) -> dict:
    checks = {}
    for metric in METRICS:
        for stat in STATS:
            value = report[metric][stat]["rel_err"]
            checks[f"{metric}.{stat}"] = value is not None and abs(value) <= threshold
    value = report["output_tok_per_s"]["rel_err"]
    checks["output_tok_per_s"] = value is not None and abs(value) <= threshold
    complete = report["sample_integrity"]["passed"]
    capacity = report.get("runtime_capacity_alignment")
    consistent = capacity is None or capacity["passed"]
    mean_keys = [f"{metric}.mean" for metric in METRICS] + ["output_tok_per_s"]
    paper_keys = ["e2e.p50", "e2e.p99", "e2e.max", "output_tok_per_s"]
    return {"threshold_percent": threshold * 100,
            "passed": complete and consistent and all(checks.values()),
            "mean_metrics_passed": complete and consistent and all(checks[k] for k in mean_keys),
            "paper_metrics_passed": complete and consistent and all(checks[k] for k in paper_keys),
            "failed_checks": ([k for k, ok in checks.items() if not ok]
                              + ([] if complete else ["sample_integrity"])
                              + ([] if consistent else ["runtime.kv_capacity"])),
            "complete_sample": complete,
            "runtime_capacity_consistent": capacity["passed"] if capacity is not None else None}


def summarize(real: list[dict], sim: list[dict], threshold: float = 0.05) -> dict:
    real_by_id, sim_by_id = _index(real, "real"), _index(sim, "sim")
    successful = {k: r for k, r in real_by_id.items() if not r.get("error") and _finite(r.get("ttft"))}
    sim_successful = {k: r for k, r in sim_by_id.items() if not r.get("error") and _finite(r.get("ttft"))}
    ids = sorted(successful.keys() & sim_successful.keys(), key=str)
    pairs = [(successful[k], sim_successful[k]) for k in ids]
    if not pairs:
        raise ValueError("no successful matched requests")
    mismatches = [r["id"] for r, s in pairs
                  if any(r.get(key) != s.get(key) for key in ("prefill_len", "decode_len"))]
    wrong_outputs = [r["id"] for r, _ in pairs
                     if r.get("completion_tokens", r["decode_len"]) != r["decode_len"]]
    missing = sorted(successful.keys() - sim_successful.keys(), key=str)
    unexpected = sorted(sim_by_id.keys() - real_by_id.keys(), key=str)
    integrity = {"failed_real": len(real) - len(successful),
                 "failed_sim": len(sim) - len(sim_successful),
                 "missing_successful_real_ids": missing, "unexpected_sim_ids": unexpected,
                 "length_mismatch_ids": mismatches, "wrong_output_length_ids": wrong_outputs}
    integrity["passed"] = not any(integrity.values())
    report = {"matched": len(pairs), "real_total": len(real), "sim_total": len(sim),
              "sample_integrity": integrity}
    for metric in METRICS:
        eligible = [(r, s) for r, s in pairs if metric != "tpot" or r["decode_len"] >= 2]
        valid = [(r, s) for r, s in eligible if _finite(r.get(metric)) and _finite(s.get(metric))]
        rv, sv = [r[metric] for r, _ in valid], [s[metric] for _, s in valid]
        row = {"samples": len(valid), "invalid_samples": len(eligible) - len(valid)}
        if row["invalid_samples"]:
            integrity["passed"] = False
        functions = (("mean", lambda v: sum(v) / len(v)), ("p50", lambda v: pct(v, 0.5)),
                     ("p90", lambda v: pct(v, 0.9)), ("p99", lambda v: pct(v, 0.99)), ("max", max))
        for name, fn in functions:
            a, b = (fn(rv), fn(sv)) if rv else (None, None)
            row[name] = {"real": a, "sim": b, "rel_err": _relative(a, b)}
        per_req = [abs(b - a) / a for a, b in zip(rv, sv) if a > 0]
        row["mean_abs_per_request_err"] = sum(per_req) / len(per_req) if per_req else None
        row["cdf_ks"] = cdf_distance(rv, sv) if rv else None
        row["cdf_quantiles"] = [
            {"q": q / 100, "real": pct(rv, q / 100), "sim": pct(sv, q / 100)}
            for q in range(101)
        ] if rv else []
        report[metric] = row

    def busy(rows, actual: bool):
        start_time = lambda r: r.get("send_offset", r["arrival"]) if actual else r["arrival"]
        start = min(start_time(r) for r in rows)
        end = max(start_time(r) + r["e2e"] for r in rows)
        tokens = sum(r.get("completion_tokens", r["decode_len"]) if actual else r["decode_len"] for r in rows)
        return tokens / (end - start) if end > start else None

    complete_pairs = [(r, s) for r, s in pairs if _finite(r.get("e2e")) and _finite(s.get("e2e"))]
    a, b = (busy([r for r, _ in complete_pairs], True), busy([s for _, s in complete_pairs], False)) if complete_pairs else (None, None)
    report["output_tok_per_s"] = {"real": a, "sim": b, "rel_err": _relative(a, b),
                                  "scope": "matched successful requests; actual real send times when recorded"}
    report["acceptance"] = assess(report, threshold)
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("real")
    ap.add_argument("sim")
    ap.add_argument("--json")
    ap.add_argument("--threshold-percent", type=float, default=5.0)
    ap.add_argument("--require-pass", action="store_true")
    args = ap.parse_args()
    report = summarize(load(args.real), load(args.sim), args.threshold_percent / 100)
    print(f"matched {report['matched']} / real {report['real_total']} / sim {report['sim_total']}")
    for metric in METRICS:
        row = report[metric]
        print(metric, {k: row[k]["rel_err"] for k in STATS}, "CDF KS", row["cdf_ks"])
    print("acceptance", report["acceptance"])
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=1, allow_nan=False) + "\n")
    return 2 if args.require_pass and not report["acceptance"]["passed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
