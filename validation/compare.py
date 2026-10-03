#!/usr/bin/env python3
"""Compare two result trees produced by run_cases.py.

usage: compare.py <dir_a> <dir_b> [--keys k1,k2,...] [--rtol 0]
Prints, per case, the fields whose values differ (simulator_wall_time ignored).
"""
import argparse
import json
import math
from pathlib import Path

VOLATILE = {"simulator_wall_time", "mooncake_pool_keys"}


def flatten(value, prefix=""):
    if isinstance(value, dict):
        for k, v in value.items():
            yield from flatten(v, f"{prefix}.{k}" if prefix else str(k))
    elif isinstance(value, list) and value and all(isinstance(x, dict) for x in value):
        for i, v in enumerate(value):
            yield from flatten(v, f"{prefix}[{i}]")
    else:
        yield prefix, value


def close(a, b, rtol):
    if isinstance(a, float) and isinstance(b, (int, float)) or isinstance(b, float) and isinstance(a, (int, float)):
        if math.isnan(a) and math.isnan(b):
            return True
        return abs(a - b) <= rtol * max(abs(a), abs(b), 1e-30)
    return a == b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--keys", default="")
    ap.add_argument("--rtol", type=float, default=0.0)
    ap.add_argument("--limit", type=int, default=15)
    ap.add_argument(
        "--ignore-added",
        action="store_true",
        help="ignore fields that are absent from the first tree (new outputs), or new keys valued None/0/{}",
    )
    args = ap.parse_args()
    keys = [k for k in args.keys.split(",") if k]
    total_diff = 0
    for case_a in sorted(Path(args.a).iterdir()):
        if not case_a.is_dir() or case_a.name.startswith("."):
            continue
        case_b = Path(args.b) / case_a.name
        ra = sorted(case_a.glob("result_*.json"))
        rb = sorted(case_b.glob("result_*.json")) if case_b.exists() else []
        if not ra or not rb:
            print(f"{case_a.name}: missing result ({len(ra)} vs {len(rb)})")
            total_diff += 1
            continue
        da = dict(flatten(json.loads(ra[0].read_text())))
        db = dict(flatten(json.loads(rb[0].read_text())))
        names = keys or sorted(set(da) | set(db))
        if args.ignore_added:
            names = [k for k in names if k in da]
        diffs = [
            (k, da.get(k, "<absent>"), db.get(k, "<absent>"))
            for k in names
            if k.split(".")[0] not in VOLATILE and not close(da.get(k, "<absent>"), db.get(k, "<absent>"), args.rtol)
        ]
        total_diff += bool(diffs)
        print(f"{case_a.name}: {'IDENTICAL' if not diffs else f'{len(diffs)} differing fields'}")
        for k, va, vb in diffs[: args.limit]:
            print(f"    {k}: {str(va)[:90]} | {str(vb)[:90]}")
    return 1 if total_diff else 0


if __name__ == "__main__":
    raise SystemExit(main())
