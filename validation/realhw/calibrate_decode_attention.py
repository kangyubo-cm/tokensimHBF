#!/usr/bin/env python3
"""Calibrate A6000 FA2 decode-only attention from in-engine GPU traces.

The standalone collector's generation-attention kernel is slower than the
same kernel within vLLM's complete decode graph. Extract measured/simulated
attention ratios from kernel_breakdown.py reports, interpolate by batch size,
and apply only to the matching FA2 table rows. Keep the source table intact.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import statistics
from collections import defaultdict
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import yaml

SOURCE_ID = "calibrated:rtx_a6000:fa2_decode_in_engine:2026-09-23"


def anchors(reports: list[Path]) -> dict[int, float]:
    samples: dict[int, list[float]] = defaultdict(list)
    for path in reports:
        for case, result in json.loads(path.read_text()).items():
            match = re.fullmatch(r"decode_B(\d+)_L(\d+)", case)
            if not match:
                continue
            batch, context = map(int, match.groups())
            if batch < 8 or context < 1024:
                continue
            measured = result["real_ms"].get("attention", 0.0)
            predicted = result["sim_ms"].get("attention", 0.0)
            if measured > 0 and predicted > 0:
                samples[batch].append(measured / predicted)
    if not samples:
        raise ValueError("no eligible decode-attention profiles")
    return {batch: statistics.median(ratios) for batch, ratios in sorted(samples.items())}


def factor(batch: int, points: dict[int, float]) -> float | None:
    sizes = sorted(points)
    if batch < sizes[0] or batch > sizes[-1]:
        return None
    if batch in points:
        return points[batch]
    for left, right in zip(sizes, sizes[1:]):
        if left < batch < right:
            weight = (math.log(batch) - math.log(left)) / (math.log(right) - math.log(left))
            return points[left] * (1 - weight) + points[right] * weight
    raise AssertionError(batch)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", type=Path, required=True, help="unchanged package parquet")
    ap.add_argument("--profiles", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--metadata", type=Path, help="generation_meta.yaml to update")
    ap.add_argument("--summary", type=Path, required=True)
    args = ap.parse_args()
    if args.base.resolve() == args.out.resolve():
        ap.error("--base and --out must differ, preserving the source table")

    points = anchors(args.profiles)
    source = pq.read_table(args.base)
    rows = source.to_pylist()
    changed = 0
    for row in rows:
        if not (
            row["attn_dtype"] == "bf16"
            and row["kv_cache_dtype"] == "bf16"
            and row["num_heads"] == 32
            and row["num_kv_heads"] == 8
            and row["head_dim"] == 128
            and row["window_size"] == 0
            and row.get("kernel") == "vllm_flash_attn_fa2"
            and 1024 <= row["context_len"] <= 16384
        ):
            continue
        ratio = factor(row["batch_size"], points)
        if ratio is None:
            continue
        row["latency_us"] *= ratio
        row["source_id"] = SOURCE_ID
        changed += 1
    if not changed:
        raise ValueError("no matching FA2 table rows")
    pq.write_table(pa.Table.from_pylist(rows, schema=source.schema), args.out)
    record = {
        "source_table": str(args.base),
        "profile_reports": [str(p) for p in args.profiles],
        "batch_size_ratios": points,
        "adjusted_rows": changed,
        "selection": "bf16 FA2, heads=32, kv_heads=8, dim=128, window=0, batch 8..128, context 1024..16384",
        "method": "median per-batch in-engine attention-kernel / standalone-table ratio; log-batch interpolation",
        "limitations": "A6000/vLLM 0.24.0 local calibration; unmeasured shapes use interpolated ratios",
    }
    args.summary.write_text(json.dumps(record, indent=2) + "\n")
    if args.metadata:
        meta = yaml.safe_load(args.metadata.read_text())
        meta["dataset_version"] += "+in-engine-fa2-decode-v1"
        meta.setdefault("sources", []).append({
            "source_id": SOURCE_ID,
            "grade": "C",
            "method": "measured",
            "reference": "; ".join(str(p) for p in args.profiles),
            "notes": record["method"] + "; scope: " + record["selection"],
            "device": "rtx_a6000",
            "backend": "vllm:0.24.0",
        })
        meta.setdefault("calibration", {})["generation_attention_in_engine"] = {
            "source_id": SOURCE_ID,
            "summary": str(args.summary),
            "adjusted_rows": changed,
        }
        args.metadata.write_text(yaml.safe_dump(meta, sort_keys=False))
    print(json.dumps(record, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
