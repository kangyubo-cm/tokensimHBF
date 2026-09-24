#!/usr/bin/env python3
"""Side-by-side of the original hbf snapshot and the generalized branch on the HBF cases.

Storage-schedule metrics (counts, blocks) should agree; byte metrics should
scale by the corrected KV bytes per token; latency metrics change with the
latency model (TransformerRoofline + global calibration -> measured operator
tables rescaled to the derived device).
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ORIG, NEW = ROOT / "golden" / "hbf", ROOT / "runs" / "generic_hbf"

SCHEDULE = [
    "request_count", "reuse_hit_blocks", "reuse_miss_blocks", "prefix_cache_hit_rate",
    "mooncake_put_count", "mooncake_store_hit_count", "mooncake_disk_tier_hit_count",
    "mooncake_hbf_tier_hit_count", "connector_transfer_count", "connector_transfer_blocks",
    "mooncake_hbf_write_blocks", "mooncake_ssd_write_blocks", "mooncake_hbf_read_blocks", "preemption_count",
]
BYTES = ["connector_transfer_bytes", "mooncake_hbf_write_bytes", "mooncake_ssd_write_bytes", "mooncake_transferred_bytes"]
LATENCY = ["mooncake_store_latency", "duration", "prefill_time.p50", "prefill_time.p99", "decode_time.p50", "decode_time.p99"]


def get(d, dotted):
    for part in dotted.split("."):
        d = d.get(part) if isinstance(d, dict) else None
    return d


def main() -> int:
    for case in sorted(p.name for p in ORIG.iterdir() if p.is_dir() and not p.name.startswith(".")):
        a = json.loads(next((ORIG / case).glob("result_*.json")).read_text())
        b_path = next((NEW / case).glob("result_*.json"), None)
        if b_path is None:
            print(f"{case}: generic result missing")
            continue
        b = json.loads(b_path.read_text())
        print(f"\n== {case}")
        print(f"{'metric':40s} {'hbf original':>16s} {'generalized':>16s} {'ratio':>8s}")
        for group, keys in (("schedule", SCHEDULE), ("bytes", BYTES), ("latency", LATENCY)):
            print(f"-- {group}")
            for key in keys:
                va, vb = get(a, key), get(b, key)
                ratio = (vb / va) if isinstance(va, (int, float)) and isinstance(vb, (int, float)) and va else None
                fmt = lambda v: f"{v:16.6g}" if isinstance(v, (int, float)) else f"{str(v):>16s}"
                print(f"{key:40s} {fmt(va)} {fmt(vb)} {('%8.4f' % ratio) if ratio is not None else '':>8s}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
