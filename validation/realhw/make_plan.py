#!/usr/bin/env python3
"""Cut a replay plan out of a Qwen Bailian trace.

The plan is a qwen_jsonl file used unchanged by both sides of the comparison:
TokenSim reads it with ``--workload_type qwen_jsonl`` and the vLLM replayer
sends one request per line at its ``timestamp``.

    python make_plan.py --trace qwen_traceA_blksz_16.jsonl --start 600 --count 400 \
        --time-scale 8 --max-len 32768 --out plans/traceA_s600_n400_x8.jsonl

``--start`` skips to the first request at or after that trace time (seconds),
``--time-scale`` stretches inter-arrival gaps (8 = one eighth of the load), and
requests whose input + output exceed ``--max-len`` are dropped.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

KEEP = ("chat_id", "parent_chat_id", "turn", "type", "input_length", "output_length", "hash_ids")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trace", required=True, type=Path)
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--count", type=int, required=True)
    ap.add_argument("--time-scale", type=float, default=1.0)
    ap.add_argument("--max-len", type=int, default=32768)
    ap.add_argument("--max-output", type=int, default=0, help="drop requests with longer outputs (0 = no limit)")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    rows: list[dict] = []
    first_ts = None
    dropped = 0
    with args.trace.open() as f:
        for line in f:
            rec = json.loads(line)
            if rec["timestamp"] < args.start:
                continue
            if rec["input_length"] + rec["output_length"] > args.max_len or rec["output_length"] < 1:
                dropped += 1
                continue
            if args.max_output and rec["output_length"] > args.max_output:
                dropped += 1
                continue
            first_ts = rec["timestamp"] if first_ts is None else first_ts
            row = {k: rec[k] for k in KEEP if k in rec}
            row["timestamp"] = round((rec["timestamp"] - first_ts) * args.time_scale, 6)
            rows.append(row)
            if len(rows) >= args.count:
                break
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    span = rows[-1]["timestamp"] if rows else 0.0
    tin = sum(r["input_length"] for r in rows)
    tout = sum(r["output_length"] for r in rows)
    print(
        f"{args.out}: {len(rows)} requests over {span:.1f}s (dropped {dropped}); "
        f"offered {len(rows) / max(span, 1e-9):.2f} req/s, {tin / max(span, 1e-9):.0f} in-tok/s, "
        f"{tout / max(span, 1e-9):.0f} out-tok/s; mean in {tin / max(len(rows), 1):.0f}, out {tout / max(len(rows), 1):.0f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
