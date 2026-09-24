#!/usr/bin/env python3
"""Compare ragged and uniform FA2 decode kernels for saved step contexts."""
import argparse
import json
import statistics
import sys
from pathlib import Path

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--cases", type=Path, required=True)
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--collector-dir", default=str(Path(__file__).resolve().parents[2] / "tokensim-hbf/scripts/collect"))
args = ap.parse_args()
sys.path.insert(0, args.collector_dir)
from collect_mixed_attention import AttentionHarness  # noqa: E402

harness = AttentionHarness(32, 8, 128, 16)
result = []
for case in json.loads(args.cases.read_text()):
    ctx = case["contexts"]
    mean = round(statistics.mean(ctx))
    ragged_us = harness.time_us([n + 1 for n in ctx], [1] * len(ctx), 10)
    uniform_us = harness.time_us([mean + 1] * len(ctx), [1] * len(ctx), 10)
    row = {"label": case["label"], "batch": len(ctx), "mean_context": mean,
           "max_context": max(ctx), "ragged_us": ragged_us,
           "uniform_us": uniform_us, "ratio": ragged_us / uniform_us}
    result.append(row)
    print(json.dumps(row), flush=True)
args.out.write_text(json.dumps(result, indent=2) + "\n")
