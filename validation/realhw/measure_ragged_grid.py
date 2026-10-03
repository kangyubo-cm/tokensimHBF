#!/usr/bin/env python3
"""Measure FA2 ragged/uniform ratios on an independent shape grid."""
import argparse
import json
import math
import random
import statistics
import sys
from pathlib import Path

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--collector-dir", default=str(Path(__file__).resolve().parents[2] / "tokensim-hbf/scripts/collect"))
args = ap.parse_args()
sys.path.insert(0, args.collector_dir)
from collect_mixed_attention import AttentionHarness  # noqa: E402

harness = AttentionHarness(32, 8, 128, 16)
rows = []
for batch in (8, 16, 24, 32, 48, 64):
    for target_mean in (1024, 3072, 6144):
        for target_cv in (0.5, 1.0, 1.5, 2.0):
            for repeat in (0, 1):
                rng = random.Random(batch * 100000 + target_mean * 10 + round(target_cv * 10) + repeat)
                sigma = math.sqrt(math.log(1 + target_cv**2))
                raw = [rng.lognormvariate(-sigma**2 / 2, sigma) for _ in range(batch)]
                scale = target_mean / statistics.mean(raw)
                ctx = [max(64, min(32768, round(x * scale))) for x in raw]
                mean = statistics.mean(ctx)
                cv = statistics.pstdev(ctx) / mean
                rag = harness.time_us([c + 1 for c in ctx], [1] * batch, 10)
                uni = harness.time_us([round(mean) + 1] * batch, [1] * batch, 10)
                rows.append({"batch": batch, "target_mean": target_mean, "target_cv": target_cv,
                             "repeat": repeat, "mean_context": mean, "cv": cv,
                             "max_context": max(ctx), "ragged_us": rag,
                             "uniform_us": uni, "ratio": rag / uni})
                if len(rows) % 24 == 0:
                    print("measured", len(rows), flush=True)
args.out.write_text(json.dumps(rows, indent=2) + "\n")
print("wrote", len(rows), args.out, flush=True)
