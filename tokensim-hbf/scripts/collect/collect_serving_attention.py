#!/usr/bin/env python3
"""Measure decode attention using the serving engine's full-graph capture shape.

The graph's maximum sequence length and padded empty rows are reproduced.
Uniform costs and independent ragged/uniform ratios are recorded separately;
no end-to-end trace target is fitted. Kernel-regime labels prevent a downstream
interpolator from blending across split-KV algorithm switches.
"""
import argparse
import json
import math
from pathlib import Path
import random
import statistics
import time

from collect_mixed_attention import AttentionHarness
from common import environment_record


def numbers(text):
    return [int(v) for v in text.split(",") if v]


def fa2_splits(batch, query_heads, kv_heads, head_dim, sms, capture_context):
    # FA2's upstream split-KV occupancy heuristic, for one packed decode tile.
    # The source is recorded in the output metadata; these are kernel rules,
    # not fitted device/model names or workload error coefficients.
    block_n = 256 if head_dim <= 64 else 128 if head_dim <= 128 else 64
    blocks = math.ceil(capture_context / block_n)
    query_tiles = math.ceil((query_heads // kv_heads) / 64)
    work, slots = batch * kv_heads * query_tiles, sms * 2
    if work >= 0.8 * slots:
        return 1
    efficiencies = []
    for count in range(1, min(128, slots, blocks) + 1):
        eligible = count == 1 or math.ceil(blocks / count) != math.ceil(blocks / (count - 1))
        waves = work * count / slots
        efficiencies.append(waves / math.ceil(waves) if eligible else 0.0)
    return next(i for i, value in enumerate(efficiencies, 1) if value >= 0.85 * max(efficiencies))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--num-heads", type=int, required=True)
    ap.add_argument("--num-kv-heads", type=int, required=True)
    ap.add_argument("--head-dim", type=int, required=True)
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--capture-max-seq-len", type=int, required=True)
    ap.add_argument("--graph-sizes", required=True)
    ap.add_argument("--batches", default="1,2,3,4,5,8,9,12,16,17,20,24,25,32,33,40,48,64,96,128")
    ap.add_argument("--contexts", default="128,512,1024,2048,3072,4096,6144,8192,12288,16384")
    ap.add_argument("--profile-batches", default="4,8,12,16,17,20,24,32,40,48,64,96,128")
    ap.add_argument("--profile-means", default="1024,3072,6144,10000")
    ap.add_argument("--max-kv-tokens", type=int, default=500000)
    ap.add_argument("--iters", type=int, default=8)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--warmup-seconds", type=float, default=0.5)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    import torch

    sizes = tuple(numbers(args.graph_sizes))
    harness = AttentionHarness(args.num_heads, args.num_kv_heads, args.head_dim, args.block_size,
                               capture_max_seq_len=args.capture_max_seq_len, cuda_graph_sizes=sizes)
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    warm_a = torch.randn(2048, 2048, device="cuda", dtype=torch.bfloat16)
    warm_b = torch.randn_like(warm_a)
    warm_start = time.perf_counter()
    while time.perf_counter() - warm_start < args.warmup_seconds:
        torch.mm(warm_a, warm_b)
        torch.cuda.synchronize()
    del warm_a, warm_b
    max_batch = max(numbers(args.batches) + numbers(args.profile_batches))
    padded = lambda b: next((n for n in sizes if n >= b), b)
    regimes = {str(b): f"split{fa2_splits(padded(b), args.num_heads, args.num_kv_heads, args.head_dim, sms, args.capture_max_seq_len)}"
               for b in range(1, max_batch + 1)}
    result = {"schema_version": 1, "environment": environment_record(),
              "capture_max_seq_len": args.capture_max_seq_len, "cuda_graph_sizes": sizes,
              "num_sms": sms, "batch_regimes": regimes, "warmup_seconds": args.warmup_seconds,
              "heuristic_source": "https://github.com/Dao-AILab/flash-attention/blob/main/csrc/flash_attn/flash_api.cpp",
              "geometry": {"attn_dtype": "bf16", "kv_cache_dtype": "bf16", "num_heads": args.num_heads,
                           "num_kv_heads": args.num_kv_heads, "head_dim": args.head_dim, "window_size": 0},
              "uniform": [], "ragged": [], "failures": []}

    def save():
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=1) + "\n")

    for batch in numbers(args.batches):
        for context in numbers(args.contexts):
            if batch * context > args.max_kv_tokens or context > args.capture_max_seq_len:
                continue
            try:
                latency = harness.time_us([context] * batch, [1] * batch, args.iters)
                if harness.last_shape["flash_attention_version"] != 2:
                    raise ValueError("This collector's regime labels require FlashAttention 2; do not apply them to FA3/FA4")
                result["uniform"].append({"batch_size": batch, "context_len": context,
                                          "latency_us": latency, "regime": regimes[str(batch)],
                                          "padded_batch": padded(batch)})
            except RuntimeError as exc:
                result["failures"].append({"kind": "uniform", "batch": batch, "context": context, "error": str(exc)})
                torch.cuda.empty_cache()
        save()
        print("uniform batch", batch, "rows", len(result["uniform"]), flush=True)

    for batch in numbers(args.profile_batches):
        for mean in numbers(args.profile_means):
            for cv in (0.5, 1.0, 1.5):
                for repeat in range(args.repeats):
                    rng = random.Random(batch * 100000 + mean * 10 + round(cv * 10) + repeat)
                    sigma = math.sqrt(math.log(1 + cv * cv))
                    raw = [rng.lognormvariate(-sigma * sigma / 2, sigma) for _ in range(batch)]
                    scale = mean / statistics.mean(raw)
                    contexts = [max(64, min(args.capture_max_seq_len, round(v * scale))) for v in raw]
                    if sum(contexts) > args.max_kv_tokens:
                        continue
                    actual_mean = statistics.mean(contexts)
                    try:
                        ragged = harness.time_us(contexts, [1] * batch, args.iters)
                        uniform = harness.time_us([round(actual_mean)] * batch, [1] * batch, args.iters)
                        result["ragged"].append({"batch": batch, "mean_context": actual_mean,
                                                 "max_context": max(contexts), "cv": statistics.pstdev(contexts) / actual_mean,
                                                 "ratio": ragged / uniform, "ragged_us": ragged, "uniform_us": uniform,
                                                 "regime": regimes[str(batch)], "repeat": repeat})
                    except RuntimeError as exc:
                        result["failures"].append({"kind": "ragged", "batch": batch, "mean": mean, "cv": cv, "error": str(exc)})
                        torch.cuda.empty_cache()
        save()
        print("ragged batch", batch, "rows", len(result["ragged"]), flush=True)
    print("finished", len(result["uniform"]), len(result["ragged"]), "failures", len(result["failures"]), flush=True)
    return 1 if result["failures"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
