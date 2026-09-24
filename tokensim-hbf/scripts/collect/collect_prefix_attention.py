#!/usr/bin/env python3
"""Measure rectangular prefill kernels independently of any end-to-end trace."""
import argparse
import json
from pathlib import Path
import time

from collect_mixed_attention import AttentionHarness, ints
from common import environment_record


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--num-heads", type=int, required=True)
    ap.add_argument("--num-kv-heads", type=int, required=True)
    ap.add_argument("--head-dim", type=int, required=True)
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--max-seq-len", type=int, required=True)
    ap.add_argument("--queries", default="2,8,16,32,64,128,256,512,1024,2048,4096,8192")
    ap.add_argument("--prefixes", default="0,128,512,1024,2048,4096,8192,16384,24576")
    ap.add_argument("--iters", type=int, default=8)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    import torch
    a = torch.randn(2048, 2048, device="cuda", dtype=torch.bfloat16)
    started = time.perf_counter()
    while time.perf_counter() - started < 0.5:
        torch.mm(a, a)
        torch.cuda.synchronize()
    del a
    harness = AttentionHarness(args.num_heads, args.num_kv_heads, args.head_dim, args.block_size,
                               capture_max_seq_len=args.max_seq_len)
    data = {"environment": environment_record(), "block_size": args.block_size,
            "geometry": {"attn_dtype": "bf16", "kv_cache_dtype": "bf16", "num_heads": args.num_heads,
                         "num_kv_heads": args.num_kv_heads, "head_dim": args.head_dim, "window_size": 0},
            "measurements": [], "failures": [],
            "protocol": "vLLM paged attention plus cache update; CUDA graph replay; non-uniform query metadata; randomized blocks"}
    for q in ints(args.queries):
        for prefix in ints(args.prefixes):
            if q + prefix > args.max_seq_len:
                continue
            try:
                us = harness.time_us([q + prefix], [q], args.iters)
                data["measurements"].append({"batch_size": 1, "input_seq_len": q, "cached_seq_len": prefix,
                                             "latency_us": us, "kernel": harness.backend_name})
            except RuntimeError as exc:
                data["failures"].append({"query": q, "prefix": prefix, "error": str(exc)})
                torch.cuda.empty_cache()
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(data, indent=1) + "\n")
        print("query", q, "rows", len(data["measurements"]), "failures", len(data["failures"]), flush=True)
    return 1 if data["failures"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
