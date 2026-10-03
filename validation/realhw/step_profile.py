#!/usr/bin/env python3
"""Kernel traces of representative vLLM steps (torch profiler), same engine flags as step_bench.py.

One trace per case, each covering a few steady steps:

* decode B=<b> L=<l>   B sequences decoding at context ~L;
* mixed  B=<b> S=<s>   B decoders at context ~L plus one S-token prompt (one mixed step);
* packed S=8192        prefill-only steps of 8192 tokens.

    VLLM_ENABLE_V1_MULTIPROCESSING=0 python step_profile.py --model /path/Qwen3-8B --out-dir /abs/dir

Traces land in ``--out-dir`` (Chrome trace JSON, gzip); kernel_breakdown.py
classifies the GPU kernels per step.
"""

from __future__ import annotations

import argparse
import json
import os
import random


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out-dir", required=True, help="absolute directory for the traces")
    ap.add_argument("--decode-batches", default="1,2,16,64,128")
    ap.add_argument("--context", type=int, default=1024)
    ap.add_argument("--mixed", default="16:256,64:256,64:1024,64:4096,1:1024")
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    from vllm import LLM, SamplingParams

    llm = LLM(model=args.model, dtype="bfloat16", block_size=16, enable_prefix_caching=True,
              max_num_batched_tokens=8192, max_num_seqs=256, max_model_len=32768,
              gpu_memory_utilization=0.90, seed=args.seed,
              profiler_config={"profiler": "torch", "torch_profiler_dir": args.out_dir,
                               "torch_profiler_with_stack": False, "torch_profiler_record_shapes": True})
    engine = llm.llm_engine
    rng = random.Random(args.seed)
    counter = [0]
    cases = []

    def add(length: int, out_tokens: int) -> None:
        counter[0] += 1
        tokens = [rng.randrange(100, 151000) for _ in range(length)]
        engine.add_request(f"r{counter[0]}", {"prompt_token_ids": tokens},
                           SamplingParams(max_tokens=out_tokens, min_tokens=out_tokens, ignore_eos=True,
                                          temperature=0.0, detokenize=False))

    def steps(n: int) -> None:
        for _ in range(n):
            if not engine.has_unfinished_requests():
                return
            engine.step()

    def drain() -> None:
        while engine.has_unfinished_requests():
            engine.step()

    def decoders(batch: int, extra: int) -> None:
        for _ in range(batch):
            add(args.context, 16 + args.steps + extra)
        # prefill (chunks of 8192 tokens) plus a few decode steps
        steps(-(-batch * args.context // 8192) + 6)

    for _ in range(3):  # warm-up
        for _ in range(8):
            add(512, 16)
        drain()

    for batch in [int(b) for b in args.decode_batches.split(",") if b]:
        name = f"decode_B{batch}_L{args.context}"
        decoders(batch, 4)
        llm.start_profile(name)
        steps(args.steps)
        llm.stop_profile()
        drain()
        cases.append({"case": name, "kind": "decode", "B": batch, "L": args.context, "steps": args.steps})

    for spec in [s for s in args.mixed.split(",") if s]:
        batch, prompt = (int(x) for x in spec.split(":"))
        name = f"mixed_B{batch}_L{args.context}_S{prompt}"
        decoders(batch, 8)
        llm.start_profile(name)
        steps(3)
        add(prompt, 1)
        steps(5)
        llm.stop_profile()
        drain()
        cases.append({"case": name, "kind": "mixed", "B": batch, "L": args.context, "S": prompt})

    name = "packed_S8192"
    for _ in range(3):
        add(8192, 1)
    steps(1)
    llm.start_profile(name)
    drain()
    llm.stop_profile()
    cases.append({"case": name, "kind": "packed", "S": 8192})

    with open(os.path.join(args.out_dir, "cases.json"), "w") as f:
        json.dump(cases, f, indent=1)
    print("done", len(cases), "cases")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
