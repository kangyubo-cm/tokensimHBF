#!/usr/bin/env python3
"""Per-step latency of vLLM on controlled batches: ground truth for the step cost model.

The engine runs in-process with the serving flags of run_real.sh (block 16,
prefix caching, 8192-token chunked prefill, 256 sequences, async scheduling).
Every scheduler call is logged with its wall-clock time and its composition:
decode sequences and their summed context, prefill chunks with their length
and the context already cached before them. Workloads:

* decode   B sequences with L-token prompts decoding N tokens (steady batch);
* packed   prefill-only steps of 8192 tokens made of S-token prompts;
* mixed    B decoders at context L, one S-token prompt injected every K steps.

    VLLM_ENABLE_V1_MULTIPROCESSING=0 python step_bench.py --model /path/Qwen3-8B --out steps.jsonl

Step durations are derived offline (step_bench_report.py): under asynchronous
scheduling the scheduler builds step k+1 while step k runs, so the interval
between the schedule calls k+1 and k+2 is the duration of step k.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time


def ints(text: str) -> list[int]:
    return [int(x) for x in text.split(",") if x]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--decode-batches", default="1,2,4,8,16,32,64,128,256")
    ap.add_argument("--decode-contexts", default="128,1024,4096")
    ap.add_argument("--decode-steps", type=int, default=80)
    ap.add_argument("--packed-lengths", default="512,2048,8192,16384")
    ap.add_argument("--mixed-batches", default="1,16,64")
    ap.add_argument("--mixed-lengths", default="256,1024,4096,8000")
    ap.add_argument("--mixed-context", type=int, default=1024)
    ap.add_argument("--kv-token-budget", type=int, default=170000, help="skip decode cases above this many KV tokens")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cases-json", help="optional saved context lists; compare each with a uniform batch of equal mean")
    ap.add_argument("--case-count", type=int, default=0)
    args = ap.parse_args()

    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    from vllm import LLM, SamplingParams
    from vllm.v1.core.sched.scheduler import Scheduler

    log: list[dict] = []
    phase = {"name": "startup"}
    original_schedule = Scheduler.schedule

    def schedule(self, *args, **kwargs):
        out = original_schedule(self, *args, **kwargs)
        now = time.perf_counter()
        if out.total_num_scheduled_tokens == 0:
            return out
        n_dec = dec_ctx = 0
        chunks = []
        decode_contexts = []
        for rid, n in out.num_scheduled_tokens.items():
            req = self.requests[rid]
            before = req.num_computed_tokens - n  # schedule() already advanced it
            if before >= req.num_prompt_tokens:
                n_dec += 1
                dec_ctx += before + 1
                decode_contexts.append(before + 1)
            else:
                chunks.append([n, before])
        log.append({"phase": phase["name"], "t": now, "tokens": out.total_num_scheduled_tokens,
                    "n_dec": n_dec, "dec_ctx": dec_ctx, "decode_contexts": decode_contexts, "prefill": chunks})
        return out

    Scheduler.schedule = schedule

    llm = LLM(model=args.model, dtype="bfloat16", block_size=16, enable_prefix_caching=True,
              max_num_batched_tokens=8192, max_num_seqs=256, max_model_len=32768,
              gpu_memory_utilization=0.90, seed=args.seed)
    engine = llm.llm_engine
    rng = random.Random(args.seed)
    counter = [0]

    def prompt(length: int) -> dict:
        return {"prompt_token_ids": [rng.randrange(100, 151000) for _ in range(length)]}

    def params(tokens: int) -> SamplingParams:
        return SamplingParams(max_tokens=tokens, min_tokens=tokens, ignore_eos=True, temperature=0.0, detokenize=False)

    def add(length: int, out_tokens: int) -> None:
        counter[0] += 1
        engine.add_request(f"r{counter[0]}", prompt(length), params(out_tokens))

    def drain(every: int = 0, inject=None) -> None:
        calls = 0
        while engine.has_unfinished_requests():
            engine.step()
            calls += 1
            if inject and every and calls % every == 0:
                inject()

    phase["name"] = "warmup"
    for _ in range(3):
        for _ in range(8):
            add(512, 32)
        drain()

    if args.cases_json:
        with open(args.cases_json) as f:
            cases = json.load(f)
        if args.case_count:
            cases = cases[:args.case_count]
        for case in cases:
            contexts = case["contexts"]
            if sum(contexts) + len(contexts) * args.decode_steps > args.kv_token_budget:
                raise ValueError(f"case {case['label']} exceeds the declared KV budget")
            mean = round(sum(contexts) / len(contexts))
            for kind, lengths in (("ragged", contexts), ("uniform", [mean] * len(contexts))):
                phase["name"] = f"{kind}:{case['label']} B={len(contexts)}"
                for length in lengths:
                    add(length, args.decode_steps)
                drain()
                print(phase["name"], flush=True)
        with open(args.out, "w") as f:
            for row in log:
                f.write(json.dumps(row) + "\n")
        print(f"wrote {len(log)} scheduler steps to {args.out}")
        return 0

    for L in ints(args.decode_contexts):
        for B in ints(args.decode_batches):
            if B * (L + args.decode_steps) > args.kv_token_budget:
                continue
            phase["name"] = f"decode B={B} L={L}"
            for _ in range(B):
                add(L, args.decode_steps)
            drain()
            print(phase["name"], flush=True)

    for S in ints(args.packed_lengths):
        phase["name"] = f"packed S={S}"
        for _ in range(max(2, 6 * 8192 // S)):
            add(S, 1)
        drain()
        print(phase["name"], flush=True)

    for B in ints(args.mixed_batches):
        for S in ints(args.mixed_lengths):
            if S + B > 8192:
                continue
            phase["name"] = f"mixed B={B} L={args.mixed_context} S={S}"
            injections = 6
            for _ in range(B):
                add(args.mixed_context, 12 * (injections + 2))
            left = [injections]

            def inject():
                if left[0] > 0:
                    left[0] -= 1
                    add(S, 1)

            drain(every=12, inject=inject)
            print(phase["name"], flush=True)

    with open(args.out, "w") as f:
        for row in log:
            f.write(json.dumps(row) + "\n")
    print(f"wrote {len(log)} scheduler steps to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
