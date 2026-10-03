#!/usr/bin/env python3
"""Replay plans from public, widely used LLM-serving workloads.

* ShareGPT (vLLM ``benchmark_serving`` sampling rules, as used by vLLM,
  LLMServingSim 2.0, Vidur): first human turn = prompt, first reply = output;
  drop pairs with < 4 prompt or output tokens, prompts > 1024 tokens or
  prompt + output > 2048 tokens; shuffle with a fixed seed; Poisson arrivals.
* Azure LLM inference trace 2023 (Splitwise, ISCA'24): recorded arrival
  times and token counts of the ``conv`` and ``code`` services; a window is
  cut and optionally stretched.

Requests get unique block hashes (no shared prefixes) so that TokenSim and
the vLLM replayer see the same (absent) prefix reuse.

    python make_public_plans.py sharegpt --count 300 --rate 10 --out plans/sharegpt_n300_r10.jsonl
    python make_public_plans.py azure --trace AzureLLMInferenceTrace_conv.csv --start 600 --count 300 \
        --time-scale 2 --out plans/azure_conv_s600_n300_x2.jsonl
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATASETS = HERE.parents[1] / "datasets"
BLOCK = 16


def unique_hashes(tag: str, length: int) -> list[str]:
    return [f"{tag}-{i}" for i in range(-(-length // BLOCK))]


def sharegpt(args) -> list[dict]:
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(args.tokenizer))
    data = json.loads(Path(args.dataset).read_text())
    pairs = [
        (d["conversations"][0]["value"], d["conversations"][1]["value"])
        for d in data
        if len(d.get("conversations", [])) >= 2
    ]
    rng = random.Random(args.seed)
    rng.shuffle(pairs)
    rows: list[dict] = []
    t = 0.0
    for prompt, completion in pairs:
        p = len(tok.encode(prompt).ids)
        o = len(tok.encode(completion).ids)
        if p < 4 or o < 4 or p > 1024 or p + o > 2048:
            continue
        rows.append(
            {
                "timestamp": round(t, 6),
                "input_length": p,
                "output_length": o,
                "chat_id": f"sharegpt-{len(rows)}",
                "hash_ids": unique_hashes(f"sg{len(rows)}", p),
            }
        )
        t += rng.expovariate(args.rate) if args.rate > 0 else 0.0
        if len(rows) >= args.count:
            break
    return rows


def azure(args) -> list[dict]:
    rows: list[dict] = []
    first = None
    with open(args.trace) as f:
        for rec in csv.DictReader(f):
            ts = datetime.fromisoformat(rec["TIMESTAMP"][:26]).timestamp()
            first = ts if first is None else first
            rel = ts - first
            if rel < args.start:
                continue
            p, o = int(rec["ContextTokens"]), int(rec["GeneratedTokens"])
            if p < 1 or o < 1 or p + o > args.max_len:
                continue
            rows.append({"t": rel, "input_length": p, "output_length": o})
            if len(rows) >= args.count:
                break
    t0 = rows[0]["t"]
    tag = Path(args.trace).stem
    return [
        {
            "timestamp": round((r["t"] - t0) * args.time_scale, 6),
            "input_length": r["input_length"],
            "output_length": r["output_length"],
            "chat_id": f"{tag}-{i}",
            "hash_ids": unique_hashes(f"{tag}{i}", r["input_length"]),
        }
        for i, r in enumerate(rows)
    ]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="kind", required=True)
    s = sub.add_parser("sharegpt")
    s.add_argument("--dataset", default=str(DATASETS / "ShareGPT_V3_unfiltered_cleaned_split.json"))
    s.add_argument("--tokenizer", default=str(DATASETS / "tokenizers" / "qwen3-8b" / "tokenizer.json"))
    s.add_argument("--count", type=int, default=300)
    s.add_argument("--rate", type=float, default=10.0, help="Poisson arrival rate (req/s)")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out", required=True, type=Path)
    a = sub.add_parser("azure")
    a.add_argument("--trace", required=True)
    a.add_argument("--start", type=float, default=0.0)
    a.add_argument("--count", type=int, default=300)
    a.add_argument("--time-scale", type=float, default=1.0)
    a.add_argument("--max-len", type=int, default=32768)
    a.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    rows = sharegpt(args) if args.kind == "sharegpt" else azure(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    span = rows[-1]["timestamp"] or 1e-9
    tin = sum(r["input_length"] for r in rows)
    tout = sum(r["output_length"] for r in rows)
    print(
        f"{args.out}: {len(rows)} requests over {span:.1f}s; offered {len(rows) / span:.2f} req/s, "
        f"{tin / span:.0f} in-tok/s, {tout / span:.0f} out-tok/s; mean in {tin / len(rows):.0f}, out {tout / len(rows):.0f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
