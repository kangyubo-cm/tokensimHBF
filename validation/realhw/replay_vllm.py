#!/usr/bin/env python3
"""Replay a plan against a running vLLM OpenAI server and record per-request timing.

Prompts are token ids derived from the trace's block hashes: block ``i`` of a
request is ``block_size`` pseudo-random ids seeded by ``hash_ids[i]``, so two
requests that share a hash prefix share a token prefix and vLLM's prefix cache
sees the same reuse as TokenSim. Every request generates exactly
``output_length`` tokens (``min_tokens = max_tokens``, ``ignore_eos``).

    python replay_vllm.py --plan plan.jsonl --url http://127.0.0.1:8000 \
        --model qwen3-8b --out real.jsonl
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import time
from pathlib import Path

import aiohttp

TOKEN_LOW, TOKEN_HIGH = 1000, 150000  # ordinary vocabulary ids (Qwen3 specials start at 151643)


def prompt_tokens(hash_ids: list, length: int, block_size: int) -> list[int]:
    tokens: list[int] = []
    for h in hash_ids:
        rng = random.Random(f"blk:{h}")
        tokens.extend(rng.randrange(TOKEN_LOW, TOKEN_HIGH) for _ in range(block_size))
        if len(tokens) >= length:
            break
    if len(tokens) < length:  # trace without enough hashes: unique filler
        rng = random.Random(f"fill:{json.dumps(hash_ids[:4])}:{length}")
        tokens.extend(rng.randrange(TOKEN_LOW, TOKEN_HIGH) for _ in range(length - len(tokens)))
    return tokens[:length]


def request_payload(model, row, block_size):
    tokens = prompt_tokens(row.get("hash_ids") or [], row["input_length"], block_size)
    body = {
        "model": model,
        "prompt": tokens,
        "max_tokens": row["output_length"],
        "min_tokens": row["output_length"],
        "ignore_eos": True,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    return json.dumps(body)


async def one_request(session, url, idx, row, t0, payload, out):
    delay = t0 + row["timestamp"] - time.perf_counter()
    if delay > 0:
        await asyncio.sleep(delay)
    sent = time.perf_counter()
    first = last = None
    chunks = 0
    usage = {}
    response_id = None
    error = None
    try:
        async with session.post(f"{url}/v1/completions", data=payload, headers={"Content-Type": "application/json"}) as resp:
            if resp.status != 200:
                error = f"HTTP {resp.status}: {(await resp.text())[:200]}"
            else:
                async for raw in resp.content:
                    line = raw.decode().strip()
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    msg = json.loads(data)
                    if response_id is None:
                        response_id = msg.get("id")
                    if msg.get("usage"):
                        usage = msg["usage"]
                    if msg.get("choices") and msg["choices"][0].get("text") is not None:
                        now = time.perf_counter()
                        if first is None:
                            first = now
                        last = now
                        chunks += 1
    except Exception as exc:  # recorded, the run continues
        error = repr(exc)
    done = time.perf_counter()
    n = int(usage.get("completion_tokens") or chunks)
    out.append(
        {
            "id": idx,
            "response_id": response_id,
            "arrival": row["timestamp"],
            "send_offset": sent - t0,
            "prefill_len": row["input_length"],
            "decode_len": row["output_length"],
            "completion_tokens": n,
            "stream_chunks": chunks,
            "ttft": (first - sent) if first is not None else None,
            "tpot": ((last - first) / (n - 1)) if first is not None and n > 1 else 0.0,
            "e2e": done - sent,
            "cached_tokens": ((usage.get("prompt_tokens_details") or {}).get("cached_tokens")),
            "error": error,
        }
    )


async def run(args) -> list[dict]:
    rows = [json.loads(line) for line in Path(args.plan).read_text().splitlines() if line.strip()]
    if args.count:
        rows = rows[: args.count]
    # Prepare token IDs and JSON before starting the replay clock. Building
    # long prompts inside each coroutine delayed early sends by over a second.
    payloads = [request_payload(args.model, row, args.block_size) for row in rows]
    out: list[dict] = []
    timeout = aiohttp.ClientTimeout(total=None, sock_read=3600)
    connector = aiohttp.TCPConnector(limit=0)
    async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:
        t0 = time.perf_counter() + 1.0
        await asyncio.gather(
            *(one_request(session, args.url, i, row, t0, payloads[i], out) for i, row in enumerate(rows))
        )
    return sorted(out, key=lambda r: r["id"])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", required=True, help="served model name")
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--count", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    wall = time.time()
    results = asyncio.run(run(args))
    Path(args.out).write_text("".join(json.dumps(r) + "\n" for r in results))
    errors = [r for r in results if r["error"]]
    short = [r for r in results if not r["error"] and r["completion_tokens"] != r["decode_len"]]
    print(f"{len(results)} requests in {time.time() - wall:.1f}s; errors {len(errors)}; wrong output length {len(short)}")
    for r in errors[:5]:
        print("  error:", r["error"])
    return 1 if errors or short else 0


if __name__ == "__main__":
    raise SystemExit(main())
