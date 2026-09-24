#!/usr/bin/env python3
"""Replay one trace slice across models x architectures (capability demo).

Every cell runs benchmark.py on the generalized branch with the same trace
slice and seed; the table reports whether the model fits, per-token KV bytes
and TTFT/TPOT percentiles.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / "tokensim-hbf"
OUT = ROOT / "validation" / "runs" / "matrix"
TRACE = REPO / "qwen-bailian-usagetraces-anon" / "qwen_traceA_blksz_16.jsonl"

MODELS = ["qwen3-32b", "minimax-m2.7-229b", "deepseek-v3.2-685b", "llama-3.1-405b"]
ARCHS = {
    "h100x8": ["--cluster", "data/clusters/8_h100/tp8.json"],
    "b200x8": ["--cluster", "data/clusters/8_b200/tp8.json"],
    "h100x8-gddr7-32g+hbf": [
        "--cluster", "data/clusters/8_h100/tp8_gddr7_32g.json",
        "--kv_transfer_config", "data/kv_transfer/mooncake_store_hbf.json",
    ],
}
COMMON = [
    "--batching", "paged-attn", "--block_size", "16", "--random_seed", "0", "--verbose", "none",
    "--workload_type", "qwen_jsonl", "--dataset_path", str(TRACE), "--request_count", "200", "--qps", "1",
    "--decode_attention_grouping", "ragged",
]


def main() -> int:
    # usage: matrix.py [tag extra-args...], e.g. matrix.py trtllm --operator_backend trtllm
    tag, extra = (sys.argv[1], sys.argv[2:]) if len(sys.argv) > 1 else ("", [])
    env = dict(os.environ, PYTHONWARNINGS="ignore", MPLCONFIGDIR=str(OUT / ".mpl"))
    rows = []
    for model in MODELS:
        for arch, arch_args in ARCHS.items():
            cell = OUT / f"{model}__{arch}{'__' + tag if tag else ''}"
            cell.mkdir(parents=True, exist_ok=True)
            proc = subprocess.run(
                [sys.executable, "benchmark.py", *COMMON, *arch_args, *extra,
                 "--model", f"data/psla/{model}.json", "--results_path", str(cell)],
                cwd=REPO, env=env, capture_output=True, text=True,
            )
            (cell / "stderr.txt").write_text(proc.stderr)
            if proc.returncode != 0:
                reason = proc.stderr.strip().splitlines()[-1][:110] if proc.stderr.strip() else "failed"
                rows.append((model, arch, "no", reason))
                print(f"[x] {model} on {arch}: {reason}", flush=True)
                continue
            result = json.loads(next(cell.glob("result_*.json")).read_text())
            device = next(iter(result["hardware_devices"].values()))
            kv = device["rank0_memory"]["size_per_token"]
            ttft, tpot = result["prefill_time"], result["decode_time"]
            summary = (
                f"KV/token/rank={kv / 1024:.1f}KiB  TTFT p50/p99={ttft['p50'] * 1e3:.1f}/{ttft['p99'] * 1e3:.1f}ms  "
                f"TPOT p50/p99={tpot['p50'] * 1e3:.2f}/{tpot['p99'] * 1e3:.2f}ms  preempt={result['preemption_count']}"
            )
            rows.append((model, arch, "yes", summary))
            print(f"[ok] {model} on {arch}: {summary}", flush=True)
    (OUT / f"summary{'_' + tag if tag else ''}.json").write_text(json.dumps(rows, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
