#!/usr/bin/env python3
"""Run TokenSim on a replay plan with the scheduler settings of run_real.sh.

    python run_sim.py --plan plans/traceA_s600_n400_x8.jsonl --out sim/traceA_x8 \
        [--cluster ...] [--model ...] [-- extra benchmark.py args]

Mirrors the vLLM server flags: block size 16, prefix caching (always on in
TokenSim), chunked prefill with an 8192-token budget, 256 running sequences.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
import subprocess
import sys
from pathlib import Path

HBFIDEA = Path(__file__).resolve().parents[2]
REPO = HBFIDEA / "tokensim-hbf"
PYTHON = Path(sys.executable)


def main() -> int:
    argv = sys.argv[1:]
    extra: list[str] = []
    if "--" in argv:
        cut = argv.index("--")
        argv, extra = argv[:cut], argv[cut + 1 :]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--cluster", default="data/clusters/1_a6000/h1.json")
    ap.add_argument("--model", default="data/psla/qwen3-8b.json")
    ap.add_argument("--real-arrivals", type=Path, help="real.jsonl whose actual send times should be replayed")
    args = ap.parse_args(argv)
    rows = [json.loads(line) for line in args.plan.read_text().splitlines() if line.strip()]
    count = len(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    effective_plan = args.plan
    if args.real_arrivals:
        from replay_alignment import observed_plan
        real_rows = [json.loads(line) for line in args.real_arrivals.read_text().splitlines() if line.strip()]
        aligned = observed_plan(rows, real_rows)
        effective_plan = args.out / "observed_plan.jsonl"
        effective_plan.write_text("".join(json.dumps(row) + "\n" for row in aligned))
    cmd = [
        str(PYTHON), "benchmark.py",
        "--batching", "paged-attn", "--block_size", "16", "--random_seed", "0", "--verbose", "none",
        "--workload_type", "qwen_jsonl", "--dataset_path", str(effective_plan.resolve()), "--request_count", str(count),
        "--qps", "1", "--cluster", args.cluster, "--model", args.model,
        "--max_num_batched_tokens", "8192", "--max_parallem_sum", "256",
        "--export_requests", "--results_path", str(args.out.resolve()),
        *extra,
    ]
    env = dict(os.environ, PYTHONWARNINGS="ignore", MPLCONFIGDIR=str(args.out.resolve() / ".mpl"))
    args.out.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(cmd, cwd=REPO, env=env, capture_output=True, text=True)
    (args.out / "stdout.txt").write_text(proc.stdout)
    (args.out / "stderr.txt").write_text(proc.stderr)
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "command": cmd, "working_directory": str(REPO),
        "plan": str(args.plan.resolve()),
        "plan_sha256": hashlib.sha256(args.plan.read_bytes()).hexdigest(),
        "effective_plan": str(effective_plan.resolve()),
        "effective_plan_sha256": hashlib.sha256(effective_plan.read_bytes()).hexdigest(),
        "arrival_mode": "observed" if args.real_arrivals else "planned",
        "arrival_source": str(args.real_arrivals.resolve()) if args.real_arrivals else None,
        "request_count": count, "returncode": proc.returncode,
        "source_note": "Executed working-tree sources; an uncommitted checkout is not identified by HEAD alone.",
        "cluster": json.loads((REPO / args.cluster).read_text()),
        "model_config": json.loads((REPO / args.model).read_text()),
    }
    (args.out / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    if proc.returncode != 0:
        print(proc.stderr[-3000:])
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
