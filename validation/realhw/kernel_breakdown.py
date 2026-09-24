#!/usr/bin/env python3
"""Per-step GPU kernel breakdown of the step_profile.py traces, next to TokenSim's components.

    python kernel_breakdown.py --dir runs/qwen3-8b/step_profile [--cluster ...] [--json out.json]

Traces are matched to ``cases.json`` in time order. A step spans from one
``_compute_slot_mappings`` kernel (input preparation, once per step) to the
next; its kernels are classified as

* gemm       cuBLAS / CUTLASS GEMM and GEMV kernels except the step's last one;
* lm_head    the step's last GEMM (logits);
* attention  FlashAttention kernels (split-KV and combine included);
* kv_write   ``reshape_and_cache`` (writes the step's K/V into the paged cache);
* elementwise  Inductor-fused triton kernels, norms, RoPE, activation, copies;
* other      sampler, embedding, bookkeeping.

``span`` is the GPU-timeline length of the step (kernels plus the gaps between them).
"""

from __future__ import annotations

import argparse
import gzip
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from step_bench_report import REPO, StepRequest, build_backend  # noqa: E402

GEMM_MARKERS = ("gemm", "gemv", "splitkreduce", "cutlass::kernel2")
SIM_TO_KERNEL = {"gemm": "gemm", "lm_head": "lm_head", "attention": "attention", "elementwise": "elementwise"}


def classify(name: str) -> str:
    low = name.lower()
    if "flash_fwd" in low or "flash::" in low:
        return "attention"
    if "reshape_and_cache" in low:
        return "kv_write"
    if any(m in low for m in GEMM_MARKERS):
        return "gemm"
    if low.startswith("triton_") or any(m in low for m in ("rms_norm", "rotary", "silu", "act_and_mul", "elementwise_kernel", "memcpy32")):
        return "elementwise"
    return "other"


def steps_of(trace: Path) -> list[dict]:
    events = json.load(gzip.open(trace))["traceEvents"]
    kernels = sorted((e for e in events if e.get("cat") == "kernel"), key=lambda e: e["ts"])
    starts = [i for i, k in enumerate(kernels) if "_compute_slot_mappings" in k["name"]]
    steps = []
    for a, b in zip(starts, starts[1:]):
        chunk = kernels[a:b]
        totals: dict[str, float] = defaultdict(float)
        gemm_idx = [i for i, k in enumerate(chunk) if classify(k["name"]) == "gemm"]
        last_gemm = gemm_idx[-1] if gemm_idx else -1
        for i, k in enumerate(chunk):
            kind = classify(k["name"])
            if i == last_gemm:
                kind = "lm_head"
            totals[kind] += k["dur"] / 1e3
        totals["span"] = (kernels[b]["ts"] - chunk[0]["ts"]) / 1e3
        totals["kernels"] = len(chunk)
        steps.append(dict(totals))
    return steps


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", required=True, type=Path)
    ap.add_argument("--cluster", default="data/clusters/1_a6000/vllm024_qwen3_8b.json")
    ap.add_argument("--model", default="qwen3-8b")
    ap.add_argument("--grouping", default="ragged")
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()

    cases = json.loads((args.dir / "cases.json").read_text())
    traces = sorted(args.dir.glob("*.pt.trace.json.gz"), key=lambda p: int(p.name.split(".")[1]))
    if len(traces) != len(cases):
        raise SystemExit(f"{len(traces)} traces for {len(cases)} cases")
    backend = build_backend(REPO / args.cluster, args.model, args.grouping, True)

    def sim(requests: list[StepRequest]) -> dict:
        latency = backend.estimate_step_latency(requests)
        comps = {k: v / 1e3 for k, v in backend.last_step["components_us"].items()}
        comps["span"] = latency * 1e3
        return comps

    cols = ("span", "gemm", "lm_head", "attention", "kv_write", "elementwise", "other")
    print(f"{'case':24s} {'':4s} " + " ".join(f"{c:>11s}" for c in cols))
    report = {}
    for case, trace in zip(cases, traces):
        steps = steps_of(trace)
        B, L = case.get("B", 0), case.get("L", 0)
        if case["kind"] == "decode":
            picked = steps
            requests = [StepRequest(1, L + 16, 0, True) for _ in range(B)]  # context ~L + a few decoded tokens
        elif case["kind"] == "mixed":
            picked = [max(steps, key=lambda s: s.get("gemm", 0))]
            S = case["S"]
            requests = [StepRequest(1, L + 16, 0, True) for _ in range(B)] + [StepRequest(S, 0, S, False)]
        else:
            picked = [s for s in steps if s.get("gemm", 0) > 500]
            requests = [StepRequest(8192, 0, 8192, False)]
        real = {c: statistics.median(s.get(c, 0.0) for s in picked) for c in cols}
        est = sim(requests)
        report[case["case"]] = {"real_ms": real, "sim_ms": est, "steps": len(picked)}
        print(f"{case['case']:24s} {'real':4s} " + " ".join(f"{real[c]:11.2f}" for c in cols))
        print(f"{'':24s} {'sim':4s} " + " ".join(f"{est.get(c, 0.0):11.2f}" for c in cols))
    if args.json:
        args.json.write_text(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
