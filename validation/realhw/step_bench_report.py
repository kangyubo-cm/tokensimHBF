#!/usr/bin/env python3
"""Compare measured vLLM step times (step_bench.py) with TokenSim's per-step estimate.

    python step_bench_report.py --steps runs/qwen3-8b/step_bench/steps.jsonl \
        [--cluster data/clusters/1_a6000/vllm024_qwen3_8b.json] [--grouping ragged] [--json out.json]

Every measured step is replayed through the latency backend the simulator
builds for the cluster's worker, with the step's exact composition: decode
sequences at their context length, prefill chunks with the prefix cached before
them. No scheduler, no queueing: this isolates the per-step cost model.

Duration of a step: under asynchronous scheduling the scheduler builds step k+1
while step k runs and blocks on step k's output before building step k+2, so
step k lasts from schedule call k+1 to schedule call k+2 (``--offset 1``).
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1] / "tokensim-hbf"
sys.path.insert(0, str(REPO))


class StepRequest:
    """The per-step request state the latency backend reads."""

    def __init__(self, scheduled: int, computed: int, prompt_len: int, decoding: bool):
        self.id = 0
        self.scheduled_tokens = scheduled
        self.num_computed_tokens = computed
        self.generation_idx = 1 if decoding else 0
        self.is_prefill = not decoding
        self.needs_recompute = False
        self.recompute_tokens = 0
        self.prefill_len = prompt_len
        self.prefill_compute_len = prompt_len
        self.context_len = computed + scheduled if decoding else prompt_len

    @property
    def step_tokens(self) -> int:
        return self.scheduled_tokens


def build_backend(cluster_path: Path, model_id: str, grouping: str, graphs: bool, operator_backend: str | None = None):
    from TokenSim.hardware import HardwareContext
    from TokenSim.latency import build_latency_backend
    from TokenSim.latency.operator_table import VLLM_CUDA_GRAPH_SIZES

    ctx = HardwareContext.load(REPO / "data")
    raw = json.loads(cluster_path.read_text())
    group = raw["worker_groups"][0]
    device = ctx.device(group["hardware"], group.get("hardware_overrides") or None)
    table_device = ctx.operator_data_device(device)
    package = ctx.operator_package((table_device or device).device_id, group.get("operator_backend") or operator_backend)
    return build_latency_backend(
        "operator_table",
        device=device,
        model=ctx.model(model_id),
        package=package,
        table_device=table_device,
        decode_attention_grouping=grouping,
        cuda_graph_sizes=VLLM_CUDA_GRAPH_SIZES if graphs else (),
    )


def prompt_length(phase: str) -> int | None:
    match = re.search(r"S=(\d+)", phase)
    return int(match.group(1)) if match else None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", required=True, type=Path)
    ap.add_argument("--cluster", default="data/clusters/1_a6000/vllm024_qwen3_8b.json")
    ap.add_argument("--model", default="qwen3-8b")
    ap.add_argument("--operator-backend", default=None)
    ap.add_argument("--grouping", default="ragged", choices=["ragged", "bucketed"])
    ap.add_argument("--no-cuda-graphs", action="store_true")
    ap.add_argument("--offset", type=int, default=1, help="schedule calls between a step and the call opening its interval")
    ap.add_argument("--trim", type=int, default=3, help="steps dropped at both ends of a steady decode phase")
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()

    rows = [json.loads(line) for line in args.steps.read_text().splitlines() if line.strip()]
    for k, row in enumerate(rows):
        a, b = k + args.offset, k + args.offset + 1
        same = b < len(rows) and rows[a]["phase"] == row["phase"] == rows[b]["phase"]
        row["duration"] = rows[b]["t"] - rows[a]["t"] if same else None
    backend = build_backend(REPO / args.cluster, args.model, args.grouping, not args.no_cuda_graphs, args.operator_backend)

    def estimate(row: dict) -> tuple[float, dict]:
        reqs = []
        if row["n_dec"]:
            ctx = row["dec_ctx"] / row["n_dec"]
            reqs += [StepRequest(1, int(round(ctx)) - 1, 0, True) for _ in range(row["n_dec"])]
        prompt = prompt_length(row["phase"])
        for n, before in row["prefill"]:
            reqs.append(StepRequest(n, before, prompt or before + n, False))
        latency = backend.estimate_step_latency(reqs)
        return latency, dict(backend.last_step.get("components_us", {}))

    phases: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        if row["phase"] not in ("warmup", "startup"):
            phases[row["phase"]].append(row)

    report = {}
    print(f"cluster {args.cluster}; grouping {args.grouping}; cuda graphs {not args.no_cuda_graphs}")
    print(f"{'phase':30s} {'kind':>8s} {'n':>4s} {'tokens':>6s} {'real ms':>8s} {'sim ms':>8s} {'err':>7s}  sim components (ms)")
    for phase, steps in phases.items():
        kind = phase.split()[0]
        if kind == "decode":
            B = int(re.search(r"B=(\d+)", phase).group(1))
            steady = [s for s in steps if s["n_dec"] == B and not s["prefill"] and s["duration"] is not None]
            picked = steady[args.trim : len(steady) - args.trim] or steady
        elif kind == "packed":
            picked = [s for s in steps if s["prefill"] and not s["n_dec"] and s["tokens"] == 8192 and s["duration"]]
        else:  # mixed: the injected S-token prompt in one chunk next to the running decoders
            S = prompt_length(phase)
            picked = [s for s in steps if s["prefill"] == [[S, 0]] and s["n_dec"] and s["duration"]]
        if not picked:
            continue
        real = [s["duration"] for s in picked]
        sims, comps = [], defaultdict(float)
        for s in picked:
            latency, components = estimate(s)
            sims.append(latency)
            for name, us in components.items():
                comps[name] += us / 1e3 / len(picked)
        real_ms, sim_ms = statistics.median(real) * 1e3, statistics.median(sims) * 1e3
        err = sim_ms / real_ms - 1
        report[phase] = {"kind": kind, "steps": len(picked), "tokens": picked[0]["tokens"], "real_ms": real_ms,
                         "real_p10_ms": sorted(real)[len(real) // 10] * 1e3, "real_p90_ms": sorted(real)[9 * len(real) // 10] * 1e3,
                         "sim_ms": sim_ms, "rel_err": err, "sim_components_ms": dict(comps)}
        comp_text = " ".join(f"{k}={v:.2f}" for k, v in comps.items() if v)
        print(f"{phase:30s} {kind:>8s} {len(picked):4d} {picked[0]['tokens']:6d} {real_ms:8.2f} {sim_ms:8.2f} {err * 100:+6.1f}%  {comp_text}")

    for kind in ("decode", "packed", "mixed"):
        errs = [abs(r["rel_err"]) for r in report.values() if r["kind"] == kind]
        if errs:
            print(f"{kind:8s}: mean |err| {statistics.mean(errs) * 100:.1f}%, max {max(errs) * 100:.1f}% over {len(errs)} shapes")
    if args.json:
        args.json.write_text(json.dumps(report, indent=1))
        args.json.with_suffix(".provenance.json").write_text(json.dumps({
            "steps": str(args.steps.resolve()), "model": args.model,
            "cluster": str((REPO / args.cluster).resolve()),
            "operator_backend": backend.package.backend if backend.package else None,
            "step_overhead_us": backend.device.step_overhead_us.value,
            "offset": args.offset, "trim": args.trim, "cuda_graphs": not args.no_cuda_graphs,
        }, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
