#!/usr/bin/env python3
"""Fit the serving constants on the calibration runs only, write a calibrated cluster.

    python calibrate.py --real runs/qwen3-8b/sharegpt_n300_r4 runs/qwen3-8b/sharegpt_n300_r10 \
        --base-cluster data/clusters/1_a6000/vllm024_qwen3_8b.json \
        --out-cluster data/clusters/1_a6000/vllm024_qwen3_8b_calibrated.json -- <sim args>

1. Preserve configured step overhead by default, or estimate its nonnegative
   residual from independent controlled-step measurements. End-to-end fitting
   is an explicit legacy diagnostic, because queueing confounds step cost;
2. output delay ``base + slope x running requests`` of the first token: least
   squares on the per-request TTFT residuals of the calibration runs.

Kernel latencies, scheduler and memory are untouched; held-out runs are never read.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import statistics
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1] / "tokensim-hbf"
PYTHON = Path(sys.executable)
sys.path.insert(0, str(HERE))
from compare_real_sim import load  # noqa: E402


def simulate(plan: Path, cluster: Path, extra: list[str], out: Path, real_arrivals: Path | None = None,
             model: str = "data/psla/qwen3-8b.json") -> list[dict]:
    cmd = [str(PYTHON), str(HERE / "run_sim.py"), "--plan", str(plan), "--out", str(out),
           "--cluster", str(cluster), "--model", model]
    if real_arrivals:
        cmd += ["--real-arrivals", str(real_arrivals)]
    cmd += ["--", *extra, "--output_delay_ms", "0", "--output_delay_per_running_us", "0"]
    subprocess.run(cmd, check=True)
    return load(str(next(out.glob("requests_*.jsonl"))))


def independent_step_overhead(report: dict, provenance: dict) -> tuple[float, dict]:
    residuals = [(row["real_ms"] - row["sim_ms"]) * 1000 for row in report.values()
                 if row.get("kind") == "decode" and row.get("steps", 0) > 0]
    if not residuals or any(not math.isfinite(r) for r in residuals):
        raise ValueError("independent step report needs finite measured decode shapes")
    baseline = float(provenance["step_overhead_us"])
    if not math.isfinite(baseline) or baseline < 0:
        raise ValueError("invalid baseline step overhead in provenance")
    median = statistics.median(residuals)
    return max(0.0, baseline + median), {
        "decode_shapes": len(residuals), "median_residual_us": median,
        "base_step_overhead_us": baseline,
        "method": "nonnegative additive residual; equal weight per independent decode shape",
    }


def with_overhead(base: dict, overhead_us: float, method: str = "end-to-end") -> dict:
    cluster = copy.deepcopy(base)
    for group in cluster["worker_groups"]:
        overrides = group.setdefault("hardware_overrides", {})
        overrides["step_overhead_us"] = {"value": overhead_us, "source_id": "calibrated-serving-constants", "grade": "C"}
        overrides.setdefault("sources", {})["calibrated-serving-constants"] = {
            "grade": "C",
            "reference": "validation/realhw/calibrate.py",
            "notes": f"Step overhead policy: {method}. End-to-end queueing is not an independent step measurement.",
        }
    return cluster


def main() -> int:
    argv = sys.argv[1:]
    extra: list[str] = []
    if "--" in argv:
        cut = argv.index("--")
        argv, extra = argv[:cut], argv[cut + 1 :]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--real", required=True, type=Path, nargs="+", help="calibration run directories")
    ap.add_argument("--base-cluster", required=True, type=Path)
    ap.add_argument("--out-cluster", required=True, type=Path)
    ap.add_argument("--max-overhead-us", type=float, default=20000.0)
    ap.add_argument("--model", default="data/psla/qwen3-8b.json")
    ap.add_argument("--arrival-mode", choices=["observed", "planned"], default="observed")
    ap.add_argument("--tpot-tolerance-percent", type=float, default=0.1)
    ap.add_argument("--step-calibration", choices=["preserve", "independent", "end-to-end"], default="preserve")
    ap.add_argument("--step-bench-report", type=Path,
                    help="controlled step_bench_report JSON and its .provenance.json companion")
    args = ap.parse_args(argv)
    base = json.loads((REPO / args.base_cluster).read_text())
    step_evidence = None
    selected_overhead = None
    if args.step_calibration == "independent":
        if not args.step_bench_report:
            ap.error("independent calibration requires --step-bench-report")
        report = json.loads(args.step_bench_report.read_text())
        provenance = json.loads(args.step_bench_report.with_suffix(".provenance.json").read_text())
        expected_model = json.loads((REPO / args.model).read_text())["model"]
        if provenance["model"] != expected_model:
            ap.error("step evidence and calibration model differ")
        requested_backend = extra[extra.index("--operator_backend") + 1] if "--operator_backend" in extra else None
        if requested_backend and provenance.get("operator_backend") != requested_backend:
            ap.error("step evidence and calibration operator backend differ")
        selected_overhead, step_evidence = independent_step_overhead(report, provenance)
        step_evidence.update({"report": str(args.step_bench_report.resolve()), "provenance": provenance})
    runs = []
    for run in args.real:
        real = {r["id"]: r for r in load(str(run / "real.jsonl")) if not r.get("error")}
        runs.append((run.name, HERE / "plans" / f"{run.name}.jsonl", real,
                     run / "real.jsonl" if args.arrival_mode == "observed" else None))

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)

        def sim_all(overhead: float) -> list[list[dict]]:
            cluster_file = tmp / f"cluster_{overhead:.2f}.json"
            cluster_file.write_text(json.dumps(base if args.step_calibration == "preserve"
                                               else with_overhead(base, overhead, args.step_calibration)))
            def one(run):
                name, plan, _, arrivals = run
                return simulate(plan, cluster_file, extra, tmp / f"{name}_{overhead:.2f}", arrivals, args.model)
            with ThreadPoolExecutor(max_workers=len(runs)) as pool:
                return list(pool.map(one, runs))

        def tpot_error(sims: list[list[dict]]) -> float:
            errors = []
            for (_, _, real, _), sim in zip(runs, sims):
                pairs = [(real[s["id"]], s) for s in sim if s["id"] in real and s["decode_len"] > 1]
                errors.append(statistics.mean(s["tpot"] for _, s in pairs) / statistics.mean(r["tpot"] for r, _ in pairs) - 1)
            return statistics.mean(errors)

        lo, hi = 0.0, args.max_overhead_us
        sims = sim_all(selected_overhead or lo)
        tolerance = args.tpot_tolerance_percent / 100
        if args.step_calibration != "end-to-end":
            overhead = selected_overhead
        elif tpot_error(sims) >= -tolerance:
            overhead = 0.0
        else:
            for _ in range(14):
                mid = (lo + hi) / 2
                sims_mid = sim_all(mid)
                error = tpot_error(sims_mid)
                if abs(error) <= tolerance:
                    hi, sims = mid, sims_mid
                    break
                if error < 0:
                    lo = mid
                else:
                    hi, sims = mid, sims_mid
            overhead = hi
        final_tpot_error = tpot_error(sims)

    # Output delay = a + b * running: least squares on the TTFT residuals.
    xs, ys = [], []
    for (_, _, real, _), sim in zip(runs, sims):
        for s in sim:
            if s["id"] in real:
                xs.append(float(s["first_token_batch"]))
                ys.append(real[s["id"]]["ttft"] - s["ttft"])
    mx, my = statistics.mean(xs), statistics.mean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    slope = max(0.0, sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx) if sxx else 0.0
    intercept = max(0.0, my - slope * mx)
    record = {
        "calibration_runs": [name for name, _, _, _ in runs],
        "arrival_mode": args.arrival_mode, "model": args.model,
        "tpot_tolerance_percent": args.tpot_tolerance_percent,
        "step_overhead_us": overhead,
        "step_calibration": args.step_calibration, "step_evidence": step_evidence,
        "mean_tpot_rel_error_after": final_tpot_error,
        "output_delay_ms": intercept * 1e3,
        "output_delay_per_running_us": slope * 1e6,
        "sim_args": extra,
    }
    out = REPO / args.out_cluster
    out.write_text(json.dumps(base if args.step_calibration == "preserve"
                              else with_overhead(base, overhead, args.step_calibration), indent=4) + "\n")
    record_file = HERE / "sim" / "calibration" / f"{out.stem}.json"
    record_file.parent.mkdir(parents=True, exist_ok=True)
    record_file.write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps(record, indent=1))
    print(
        f"use: --cluster {args.out_cluster} -- {' '.join(extra)} --output_delay_ms {intercept * 1e3:.3f} "
        f"--output_delay_per_running_us {slope * 1e6:.3f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
