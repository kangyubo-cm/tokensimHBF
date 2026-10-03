#!/usr/bin/env python3
"""Simulate every plan that has a real run and tabulate the errors.

    python evaluate.py --real-root runs/qwen3-8b --variant analytical -- --latency_backend analytical
    python evaluate.py --real-root runs/qwen3-8b --variant tables-ragged -- --decode_attention_grouping ragged

For each ``<real-root>/<plan>/real.jsonl`` the plan ``plans/<plan>.jsonl`` is
simulated (run_sim.py, vLLM-aligned cluster ``data/clusters/1_a6000/vllm024_qwen3_8b.json``
unless ``--cluster`` says otherwise) into ``sim/<variant>/<plan>`` and compared.
The summary goes to ``sim/<variant>/summary.json`` and is printed as a table.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from compare_real_sim import assess, load, summarize  # noqa: E402
from runtime_evidence import capacity_alignment, capacity_from_log  # noqa: E402
from measurement_health import summarize_run  # noqa: E402

PYTHON = Path(sys.executable)


def main() -> int:
    argv = sys.argv[1:]
    extra: list[str] = []
    if "--" in argv:
        cut = argv.index("--")
        argv, extra = argv[:cut], argv[cut + 1 :]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--real-root", required=True, type=Path)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--out-root", type=Path, help="separate output directory; keep archived campaigns unchanged")
    ap.add_argument("--cluster", default="data/clusters/1_a6000/vllm024_qwen3_8b.json")
    ap.add_argument("--model", default="data/psla/qwen3-8b.json")
    ap.add_argument("--plans", nargs="*", help="subset of plan names")
    ap.add_argument("--reuse", action="store_true", help="skip simulation when results exist")
    ap.add_argument("--jobs", type=int, default=1, help="simulations run in parallel")
    ap.add_argument("--arrival-mode", choices=["observed", "planned"], default="observed")
    ap.add_argument("--threshold-percent", type=float, default=5.0)
    ap.add_argument("--require-pass", action="store_true", help="exit 2 when any accuracy or sample-completeness check fails")
    args = ap.parse_args(argv)

    out_root = args.out_root.resolve() if args.out_root else HERE / "sim" / args.variant
    real_dirs = [p for p in sorted(args.real_root.iterdir()) if (p / "real.jsonl").exists()
                 and (not args.plans or p.name in args.plans)]

    available = {p.name for p in real_dirs}
    if not real_dirs or (args.plans and set(args.plans) - available):
        raise SystemExit("no matching real runs, or requested plans are missing")
    if args.threshold_percent <= 0:
        raise SystemExit("--threshold-percent must be positive")

    def simulate(real_dir: Path) -> bool:
        sim_dir = out_root / real_dir.name
        if args.reuse and list(sim_dir.glob("requests_*.jsonl")):
            manifest_file = sim_dir / "run_manifest.json"
            manifest = json.loads(manifest_file.read_text()) if manifest_file.exists() else {}
            actual_mode = manifest.get("arrival_mode", "planned")
            if actual_mode != args.arrival_mode:
                print(f"[reuse rejected] {real_dir.name}: saved arrivals are {actual_mode}, requested {args.arrival_mode}")
                return False
            return True
        cmd = [str(PYTHON), str(HERE / "run_sim.py"), "--plan", str(HERE / "plans" / f"{real_dir.name}.jsonl"),
               "--out", str(sim_dir), "--cluster", args.cluster, "--model", args.model]
        if args.arrival_mode == "observed":
            cmd += ["--real-arrivals", str(real_dir / "real.jsonl")]
        cmd += ["--", *extra]
        return subprocess.run(cmd).returncode == 0

    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        ok = dict(zip(real_dirs, pool.map(simulate, real_dirs)))
    summary = {}
    errors = {}
    for real_dir in real_dirs:
        plan = real_dir.name
        if not ok[real_dir]:
            print(f"[sim failed] {plan}")
            errors[plan] = "simulation process failed"
            continue
        sim_file = next((out_root / plan).glob("requests_*.jsonl"))
        try:
            summary[plan] = summarize(load(str(real_dir / "real.jsonl")), load(str(sim_file)), args.threshold_percent / 100)
            # Numerical agreement and measurement qualification are distinct.
            # Missing throttle evidence must not become a claim of clean clocks.
            summary[plan]["measurement_health"] = summarize_run(real_dir)
            evidence_file = real_dir / "runtime_capacity.json"
            if evidence_file.exists():
                evidence = json.loads(evidence_file.read_text())
            elif (real_dir / "vllm_server.log").exists():
                evidence = capacity_from_log(real_dir / "vllm_server.log")
                evidence_file.write_text(json.dumps(evidence, indent=2) + "\n")
            else:
                evidence = None
            if evidence is not None:
                result_file = next((out_root / plan).glob("result_*.json"))
                summary[plan]["runtime_capacity_alignment"] = capacity_alignment(evidence, json.loads(result_file.read_text()))
                summary[plan]["acceptance"] = assess(summary[plan], args.threshold_percent / 100)
        except (ValueError, KeyError) as exc:
            errors[plan] = str(exc)
            print(f"[comparison failed] {plan}: {exc}")
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "summary.json").write_text(json.dumps(summary, indent=1, allow_nan=False) + "\n")
    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "recompare_existing_artifacts" if args.reuse else "fresh_simulations",
        "real_root": str(args.real_root.resolve()), "variant": args.variant,
        "cluster": args.cluster, "model": args.model, "sim_args": extra,
        "arrival_mode": args.arrival_mode,
        "requested_plans": sorted(available), "errors": errors,
        "threshold_percent": args.threshold_percent,
        "passed": not errors and len(summary) == len(real_dirs) and all(r["acceptance"]["passed"] for r in summary.values()),
        "note": "Reusing artifacts does not establish that they were produced by the current source/configuration.",
    }
    (out_root / "evaluation.json").write_text(json.dumps(metadata, indent=2) + "\n")

    header = f"{'plan':28s} {'n':>4s} | {'TTFT mean':>10s} {'p50':>8s} {'p99':>8s} | {'TPOT mean':>10s} {'p50':>8s} {'p99':>8s} | {'E2E mean':>9s} {'tok/s':>7s}"
    print(f"variant {args.variant}  (relative error sim vs real)")
    print(header)
    for plan, rep in summary.items():
        def e(metric, stat):
            value = rep[metric][stat]["rel_err"]
            return f"{value * 100:+7.1f}%" if value is not None else "n/a"
        throughput = rep["output_tok_per_s"]["rel_err"]
        throughput_text = f"{throughput * 100:+6.2f}%" if throughput is not None else "n/a"
        print(
            f"{plan:28s} {rep['matched']:4d} | {e('ttft', 'mean'):>10s} {e('ttft', 'p50'):>8s} {e('ttft', 'p99'):>8s} | "
            f"{e('tpot', 'mean'):>10s} {e('tpot', 'p50'):>8s} {e('tpot', 'p99'):>8s} | {e('e2e', 'mean'):>9s} "
            f"{throughput_text}"
        )
    if errors:
        return 1
    return 2 if args.require_pass and not metadata["passed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
