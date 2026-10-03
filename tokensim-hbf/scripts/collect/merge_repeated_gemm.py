#!/usr/bin/env python3
"""Replace GEMM rows of a package by the median of repeated AIConfigurator passes.

A single long collection can drift (clock, temperature and power state change
over hours; on a power-capped card the same memory-bound shape was measured up
to 8% slower late in a run than in a fresh process). Re-measure the shapes a
model uses in several passes with shuffled order, then merge the medians:

    python scripts/collect/merge_repeated_gemm.py --package data/operator_data/rtx_a6000/vllm \
        --device rtx_a6000 gemm_pass0.txt gemm_pass1.txt gemm_pass2.txt

Inputs are AIConfigurator ``gemm_perf.txt`` files (``latency`` in ms). The
spread between passes is printed; rows keep their own source record.

On a power-capped card pick the statistic by regime. Memory-bound shapes
(decode, ``--max-m 512``) run below the cap at boost clock in serving, and
slower passes were taken while the clock was still held down after
compute-heavy shapes: use ``--statistic min``. Compute-bound shapes run at the
cap in sustained serving; measure them under sustained load and leave them out
of a burst re-measurement (``--max-m``).
"""

from __future__ import annotations

import argparse
import csv
import datetime as _dt
import statistics
from collections import defaultdict
from pathlib import Path

from common import REPO_ROOT  # noqa: F401  (puts the repository on sys.path)

from TokenSim.operator_data.generator import merge_packages  # noqa: E402
from TokenSim.operator_data.package import OperatorDataPackage, PackageMeta, SourceRecord  # noqa: E402

DTYPES = {"bfloat16": "bf16", "float16": "fp16", "fp8": "fp8"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("passes", nargs="+", type=Path)
    ap.add_argument("--package", required=True, type=Path)
    ap.add_argument("--device", required=True)
    ap.add_argument("--backend", default="vllm")
    ap.add_argument("--operator", default="")
    ap.add_argument("--statistic", choices=["median", "min"], default="median")
    ap.add_argument("--max-m", type=int, default=0, help="only replace rows with m <= this (0 = all)")
    args = ap.parse_args()

    samples: dict[tuple, list[float]] = defaultdict(list)
    versions = set()
    for path in args.passes:
        with path.open() as f:
            for row in csv.DictReader(f):
                key = (DTYPES.get(row["gemm_dtype"], row["gemm_dtype"]), int(row["m"]), int(row["n"]), int(row["k"]))
                samples[key].append(float(row["latency"]) * 1000.0)
                versions.add(row.get("version", ""))
    spreads = []
    rows = []
    source_id = f"aiconfigurator-collector:{args.device}:gemm:{args.backend}:{args.statistic}-of-{len(args.passes)}"
    for (dtype, m, n, k), values in sorted(samples.items()):
        if args.max_m and m > args.max_m:
            continue
        median = statistics.median(values)
        spreads.append((max(values) - min(values)) / median)
        value = min(values) if args.statistic == "min" else median
        rows.append({"dtype": dtype, "m": m, "n": n, "k": k, "latency_us": value, "source_id": source_id})
    spreads.sort()
    print(f"{len(rows)} shapes; spread between passes: median {spreads[len(spreads) // 2] * 100:.1f}%, "
          f"p90 {spreads[int(0.9 * len(spreads))] * 100:.1f}%, max {spreads[-1] * 100:.1f}%")
    source = SourceRecord(
        source_id=source_id, grade="A", method="measured",
        reference="AIConfigurator collector/vllm/collect_gemm.run_gemm; scripts/collect/merge_repeated_gemm.py",
        notes=(f"{args.statistic} of {len(args.passes)} passes in shuffled order (vLLM {', '.join(sorted(versions))})"
               + (f", rows with m <= {args.max_m}" if args.max_m else "") + "; "
               f"replaces the single-pass rows of these shapes; merged {_dt.date.today().isoformat()} "
               f"by {args.operator or 'unknown'}"),
        device=args.device, backend=args.backend,
    )
    meta = PackageMeta(dataset_version=f"{args.device}-{args.backend}-gemm-median-{_dt.date.today().isoformat()}",
                       device_id=args.device, backend=args.backend, sources={source_id: source},
                       notes="GEMM rows re-measured in repeated passes.")
    new = OperatorDataPackage.from_rows(meta, {"gemm": rows})
    merged = merge_packages(OperatorDataPackage.load(args.package), new, prefer="extra")
    merged.write(args.package)
    print(f"merged {len(rows)} gemm rows into {args.package}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
