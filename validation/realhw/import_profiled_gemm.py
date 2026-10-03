#!/usr/bin/env python3
"""Import directly measured GEMMs from validated homogeneous dense-model traces.

The dependent QKV/O/up/down order is checked against the model layer count.
Split-K reduction kernels are folded into their GEMM. LM-head dimensions are
read from profiler CPU/CUDA correlation IDs, not inferred from a trace name.
"""
import argparse
from collections import defaultdict
from dataclasses import replace
import gzip
import json
from pathlib import Path
import shutil
import statistics
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1] / "tokensim-hbf"
sys.path.insert(0, str(REPO))
from kernel_breakdown import classify
from TokenSim.hardware import HardwareContext
from TokenSim.operator_data.package import OperatorDataPackage, SourceRecord


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--profiles", type=Path, nargs="+", required=True)
    ap.add_argument("--base-package", type=Path, required=True)
    ap.add_argument("--out-package", type=Path, required=True)
    ap.add_argument("--backend", required=True)
    args = ap.parse_args()
    if args.base_package.resolve() == args.out_package.resolve():
        ap.error("preserve the base package")
    model = HardwareContext.load(REPO / "data").model(args.model)
    if (model.is_mla or model.is_moe or model.mixer_counts().get("full_attention") != model.num_layers
            or model.ffn_counts().get("dense") != model.num_layers or model.dtype not in {"bf16", "fp16"}):
        ap.error("trace-order import currently supports homogeneous non-quantized dense full-attention models at TP1")
    h, inter = model.hidden_size, model.intermediate_size
    q = model.num_attention_heads * model.head_dim
    kv = model.num_key_value_heads * model.head_dim
    projections = [(q + 2 * kv, h), (h, q), (model.ffn_projection_count * inter, h), (h, inter)]
    measurements = defaultdict(list)
    files, rejected = [], []
    for directory in args.profiles:
        for path in sorted(directory.glob("*.pt.trace.json.gz")):
            events = json.load(gzip.open(path))["traceEvents"]
            cpu_shapes = {e.get("args", {}).get("External id"): e.get("args", {}).get("Input Dims")
                          for e in events if e.get("name") == "aten::mm"}
            kernels = sorted((e for e in events if e.get("cat") == "kernel"), key=lambda e: e["ts"])
            starts = [i for i, e in enumerate(kernels) if "_compute_slot_mappings" in e["name"]]
            accepted = 0
            for a, b in zip(starts, starts[1:]):
                chunk = kernels[a:b]
                cache = next((e for e in chunk if "reshape_and_cache_flash_kernel" in e["name"]), None)
                folded = []
                for event in chunk:
                    if classify(event["name"]) != "gemm":
                        continue
                    if "splitkreduce" in event["name"].lower() and folded:
                        folded[-1][1] += event["dur"]
                    else:
                        folded.append([event, event["dur"]])
                if cache is None or len(folded) != model.num_layers * 4 + 1:
                    rejected.append({"file": path.name, "kernel_start": a, "gemms": len(folded)})
                    continue
                dims = cpu_shapes.get(folded[-1][0].get("args", {}).get("External id"))
                if not dims or len(dims) != 2 or dims[1] != [h, model.vocab_size]:
                    rejected.append({"file": path.name, "kernel_start": a, "head_shape": dims})
                    continue
                tokens = int(cache["args"]["grid"][0])
                for role, (n, k) in enumerate(projections):
                    per_step_mean = statistics.mean(folded[4 * layer + role][1] for layer in range(model.num_layers))
                    measurements[(model.dtype, tokens, n, k)].append(per_step_mean)
                measurements[(model.dtype, int(dims[0][0]), model.vocab_size, h)].append(folded[-1][1])
                accepted += 1
            files.append({"path": str(path), "accepted_steps": accepted})
    if not measurements:
        ap.error("no trace passed the projection-order and shape checks")
    base = OperatorDataPackage.load(args.base_package)
    source_id = f"measured:{base.device_id}:in-engine-gemm"
    sources = dict(base.meta.sources)
    sources[source_id] = SourceRecord(
        source_id=source_id, grade="A", method="measured",
        reference="; ".join(str(p) for p in args.profiles),
        notes=f"GPU kernel durations inside {model.model_id} TP1: per-step mean across equivalent layers, median across recorded steps; split-K reduction included; no latency target fitted.",
        device=base.device_id, backend=args.backend,
    )
    table = {(r["dtype"], r["m"], r["n"], r["k"]): dict(r) for r in base.tables["gemm"]}
    records = []
    for (dtype, m, n, k), samples in sorted(measurements.items()):
        row = {"dtype": dtype, "m": m, "n": n, "k": k, "latency_us": statistics.median(samples),
               "source_id": source_id, "kernel": "profiled-vllm-gemm-including-splitk-reduction"}
        table[(dtype, m, n, k)] = row
        records.append({**row, "steps": len(samples), "min_us": min(samples), "max_us": max(samples)})
    tables = dict(base.tables)
    tables["gemm"] = list(table.values())
    meta = replace(base.meta, backend=args.backend, sources=sources,
                   dataset_version=base.dataset_version + "+profiled-gemm-20260924")
    OperatorDataPackage.from_rows(meta, tables, analysis=base.analysis).write(args.out_package)
    extra_profile = base.meta.extra.get("ragged_attention_profile")
    if extra_profile:
        shutil.copy2(base.root / extra_profile["file"], args.out_package / extra_profile["file"])
    (args.out_package / "gemm_profile_import.json").write_text(json.dumps(
        {"model": args.model, "files": files, "rejected_steps": rejected, "measurements": records}, indent=1) + "\n")
    print("imported", len(records), "GEMM points from", sum(f["accepted_steps"] for f in files),
          "validated steps; rejected", len(rejected))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
