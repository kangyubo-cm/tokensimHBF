#!/usr/bin/env python3
"""Import serving-graph attention measurements into a separate operator package."""
import argparse
from dataclasses import replace
import json
import math
from pathlib import Path

from TokenSim.operator_data.package import OperatorDataPackage, SourceRecord


def replace_measured_regions(rows, geometry, measurements):
    """Do not interpolate new capture timings through older protocol rows."""
    ranges = {}
    for row in measurements:
        b, c = row["batch_size"], row["context_len"]
        lo, hi = ranges.get(b, (c, c))
        ranges[b] = min(lo, c), max(hi, c)
    return [dict(row) for row in rows if not (
        all(row.get(k) == v for k, v in geometry.items())
        and row["batch_size"] in ranges
        and ranges[row["batch_size"]][0] <= row["context_len"] <= ranges[row["batch_size"]][1]
    )]


def unsplit_wave_partition(data):
    """Keep FA2 unsplit ratios on the same side of active-grid wave jumps.

    Empty graph-padding rows have no KV to scan. For the unsplit single-query
    launch the active grid is B * KV_heads * packed_query_tiles. A ratio to a
    uniform baseline cannot cross a wave boundary where that baseline jumps.
    This labels measurement groups, not a universal cycle/occupancy model.
    """
    sms = int(data["num_sms"])
    geometry = data["geometry"]
    if sms < 1 or "flash-attention" not in data.get("heuristic_source", ""):
        raise ValueError("active-wave partition requires an identified FA2 measurement protocol")
    kv_heads = int(geometry["num_kv_heads"])
    query_tiles = math.ceil((int(geometry["num_heads"]) / kv_heads) / 64)
    groups = {}
    for batch, regime in data["batch_regimes"].items():
        groups[batch] = (f"{regime}:active_waves{math.ceil(int(batch) * kv_heads * query_tiles / sms)}"
                         if regime == "split1" else regime)
    rows = [{**r, "refined_regime": groups[str(r["batch"])]} for r in data["ragged"]]
    return groups, rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-package", type=Path, required=True)
    ap.add_argument("--measurements", type=Path, required=True)
    ap.add_argument("--out-package", type=Path, required=True)
    ap.add_argument("--backend", required=True)
    ap.add_argument("--partition-unsplit-waves", action="store_true",
                    help="partition FA2 unsplit ragged ratios by active-grid wave boundary")
    args = ap.parse_args()
    if args.base_package.resolve() == args.out_package.resolve():
        ap.error("preserve the base package; choose a separate output")
    original = OperatorDataPackage.load(args.base_package)
    data = json.loads(args.measurements.read_text())
    if data["failures"]:
        ap.error("measurement run has failures; resolve them before import")
    geometry = data["geometry"]
    source_id = f"measured:{original.device_id}:serving-graph-attention"
    profile_source_id = f"derived:{original.device_id}:serving-ragged-profile"
    sources = dict(original.meta.sources)
    sources[source_id] = SourceRecord(
        source_id=source_id, grade="A", method="measured", reference=str(args.measurements),
        notes=("FlashAttention 2, bf16; serving full-graph scalar context and padded empty rows; "
               f"capture context {data['capture_max_seq_len']}; {data['environment']}"),
        device=original.device_id, backend=args.backend,
    )
    sources[profile_source_id] = SourceRecord(
        source_id=profile_source_id, grade="C", method="measured", reference=str(args.measurements),
        notes="Local interpolation of independent synthetic ragged/uniform ratios, partitioned by split regime with optional derived active-grid wave refinement and explicit coarse fallback; no end-to-end trace target fitted.",
        device=original.device_id, backend=args.backend,
    )
    keys = (*geometry, "batch_size", "context_len")
    retained = replace_measured_regions(original.tables["generation_attention"], geometry, data["uniform"])
    table = {tuple(row[k] for k in keys): row for row in retained}
    for measured in data["uniform"]:
        row = {**geometry, "batch_size": measured["batch_size"], "context_len": measured["context_len"],
               "latency_us": measured["latency_us"], "source_id": source_id,
               "kernel": f"vllm_fa2_graph_{measured['regime']}_padded{measured['padded_batch']}"}
        table[tuple(row[k] for k in keys)] = row
    tables = dict(original.tables)
    tables["generation_attention"] = list(table.values())
    refined_regimes, ragged_rows = (unsplit_wave_partition(data) if args.partition_unsplit_waves
                                   else ({}, data["ragged"]))
    profile = {
        "schema_version": 1, "source_id": profile_source_id,
        "geometry": {**geometry, "cuda_graph_sizes": data["cuda_graph_sizes"]},
        "feature_weights": [2, 0.25, 2, 1], "neighbors": 4, "distance_epsilon": 0.05,
        "quantization": [1, 128, 0.05, 0.05], "max_context": data["capture_max_seq_len"],
        "batch_regimes": data["batch_regimes"], "measurements": ragged_rows,
        "refined_batch_regimes": refined_regimes,
        "partition": "fa2_hierarchical_unsplit_active_grid_waves" if args.partition_unsplit_waves else "split_count",
    }
    extra = dict(original.meta.extra)
    extra.update({
        "attention_dispatch_by_query_length": True,
        "lookup_policy": {"axis_scale_override": {"generation_attention": "linear"}},
        "ragged_attention_profile": {"file": "ragged_attention_profile.json", "source_id": profile_source_id},
        "runtime_requirements": {"cuda_graph_sizes": data["cuda_graph_sizes"],
                                 "max_sequence_length": data["capture_max_seq_len"]},
    })
    meta = replace(original.meta, backend=args.backend,
                   dataset_version=original.dataset_version + ("+fa2-hierarchical-active-waves" if args.partition_unsplit_waves else "+serving-graph-attention-20260924"),
                   sources=sources, extra=extra,
                   notes=original.meta.notes + "\nServing-graph attention replaces the standalone measurement protocol at the measured points.")
    package = OperatorDataPackage.from_rows(meta, tables, analysis=original.analysis)
    package.write(args.out_package)
    (args.out_package / "ragged_attention_profile.json").write_text(json.dumps(profile, indent=1) + "\n")
    print("wrote", args.out_package, "uniform measurements", len(data["uniform"]),
          "ragged measurements", len(data["ragged"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
