"""Exact first-round M6 checkpoint-byte ledger without claiming runtime support.

All 48 pinned shard headers are represented by the shape-only gzip snapshot.
The official inference implementation supplies Engram ceil-row sharding and
attention projection rules. Routed experts follow the approved TP8/EP1
research repartition, which differs from the official expert-ID split.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import re
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SHAPES = ROOT / "data/models/hf_headers/deepseek-v4.1-flash-dba1be0.json.gz"
CONFIG = ROOT / "data/models/hf_configs/deepseek-v4.1-flash-config.json"
REVISION = "dba1be0a40aa45a94ad051997016db3960a90277"
CONFIG_SHA256 = "8be45ce0476004a3f529fd896115a4a2e800a129ad2d3ec05b16050f52e21879"
DTYPE_BYTES = {"I8": 1, "F8_E8M0": 1, "F8_E4M3": 1, "BF16": 2, "F32": 4}
EXCLUDED = ("vision.", "aligner.", "mtp.")
IMAGE_MARKERS = {"image_start", "image_end", "image_newline"}


def classify(name: str) -> tuple[str, str, int | None]:
    if name.startswith(EXCLUDED):
        return "excluded_" + name.split(".", 1)[0], "excluded", None
    if name in IMAGE_MARKERS:
        return "excluded_image_markers", "excluded", None
    if name in {"embed.weight", "head.weight"}:
        return name, "sharded", None
    if name == "norm.weight":
        return "final_norm", "replicated", None
    match = re.fullmatch(r"layers\.(\d+)\.(.+)", name)
    if match is None:
        raise ValueError(f"unknown M6 tensor {name}")
    layer = int(match.group(1))
    path = match.group(2)
    if path.startswith("engram.embed."):
        return f"engram_table_layer_{layer}", "row_sharded_ceil", layer
    if path.startswith("engram."):
        return "engram_projection_and_gate", "replicated", layer
    if path.startswith("ffn.experts."):
        return "routed_experts", "sharded", layer
    if path.startswith("ffn.shared_experts."):
        return "shared_expert", "replicated", layer
    if path.startswith("ffn.gate."):
        return "router", "replicated", layer
    if path.startswith("attn.compressor."):
        return "compressor", "replicated", layer
    if path.startswith("attn.indexer."):
        rule = ("sharded" if path.startswith(("attn.indexer.wq_b.",
                                              "attn.indexer.weights_proj.")) else "replicated")
        return "indexer", rule, layer
    if path.startswith("attn."):
        rule = ("sharded" if path.startswith(("attn.wq_b.", "attn.wo_a.",
                                              "attn.wo_b.", "attn.attn_sink")) else "replicated")
        return "attention_fixed", rule, layer
    if path.startswith("hc_"):
        return "hyperconnection", "replicated", layer
    if path in {"attn_norm.weight", "ffn_norm.weight"}:
        return "normalization", "replicated", layer
    raise ValueError(f"unknown M6 layer tensor {name}")


def build() -> dict:
    if hashlib.sha256(CONFIG.read_bytes()).hexdigest() != CONFIG_SHA256:
        raise ValueError("M6 official config snapshot changed")
    config = json.loads(CONFIG.read_text())["text_config"]
    with gzip.open(SHAPES, "rt") as file:
        snapshot = json.load(file)
    if snapshot["source_revision"] != REVISION or len(snapshot["tensors"]) != 96085:
        raise ValueError("M6 tensor-shape revision/count mismatch")
    rows = defaultdict(lambda: {"tensor_count": 0, "global_stored_bytes": 0,
                                "logical_parameters": 0, "layers": set()})
    for name, spec in snapshot["tensors"].items():
        category, tp_rule, layer = classify(name)
        physical_elements = math.prod(spec["shape"])
        bytes_ = physical_elements * DTYPE_BYTES[spec["dtype"]]
        key = (category, tp_rule, spec["dtype"])
        row = rows[key]
        row["tensor_count"] += 1
        row["global_stored_bytes"] += bytes_
        row["logical_parameters"] += physical_elements * (2 if spec["dtype"] == "I8" else 1)
        if layer is not None:
            row["layers"].add(layer)
    if sum(row["global_stored_bytes"] for row in rows.values()) != snapshot["source_index_total_bytes"]:
        raise ValueError("M6 tensor-header bytes differ from official index")
    excluded = sum(row["global_stored_bytes"] for (category, _, _), row in rows.items()
                   if category.startswith("excluded_"))
    loaded = snapshot["source_index_total_bytes"] - excluded
    table_rows = dict(zip(config["engram_layer_ids"], config["engram_num_embeddings"]))
    ledger_rows = []
    for (category, tp_rule, dtype), row in sorted(rows.items()):
        global_bytes = row["global_stored_bytes"]
        if tp_rule == "row_sharded_ceil":
            layer = next(iter(row["layers"]))
            source_rows = table_rows[layer]
            # Weight and scale are separate dtype groups, each with its own
            # exact bytes-per-row. Ceil allocation pads the last rank.
            if global_bytes % source_rows:
                raise ValueError(f"M6 Engram table {layer} has nonintegral row width")
            rank_bytes = ((source_rows + 7) // 8) * (global_bytes // source_rows)
        elif tp_rule == "sharded":
            if global_bytes % 8:
                raise ValueError(f"M6 {category}/{dtype} is not exactly TP8-shardable")
            rank_bytes = global_bytes // 8
        elif tp_rule == "replicated":
            rank_bytes = global_bytes
        else:
            rank_bytes = 0
        ledger_rows.append({
            "category": category, "storage_dtype": dtype, "tp_rule": tp_rule,
            "tensor_count": row["tensor_count"],
            "logical_parameters": row["logical_parameters"],
            "global_stored_bytes": global_bytes,
            "rank_stored_bytes_tp8": rank_bytes,
            "layer_indices": sorted(row["layers"]),
            "source_revision": REVISION,
            "evidence_grade": ("B" if tp_rule in {"replicated", "row_sharded_ceil"}
                               else "D"),
        })
    rank_total = sum(row["rank_stored_bytes_tp8"] for row in ledger_rows
                     if not row["category"].startswith("excluded_"))
    engram_global = sum(row["global_stored_bytes"] for row in ledger_rows
                        if row["category"].startswith("engram_table"))
    engram_rank = sum(row["rank_stored_bytes_tp8"] for row in ledger_rows
                      if row["category"].startswith("engram_table"))
    if (loaded != 501382611408 or excluded != 8903411592
            or engram_global != 202758032400 or engram_rank != 25344754248):
        raise ValueError("M6 source totals differ from independent audit")
    return {
        "schema_version": "m6-source-residency-v1",
        "status": "source_only_runtime_unsupported",
        "model_id": "deepseek-v4.1-flash",
        "source_revision": REVISION,
        "source_index_sha256": snapshot["source_index_sha256"],
        "checkpoint_bytes": snapshot["source_index_total_bytes"],
        "checkpoint_tensors": len(snapshot["tensors"]),
        "excluded_nontext_bytes": excluded,
        "loaded_text_bytes_global": loaded,
        "engram_table_bytes_global": engram_global,
        "engram_table_bytes_max_tp8_rank": engram_rank,
        "loaded_text_bytes_max_tp8_rank": rank_total,
        "tp_mapping": "TP8xDP1_EP1_research_routed_expert_repartition; Engram source row shards",
        "rows": ledger_rows,
        "limitations": [
            "No M6 CED/CSA2/Engram HBF runtime or measured kernel path exists yet.",
            "Image-specific router bias remains checkpoint-resident with text-layer weights but is inactive for text-only tokens.",
            "TP8 expert sharding is the approved research map; official inference code partitions expert IDs.",
            "No real token IDs/indexer scores/Engram n-gram locality in anonymous traces.",
        ],
    }


def main() -> None:
    bundle = build()
    dest = ROOT / "data/memory_systems/hbf_arch_v1/m6_source_rank_residency.json"
    dest.write_text(json.dumps(bundle, indent=2) + "\n")
    print(json.dumps({key: value for key, value in bundle.items()
                      if key not in {"rows", "limitations"}}, indent=2))


if __name__ == "__main__":
    main()
