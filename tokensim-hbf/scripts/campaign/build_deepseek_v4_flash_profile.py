"""Source-exact M5 weight and sparse-state ledgers; execution remains gated.

The shape-only snapshot came from ranged reads of 46 official Safetensors
headers at one pinned revision. MTP is excluded from first-round text service.
Per-expert TP4 partition is a declared research mapping, different from the
official inference example's expert-id partition across world ranks.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[2]
MODEL_ID = "deepseek-v4-flash-fp4"
REVISION = "60d8d70770c6776ff598c94bb586a859a38244f1"
CONFIG = ROOT / "data/models/hf_configs/deepseek-v4-flash-config.json"
INFERENCE_CONFIG = ROOT / "data/models/hf_configs/deepseek-v4-flash-inference-config.json"
SHAPES = ROOT / "data/models/hf_headers/deepseek-v4-flash-60d8d7.json.gz"
CONFIG_SHA256 = "b628e63398a645abc711d92207f8737dd8140f7a4ef1e0a5b3616019e0ddd818"
INFERENCE_SHA256 = "6cc6f816ca73a8d38750194e330398e4f6955b4b45f674f7d29c96da14ccb733"
DTYPE_BYTES = {"BF16": 2, "F32": 4, "I64": 8, "I8": 1,
               "F8_E4M3": 1, "F8_E8M0": 1}

# component: access pattern, stage, TP rule, storage dtype. PP=1 in M5.
COMPONENTS = {
    "routed_experts_fp4": ("routed_expert", "", "sharded", "nvfp4"),
    "shared_expert_fp8": ("shared_expert", "shared_ffn", "replicated", "fp8_block"),
    "router_weights_bf16": ("router", "router", "replicated", "bf16"),
    "router_bias_fp32": ("router", "router", "replicated", "fp32"),
    "hash_route_table_i64": ("hash_table", "router", "replicated", "int64"),
    "attn_q_a_fp8": ("attention_layers", "mixer_pre", "replicated", "fp8_block"),
    "attn_q_b_fp8": ("attention_layers", "mixer_pre", "sharded", "fp8_block"),
    "attn_kv_fp8": ("attention_layers", "mixer_pre", "replicated", "fp8_block"),
    "attn_o_a_fp8": ("attention_layers", "mixer_post", "sharded", "fp8_block"),
    "attn_o_b_fp8": ("attention_layers", "mixer_post", "sharded", "fp8_block"),
    "attn_norms_bf16": ("normalization", "mixer_pre", "replicated", "bf16"),
    "attn_sink_fp32": ("attention_layers", "mixer_core", "sharded", "fp32"),
    "compressor_r4_weights_bf16": ("attention_layers", "compressor", "replicated", "bf16"),
    "compressor_r128_weights_bf16": ("attention_layers", "compressor", "replicated", "bf16"),
    "compressor_r4_norm_bf16": ("normalization", "compressor", "replicated", "bf16"),
    "compressor_r128_norm_bf16": ("normalization", "compressor", "replicated", "bf16"),
    "compressor_r4_ape_fp32": ("attention_layers", "compressor", "replicated", "fp32"),
    "compressor_r128_ape_fp32": ("attention_layers", "compressor", "replicated", "fp32"),
    "indexer_q_fp8": ("attention_layers", "indexer", "sharded", "fp8_block"),
    "indexer_score_bf16": ("attention_layers", "indexer", "sharded", "bf16"),
    "indexer_compressor_weights_bf16": ("attention_layers", "indexer", "replicated", "bf16"),
    "indexer_compressor_norm_bf16": ("normalization", "indexer", "replicated", "bf16"),
    "indexer_compressor_ape_fp32": ("attention_layers", "indexer", "replicated", "fp32"),
    "block_norms_bf16": ("normalization", "mixer_pre", "replicated", "bf16"),
    "hc_attn_mixer_fp32": ("per_layer", "mixer_pre", "replicated", "fp32"),
    "hc_ffn_mixer_fp32": ("per_layer", "router", "replicated", "fp32"),
    "embedding_bf16": ("token_embedding", "", "sharded", "bf16"),
    "lm_head_bf16": ("output", "", "sharded", "bf16"),
    "final_norm_bf16": ("output", "", "replicated", "bf16"),
    "final_hc_head_fp32": ("output", "", "replicated", "fp32"),
}


def _component_for(name: str, ratio: tuple[int, ...]) -> tuple[str, int | None]:
    global_parts = {
        "embed.weight": "embedding_bf16",
        "head.weight": "lm_head_bf16",
        "norm.weight": "final_norm_bf16",
        "hc_head_base": "final_hc_head_fp32",
        "hc_head_fn": "final_hc_head_fp32",
        "hc_head_scale": "final_hc_head_fp32",
    }
    if name in global_parts:
        return global_parts[name], None
    match = re.fullmatch(r"layers\.(\d+)\.(.+)", name)
    if match is None:
        raise ValueError(f"unmapped M5 tensor {name}")
    layer, path = int(match.group(1)), match.group(2)
    if layer >= len(ratio):
        raise ValueError(f"M5 tensor layer {layer} exceeds config")
    if path.startswith("ffn.experts."):
        return "routed_experts_fp4", layer
    if path.startswith("ffn.shared_experts."):
        return "shared_expert_fp8", layer
    if path == "ffn.gate.weight":
        return "router_weights_bf16", layer
    if path == "ffn.gate.bias":
        return "router_bias_fp32", layer
    if path == "ffn.gate.tid2eid":
        if layer >= 3:
            raise ValueError("hash router table outside first three layers")
        return "hash_route_table_i64", layer
    if path in {"attn_norm.weight", "ffn_norm.weight"}:
        return "block_norms_bf16", layer
    if path.startswith("hc_attn_"):
        return "hc_attn_mixer_fp32", layer
    if path.startswith("hc_ffn_"):
        return "hc_ffn_mixer_fp32", layer
    if not path.startswith("attn."):
        raise ValueError(f"unmapped M5 layer tensor {name}")
    part = path.removeprefix("attn.")
    fixed = {
        "wq_a": "attn_q_a_fp8", "wq_b": "attn_q_b_fp8",
        "wkv": "attn_kv_fp8", "wo_a": "attn_o_a_fp8", "wo_b": "attn_o_b_fp8",
        "q_norm": "attn_norms_bf16", "kv_norm": "attn_norms_bf16",
        "attn_sink": "attn_sink_fp32",
    }
    base = part.removesuffix(".weight").removesuffix(".scale")
    if base in fixed:
        return fixed[base], layer
    if part.startswith("compressor."):
        if ratio[layer] == 0:
            raise ValueError("compressor tensor on noncompressed M5 layer")
        part = part.removeprefix("compressor.")
        prefix = "compressor_r4_" if ratio[layer] == 4 else "compressor_r128_"
        if part in {"wkv.weight", "wgate.weight"}:
            return prefix + "weights_bf16", layer
        if part == "norm.weight":
            return prefix + "norm_bf16", layer
        if part == "ape":
            return prefix + "ape_fp32", layer
    if part.startswith("indexer."):
        if ratio[layer] != 4:
            raise ValueError("indexer tensor outside ratio-4 M5 layer")
        part = part.removeprefix("indexer.")
        if part.startswith("wq_b."):
            return "indexer_q_fp8", layer
        if part == "weights_proj.weight":
            return "indexer_score_bf16", layer
        if part.startswith("compressor."):
            part = part.removeprefix("compressor.")
            if part in {"wkv.weight", "wgate.weight"}:
                return "indexer_compressor_weights_bf16", layer
            if part == "norm.weight":
                return "indexer_compressor_norm_bf16", layer
            if part == "ape":
                return "indexer_compressor_ape_fp32", layer
    raise ValueError(f"unmapped M5 attention tensor {name}")


def build() -> tuple[dict, dict, dict]:
    if hashlib.sha256(CONFIG.read_bytes()).hexdigest() != CONFIG_SHA256:
        raise ValueError("M5 official config snapshot changed")
    if hashlib.sha256(INFERENCE_CONFIG.read_bytes()).hexdigest() != INFERENCE_SHA256:
        raise ValueError("M5 official inference config snapshot changed")
    config = json.loads(CONFIG.read_text())
    inference = json.loads(INFERENCE_CONFIG.read_text())
    all_ratios = tuple(int(value) for value in config["compress_ratios"])
    if (all_ratios != tuple(inference["compress_ratios"])
            or len(all_ratios) != config["num_hidden_layers"] + config["num_nextn_predict_layers"]
            or any(all_ratios[config["num_hidden_layers"]:])):
        raise ValueError("M5 backbone/MTP compression schedules differ")
    ratio = all_ratios[:config["num_hidden_layers"]]
    with gzip.open(SHAPES, "rt") as file:
        snapshot = json.load(file)
    if snapshot["source_revision"] != REVISION:
        raise ValueError("M5 source revision differs from pinned tensor shapes")
    sums = defaultdict(lambda: {"parameters": 0, "stored_bytes": 0,
                                "scale_bytes": 0, "tensors": 0, "layers": set()})
    excluded_bytes = 0
    excluded_tensors = 0
    for name, spec in snapshot["tensors"].items():
        physical_elements = math.prod(spec["shape"])
        bytes_ = physical_elements * DTYPE_BYTES[spec["dtype"]]
        if name.startswith("mtp."):
            excluded_bytes += bytes_
            excluded_tensors += 1
            continue
        component, layer = _component_for(name, ratio)
        storage_dtype = COMPONENTS[component][3]
        expected = {
            "nvfp4": ("I8", "F8_E8M0"),
            "fp8_block": ("F8_E4M3", "F8_E8M0"),
            "bf16": ("BF16",), "fp32": ("F32",), "int64": ("I64",),
        }[storage_dtype]
        if spec["dtype"] not in expected:
            raise ValueError(f"M5 tensor {name} has unexpected dtype {spec['dtype']}")
        row = sums[component]
        row["stored_bytes"] += bytes_
        row["tensors"] += 1
        if spec["dtype"] == "F8_E8M0":
            row["scale_bytes"] += bytes_
        else:
            row["parameters"] += physical_elements * (2 if spec["dtype"] == "I8" else 1)
        if layer is not None:
            row["layers"].add(layer)
    if set(sums) != set(COMPONENTS):
        raise ValueError(f"missing M5 component groups: {set(COMPONENTS) - set(sums)}")
    loaded = sum(row["stored_bytes"] for row in sums.values())
    if loaded + excluded_bytes != snapshot["source_index_total_bytes"]:
        raise ValueError("M5 runtime plus MTP bytes differ from source index")
    if sum(row["tensors"] for row in sums.values()) + excluded_tensors != len(snapshot["tensors"]):
        raise ValueError("M5 runtime plus MTP tensor count differ from source index")
    layers = config["num_hidden_layers"]
    indexer_layers = [i for i, r in enumerate(ratio) if r == 4]
    components = []
    for name, (pattern, stage, tp, dtype) in COMPONENTS.items():
        row = sums[name]
        component = {
            "name": name, "parameters": row["parameters"],
            "stored_bytes": row["stored_bytes"], "dtype": dtype,
            "tp_partition": tp, "pp_partition": "requires_mapping" if pattern in {"output", "token_embedding"} else "sharded",
            "access_pattern": pattern, "source_id": "tp4-research-layout",
        }
        if row["scale_bytes"]:
            component["scale_bytes"] = row["scale_bytes"]
        if stage:
            component["access_stage"] = stage
        if row["layers"]:
            component["layer_indices"] = sorted(row["layers"])
        components.append(component)
    source = f"https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/{REVISION}"
    profile = {
        "schema_version": 1, "model_id": MODEL_ID,
        "display_name": "DeepSeek-V4-Flash (FP4/FP8 sparse-attention research mapping)",
        "sources": {
            "official-v4-config": {"grade": "A", "reference": source + "/config.json",
                                   "revision": REVISION,
                                   "notes": f"Local exact config SHA256 {CONFIG_SHA256}."},
            "official-v4-headers": {"grade": "B", "reference": source + "/model.safetensors.index.json",
                                    "notes": f"46 ranged shard headers, 69,187 tensors; source index SHA256 {snapshot['source_index_sha256']}. Local gzip contains only names/dtypes/shapes."},
            "official-v4-inference": {"grade": "B", "reference": source + "/inference/model.py",
                                      "notes": f"Inference config SHA256 {INFERENCE_SHA256}; ratio-4 indexer, ratio-128 all-compressed, window128, hash router and HC semantics."},
            "tp4-research-layout": {"grade": "D", "reference": "research/campaigns/hbf_arch_v1/PLAN.md",
                                    "notes": "Approved TP4 DP2 EP1 maps each routed expert over TP4; the published inference example partitions expert IDs across world ranks. Global byte/precision values still come exactly from official headers."},
            "synthetic-access": {"grade": "D", "reference": "research/campaigns/hbf_arch_v1/PLAN.md",
                                 "notes": "Anonymous length/hash trace cannot reproduce true hash-table token IDs, indexer positions or expert scores; deterministic block-hash token identities and uniform selected-page occupancy are analytical assumptions."},
        },
        "hidden_size": config["hidden_size"],
        "intermediate_size": config["moe_intermediate_size"],
        "num_layers": layers, "num_attention_heads": config["num_attention_heads"],
        "num_key_value_heads": config["num_key_value_heads"],
        "head_dim": config["head_dim"], "vocab_size": config["vocab_size"],
        "max_position_embeddings": config["max_position_embeddings"],
        "tie_word_embeddings": bool(config["tie_word_embeddings"]),
        "activation": "swiglu", "sliding_window": config["sliding_window"],
        "layer_types": ["sliding_attention"] * layers,
        "sparse_attention": {
            "window_size": config["sliding_window"], "compress_ratios": list(ratio),
            "compressed_dim": config["head_dim"], "indexer_dim": config["index_head_dim"],
            "indexer_topk": config["index_topk"], "indexer_layers": indexer_layers,
            "compressor_state_dtype": "fp32",
            "hyperconnection_streams": config["hc_mult"],
            "sinkhorn_iterations": config["hc_sinkhorn_iters"],
            "hash_router_layers": config["num_hash_layers"],
            "q_lora_rank": config["q_lora_rank"], "o_lora_rank": config["o_lora_rank"],
            "o_groups": config["o_groups"],
            "selection_policy": "uniform_page_occupancy",
            "score_workspace_bytes_per_stack": 2097152,
        },
        "dtype": "fp8_block", "activation_dtype": "bf16", "kv_cache_dtype": "bf16",
        "module_dtypes": {"attention": "fp8_block", "routed_expert": "nvfp4_a8",
                          "shared_expert": "fp8_block", "router": "fp32",
                          "embedding": "bf16", "lm_head": "bf16"},
        "shared_expert_intermediate_size": config["moe_intermediate_size"],
        "explicit_shared_expert_runtime": True,
        "shared_expert_output_gate": False,
        "shared_expert_tp_partition": "replicated",
        "moe": {"num_experts": config["n_routed_experts"],
                "num_experts_per_tok": config["num_experts_per_tok"],
                "moe_intermediate_size": config["moe_intermediate_size"],
                "num_shared_experts": config["n_shared_experts"],
                "num_moe_layers": layers, "first_k_dense_replace": 0,
                "moe_layer_freq": 1,
                "routing": {"distribution": "uniform", "synthetic_mode": "token_hash_then_uniform",
                            "hash_router_layers": config["num_hash_layers"],
                            "synthetic_vocab_size": config["vocab_size"], "seed": 0}},
        "weight_components": components,
        "notes": [
            "A2/A3 candidate uses separate analytical compressor, indexer, local-window/selected-history attention and HC costs; no standard sliding-window or V3.2 MLA operator table is substituted.",
            "First three layers use a deterministic block-hash-derived synthetic token identity in place of unavailable real token IDs and tid2eid table values; later layers use independent uniform top-k.",
            "MTP payload is excluded; per-expert TP4 sharding is a research deployment map, unlike the source inference example's expert-ID partition.",
            "FP4 expert weights are packed two values per I8 storage byte with F8_E8M0 scales; other FP8, BF16, F32 and I64 modules retain exact header bytes.",
            "Expert storage is packed FP4 with scales, while source fp4_gemm quantizes activations to FP8: W4A8 uses the FP8 throughput ceiling pending a measured B200 kernel, not the W4A4 NVFP4 peak. Indexer FP4 QAT is a separate analytical path.",
            "Source RowParallelLinear/MoE reductions use FP32 payloads; index_score is BF16 at its TP all-reduce before top-k. The full q_len×completed-group rectangle is scored before causal mask; actual query subtiles execute within 2 MiB/stack reserved reusable score/top-k space, including per-subtile collective startup.",
            "BF16-stored compressor/router matrices executing in FP32 use an analytical GEMM/cast proxy. FP32 compressor/indexer partial state touches live rows only; pooling and overlap copy occur on completed groups. Reserved state capacity is not actual near-cache live bytes or HBF writeback.",
            "Source inference buffers use BF16 local/compressed/indexer caches. Newly completed groups are appended before scoring/attention, then fetched from finite near cache or owning-stack HBF on eviction; rectangle score reads include new index keys while attention reads only causally selected compressed groups.",
            "Random selected-page reuse uses deterministic uniform occupancy, not actual index scores or measured B200/HBF behavior. Prefix-on snapshots remain mandatory later.",
        ],
    }
    psla = {"name": MODEL_ID, "model": MODEL_ID, "qps": 4,
            "distribution": "uniform", "prefill_mean_len": 1024,
            "prefill_range_len": 0, "decode_mean_len": 256,
            "decode_range_len": 0, "decode_len_distribution": "uniform",
            "first_token_latency": {"max": 10, "p50": 2, "p99": 3},
            "decode_token_latency": {"max": 1, "p50": 0.05, "p99": 0.1}}
    audit = {"model_id": MODEL_ID, "revision": REVISION,
             "checkpoint_bytes": snapshot["source_index_total_bytes"],
             "excluded_mtp_bytes": excluded_bytes, "loaded_text_bytes": loaded,
             "checkpoint_tensors": len(snapshot["tensors"]),
             "excluded_mtp_tensors": excluded_tensors,
             "loaded_text_tensors": len(snapshot["tensors"]) - excluded_tensors,
             "component_count": len(components),
             "rank_weight_bytes_tp4": sum(
                 round(component["stored_bytes"] / (4 if component["tp_partition"] == "sharded" else 1))
                 for component in components
             )}
    return profile, psla, audit


def main() -> None:
    profile, psla, audit = build()
    (ROOT / "data/models" / f"{MODEL_ID}.yaml").write_text(
        yaml.safe_dump(profile, sort_keys=False, allow_unicode=True, width=100)
    )
    psla_dir = ROOT / "data/psla/hbf_arch_v1"
    psla_dir.mkdir(parents=True, exist_ok=True)
    (psla_dir / f"{MODEL_ID}.json").write_text(json.dumps(psla, indent=2) + "\n")
    cluster_dir = ROOT / "data/clusters/hbf_arch_v1"
    memory_dir = ROOT / "data/memory_systems/hbf_arch_v1"
    sys.path.insert(0, str(ROOT))
    from TokenSim.config.model_config import ModelSpec

    model = ModelSpec.from_mapping(profile)
    sparse = model.sparse_attention
    for arch, device in (("a2", "b200_hbf_sram_v1"),
                         ("a3", "b200_h3_hbm_hbf_v1")):
        memory_file = ("a2_b200_hbf_sram_v1.json" if arch == "a2"
                       else "a3_b200_h3_hbm_hbf_v1.json")
        memory_profile = json.loads((memory_dir / memory_file).read_text())
        cluster_file = f"m5_{arch}_b200_tp4_dp2.json"
        cluster = {"num_workers": 8, "topology": "common_fabric_v1",
                   "networks": {"fabric": "common_fabric_v1"},
                   "parallel_config": {"tensor_parallel_size": 4, "pipeline_parallel_size": 1,
                                       "data_parallel_size": 2,
                                       "enable_expert_parallel": False},
                   "worker_groups": [{"role": "hybrid", "hardware": device,
                                      "num_workers": 8, "network": "fabric"}]}
        (cluster_dir / cluster_file).write_text(
            json.dumps(cluster, indent=2) + "\n")
        ranks = []
        for rank_id in range(8):
            tp_rank = rank_id % 4
            rows = []
            for component in model.weight_components:
                rows.append({
                    "rank_id": rank_id, "tp_rank": tp_rank,
                    "tensor_class": (
                        "expert_weights" if component.access_pattern == "routed_expert"
                        else "shared_expert_weights" if component.access_pattern == "shared_expert"
                        else "token_embedding" if component.access_pattern == "token_embedding"
                        else "router_weights" if component.access_pattern == "router"
                        else "hash_table" if component.access_pattern == "hash_table"
                        else "compressor_weights" if component.access_stage == "compressor"
                        else "indexer_weights" if component.access_stage == "indexer"
                        else "hyperconnection_weights" if component.name.startswith("hc_")
                        else "weights"
                    ),
                    "tensor": component.name, "logical_parameters": component.parameters,
                    "global_stored_bytes": component.global_stored_bytes,
                    "rank_stored_bytes": round(component.rank_stored_bytes(4, 1)),
                    "scale_bytes_global": component.scale_bytes,
                    "storage_dtype": component.dtype,
                    "tp_rule": component.tp_partition, "tp_units": component.tp_units,
                    "access_pattern": component.access_pattern,
                    "access_stage": component.access_stage,
                    "layer_indices": list(component.layer_indices),
                    "backing_tier": "hbf",
                    "cache_tier": "hbm_cache" if arch == "a3" else "controller_sram",
                    "source_id": component.source_id, "evidence_grade": "D",
                })
            for layer, ratio in enumerate(sparse.compress_ratios):
                rows.append({"rank_id": rank_id, "tp_rank": tp_rank,
                             "tensor_class": "local_window_kv", "layer": layer,
                             "window_tokens": sparse.window_size,
                             "rank_stored_bytes_per_request_max": sparse.window_size * sparse.compressed_dim * 2,
                             "storage_dtype": "bf16", "tp_rule": "replicated_latent",
                             "backing_tier": "hbf", "live_interval": "request_arrival_to_completion",
                             "source_id": "official-v4-inference", "evidence_grade": "B"})
                if ratio:
                    rows.append({"rank_id": rank_id, "tp_rank": tp_rank,
                                 "tensor_class": "compressed_kv", "layer": layer,
                                 "one_entry_per_tokens": ratio,
                                 "rank_bytes_per_completed_entry": sparse.compressed_dim * 2,
                                 "storage_dtype": "bf16", "tp_rule": "replicated_latent",
                                 "backing_tier": "hbf", "live_interval": "grows_with_completed_groups",
                                 "source_id": "official-v4-inference", "evidence_grade": "B"})
                    copies = 2 if layer in sparse.indexer_layers else 1
                    compressor_bytes = 2 * (copies * ratio) * (copies * sparse.compressed_dim) * 4
                    rows.append({"rank_id": rank_id, "tp_rank": tp_rank,
                                 "tensor_class": "compressor_state", "layer": layer,
                                 "rank_stored_bytes_per_request": compressor_bytes,
                                 "storage_dtype": "fp32", "tp_rule": "replicated",
                                 "backing_tier": "hbf", "live_interval": "request_arrival_to_completion",
                                 "source_id": "official-v4-inference", "evidence_grade": "B"})
                    if layer in sparse.indexer_layers:
                        rows.append({"rank_id": rank_id, "tp_rank": tp_rank,
                                     "tensor_class": "indexer_cache", "layer": layer,
                                     "one_entry_per_tokens": ratio,
                                     "rank_bytes_per_completed_entry": sparse.indexer_dim * 2,
                                     "storage_dtype": "bf16", "tp_rule": "replicated_latent",
                                     "backing_tier": "hbf", "live_interval": "grows_with_completed_groups",
                                     "source_id": "official-v4-inference", "evidence_grade": "B"})
                        rows.append({"rank_id": rank_id, "tp_rank": tp_rank,
                                     "tensor_class": "indexer_compressor_state", "layer": layer,
                                     "rank_stored_bytes_per_request": 2 * (2 * ratio) * (2 * sparse.indexer_dim) * 4,
                                     "storage_dtype": "fp32", "tp_rule": "replicated",
                                     "backing_tier": "hbf", "live_interval": "request_arrival_to_completion",
                                     "source_id": "official-v4-inference", "evidence_grade": "B"})
            for stack in range(memory_profile["stacks"]):
                rows.append({"rank_id": rank_id, "tp_rank": tp_rank,
                             "tensor_class": "indexer_score_workspace",
                             "tensor": f"stack_{stack}_bounded_score_topk_tile",
                             "rank_reserved_bytes_per_stack": sparse.score_workspace_bytes_per_stack,
                             "cache_tier": "hbm_workspace" if arch == "a3" else "controller_sram",
                             "live_interval": "reused_query_subtile_only",
                             "status": "reserved_peak_temporary_not_persistent_cache",
                             "source_id": "tp4-research-layout", "evidence_grade": "D"})
            ranks.append({"rank_id": rank_id, "tp_rank": tp_rank,
                          "dp_rank": rank_id // 4,
                          "weight_bytes": sum(row["rank_stored_bytes"] for row in rows
                                              if row.get("logical_parameters") is not None),
                          "compressor_state_bytes_per_request": sparse.compressor_state_bytes(),
                          "local_window_bytes_per_request_max": sparse.local_window_bytes("bf16"),
                          "compressed_history_bytes_per_token_approx": sparse.approximate_history_bytes_per_token("bf16"),
                          "activation_workspace_minimum_bytes_per_token": sparse.hyperconnection_streams * model.hidden_size * 2,
                          "indexer_score_workspace_reserved_bytes_per_stack": sparse.score_workspace_bytes_per_stack,
                          "rows": rows})
        bundle = {"schema_version": "hbf-residency-bundle-v1",
                  "status": "local_fixture_passed_manager_review_pending",
                  "source_revision": REVISION,
                  "source_model": f"tokensim-hbf/data/models/{MODEL_ID}.yaml",
                  "source_psla": f"tokensim-hbf/data/psla/hbf_arch_v1/{MODEL_ID}.json",
                  "source_device": f"tokensim-hbf/data/devices/{device}.yaml",
                  "source_memory_profile": f"tokensim-hbf/data/memory_systems/hbf_arch_v1/{memory_file}",
                  "source_cluster": f"tokensim-hbf/data/clusters/hbf_arch_v1/{cluster_file}",
                  "scope": f"M5 {arch.upper()} B200 TP4 x DP2, EP1 research mapping",
                  "near_memory_bytes_per_stack": (memory_profile["hbm_cache_bytes_per_stack"]
                                                  if arch == "a3" else memory_profile["controller_sram_bytes_per_stack"]),
                  "ranks": ranks,
                  "limitations": ["No measured B200/HBF sparse/compressor/indexer kernels; stage costs are analytical.",
                                  "No actual token IDs or indexer scores; synthetic hash/uniform page access is grade D.",
                                  "No prefix-on snapshots, FTL garbage collection or component energy model."]}
        (memory_dir / f"m5_{arch}_tensor_residency.json").write_text(
            json.dumps(bundle, indent=2) + "\n")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
