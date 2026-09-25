"""Build exact M6 text weights and a source-graded CED/Engram candidate."""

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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_deepseek_v41_source_ledger import DTYPE_BYTES, classify


ROOT = Path(__file__).resolve().parents[2]
MODEL_ID = "deepseek-v4.1-flash-fp4"
REVISION = "dba1be0a40aa45a94ad051997016db3960a90277"
CONFIG = ROOT / "data/models/hf_configs/deepseek-v4.1-flash-config.json"
LEDGER = ROOT / "data/memory_systems/hbf_arch_v1/m6_source_rank_residency.json"
SHAPES = ROOT / "data/models/hf_headers/deepseek-v4.1-flash-dba1be0.json.gz"
CONFIG_SHA256 = "8be45ce0476004a3f529fd896115a4a2e800a129ad2d3ec05b16050f52e21879"


def _component_group(category: str) -> tuple[str, str]:
    if category.startswith("engram_table_layer_"):
        return "engram_table", ""
    if category.startswith("compressor_ratio_"):
        return "attention_layers", "compressor"
    return {
        "routed_experts": ("routed_expert", ""),
        "shared_expert": ("shared_expert", "shared_ffn"),
        "router": ("router", "router"),
        "attn_pre": ("attention_layers", "mixer_pre"),
        "attn_post": ("attention_layers", "mixer_post"),
        "attn_core": ("attention_layers", "mixer_core"),
        "indexer_owner": ("attention_layers", "indexer_key"),
        "indexer_query": ("attention_layers", "indexer"),
        "engram_projection_and_gate": ("engram_projection", "engram"),
        "hc_attn": ("per_layer", "mixer_pre"),
        "hc_ffn": ("per_layer", "router"),
        "norm_attn": ("normalization", "mixer_pre"),
        "norm_ffn": ("normalization", "router"),
        "embed.weight": ("token_embedding", ""),
        "head.weight": ("output", ""),
        "final_norm": ("output", ""),
    }[category]


def _fine_source_rows(text: dict, source: dict) -> list[dict]:
    with gzip.open(SHAPES, "rt") as file:
        snapshot = json.load(file)
    if snapshot["source_revision"] != REVISION or len(snapshot["tensors"]) != 96085:
        raise ValueError("M6 fine tensor mapping has the wrong source identity")
    buckets = defaultdict(lambda: {"tensor_count": 0, "global_stored_bytes": 0,
                                  "logical_parameters": 0, "layer_indices": set()})
    total = 0
    for name, spec in snapshot["tensors"].items():
        category, tp_rule, layer = classify(name)
        bytes_ = math.prod(spec["shape"]) * DTYPE_BYTES[spec["dtype"]]
        total += bytes_
        if category == "attention_fixed":
            if ".attn.wo_a." in name or ".attn.wo_b." in name:
                category = "attn_post"
            elif ".attn.attn_sink" in name:
                category = "attn_core"
            else:
                category = "attn_pre"
        elif category == "compressor":
            category = f"compressor_ratio_{text['compress_ratios'][layer]}"
        elif category == "indexer":
            category = ("indexer_owner" if ".attn.indexer.wk." in name
                        or ".attn.indexer.k_norm." in name else "indexer_query")
        elif category == "hyperconnection":
            category = "hc_attn" if ".hc_attn_" in name else "hc_ffn"
        elif category == "normalization":
            category = "norm_attn" if ".attn_norm." in name else "norm_ffn"
        row = buckets[(category, tp_rule, spec["dtype"])]
        row["tensor_count"] += 1
        row["global_stored_bytes"] += bytes_
        row["logical_parameters"] += math.prod(spec["shape"]) * (2 if spec["dtype"] == "I8" else 1)
        if layer is not None:
            row["layer_indices"].add(layer)
    if total != source["checkpoint_bytes"]:
        raise ValueError("M6 fine mapping does not conserve checkpoint bytes")
    return [{"category": category, "tp_rule": tp_rule, "storage_dtype": dtype,
             **{key: sorted(value) if key == "layer_indices" else value
                for key, value in row.items()}}
            for (category, tp_rule, dtype), row in buckets.items()]


def _components(rows: list[dict], text: dict) -> list[dict]:
    buckets: dict[tuple[str, str], dict[str, dict]] = defaultdict(dict)
    for row in rows:
        category = row["category"]
        if category.startswith("excluded_"):
            continue
        buckets[(category, row["tp_rule"])][row["storage_dtype"]] = row
    components = []
    table_rows = dict(zip(text["engram_layer_ids"], text["engram_num_embeddings"]))
    for (category, tp_rule), by_dtype in sorted(buckets.items()):
        remaining = dict(by_dtype)
        if category.startswith("engram_table_layer_"):
            layer = int(category.rsplit("_", 1)[1])
            weight = remaining.pop("F8_E4M3")
            scale = remaining.pop("F8_E8M0")
            if remaining:
                raise ValueError(f"unexpected M6 Engram table dtype {remaining}")
            components.append({
                "name": category + "_fp8_scale", "parameters": weight["logical_parameters"],
                "stored_bytes": weight["global_stored_bytes"] + scale["global_stored_bytes"],
                "scale_bytes": scale["global_stored_bytes"],
                "dtype": "fp8_block", "tp_partition": "row_sharded_ceil",
                "tp_units": table_rows[layer], "pp_partition": "requires_mapping",
                "access_pattern": "engram_table", "layer_indices": [layer],
                "source_id": "official-engram-row-layout",
            })
            continue
        for weight_dtype, scale_dtype, result_dtype in (
            ("I8", "F8_E8M0", "nvfp4"),
            ("F8_E4M3", "F8_E8M0", "fp8_block"),
        ):
            if weight_dtype in remaining:
                weight = remaining.pop(weight_dtype)
                scale = remaining.pop(scale_dtype)
                components.append({
                    "name": re.sub(r"[^a-z0-9]+", "_", category.lower())
                    + f"_{result_dtype}_{tp_rule}",
                    "parameters": weight["logical_parameters"],
                    "stored_bytes": weight["global_stored_bytes"] + scale["global_stored_bytes"],
                    "scale_bytes": scale["global_stored_bytes"],
                    "dtype": result_dtype, "tp_partition": tp_rule,
                    "pp_partition": ("requires_mapping" if category in {"embed.weight", "head.weight"}
                                     else "sharded"),
                    "access_pattern": _component_group(category)[0],
                    **({"access_stage": _component_group(category)[1]}
                       if _component_group(category)[1] else {}),
                    "layer_indices": weight["layer_indices"],
                    "source_id": "official-headers-research-tp",
                })
        for source_dtype, row in remaining.items():
            dtype = {"BF16": "bf16", "F32": "fp32"}.get(source_dtype)
            if dtype is None:
                raise ValueError(f"unpaired M6 tensor dtype {category}/{source_dtype}")
            components.append({
                "name": re.sub(r"[^a-z0-9]+", "_", category.lower())
                + f"_{dtype}_{tp_rule}",
                "parameters": row["logical_parameters"],
                "stored_bytes": row["global_stored_bytes"],
                "dtype": dtype, "tp_partition": tp_rule,
                "pp_partition": ("requires_mapping" if category in {"embed.weight", "head.weight", "final_norm"}
                                 else "sharded"),
                "access_pattern": _component_group(category)[0],
                **({"access_stage": _component_group(category)[1]}
                   if _component_group(category)[1] else {}),
                "layer_indices": row["layer_indices"],
                "source_id": "official-headers-research-tp",
            })
    return components


def _engram_bucket_sizes(config: dict) -> list[list[int]]:
    def is_prime(value: int) -> bool:
        if value < 2:
            return False
        if value % 2 == 0:
            return value == 2
        return all(value % divisor for divisor in range(3, math.isqrt(value) + 1, 2))

    seen: set[int] = set()
    result = []
    for rows in config["engram_num_embeddings"]:
        sizes = []
        for _ in range(config["engram_max_ngram_size"] - 1):
            current = config["engram_vocab_size"] - 1
            for _ in range(config["engram_n_heads"]):
                current += 1
                while current in seen or not is_prime(current):
                    current += 1
                seen.add(current)
                sizes.append(current)
        if sum(sizes) != rows:
            raise ValueError("M6 official Engram prime buckets do not fill the table")
        result.append(sizes)
    return result


def build() -> tuple[dict, dict, dict]:
    if hashlib.sha256(CONFIG.read_bytes()).hexdigest() != CONFIG_SHA256:
        raise ValueError("M6 raw official config snapshot changed")
    config = json.loads(CONFIG.read_text())["text_config"]
    source = json.loads(LEDGER.read_text())
    if source["source_revision"] != REVISION or source["status"] != "source_only_runtime_unsupported":
        raise ValueError("M6 source ledger identity changed")
    components = _components(_fine_source_rows(config, source), config)
    loaded = sum(component["stored_bytes"] for component in components)
    if loaded != source["loaded_text_bytes_global"]:
        raise ValueError("M6 ModelSpec components do not conserve text checkpoint bytes")
    rank = 0
    for component in components:
        if component["tp_partition"] == "row_sharded_ceil":
            rows = component["tp_units"]
            rank += ((rows + 7) // 8) * (component["stored_bytes"] // rows)
        else:
            rank += component["stored_bytes"] // (8 if component["tp_partition"] == "sharded" else 1)
    if rank != source["loaded_text_bytes_max_tp8_rank"]:
        raise ValueError("M6 ModelSpec components do not conserve TP8 rank bytes")
    ratios = config["compress_ratios"][:config["num_hidden_layers"]]
    if len(config["compress_ratios"]) != config["num_hidden_layers"] + config["num_nextn_predict_layers"]:
        raise ValueError("M6 ratio list needs a separate DSpark tail")
    source_root = f"https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/{REVISION}"
    profile = {
        "schema_version": 1, "model_id": MODEL_ID,
        "display_name": "DeepSeek-V4.1-Flash (analytical FP4/Engram candidate)",
        "sources": {
            "official-v41-config": {"grade": "A", "reference": source_root + "/config.json",
                                    "revision": REVISION, "notes": f"Exact local config SHA256 {CONFIG_SHA256}."},
            "official-engram-row-layout": {"grade": "B", "reference": source_root + "/inference/model.py",
                                          "notes": "Two TP-row-sharded FP8 tables; 256 weight+8 scale bytes per row, each rank allocates ceil(rows/TP)."},
            "official-headers-research-tp": {"grade": "D", "reference": source_root + "/model.safetensors.index.json",
                                             "notes": "Global tensor dtypes/shapes are exact from 48 pinned headers; TP8 per-expert repartition is the approved research map rather than official expert-ID placement."},
        },
        "hidden_size": config["hidden_size"], "intermediate_size": config["moe_intermediate_size"],
        "num_layers": config["num_hidden_layers"],
        "num_attention_heads": config["num_attention_heads"],
        "num_key_value_heads": config["num_key_value_heads"],
        "head_dim": config["head_dim"], "vocab_size": config["vocab_size"],
        "max_position_embeddings": config["max_position_embeddings"],
        "tie_word_embeddings": bool(config["tie_word_embeddings"]),
        "activation": "swiglu", "sliding_window": config["sliding_window"],
        "layer_types": ["sliding_attention"] * config["num_hidden_layers"],
        "sparse_attention": {
            "window_size": config["sliding_window"], "compress_ratios": ratios,
            "compressed_dim": config["head_dim"], "indexer_dim": config["index_head_dim"],
            "indexer_topk": config["index_topk"],
            "index_n_heads": config["index_n_heads"],
            "indexer_layers": config["index_source_layer_ids"],
            "kv_source_layers": config["kv_source_layer_ids"],
            "index_cache_source_layers": config["kv_source_layer_ids"],
            "overlap_compressor_layers": [], "indexer_compressor_layers": [],
            "candidate_source_layer": config["candidate_source_layer_id"],
            "candidate_topk_blocks": config["candidate_topk_blocks"],
            "candidate_block_size": config["candidate_block_size"],
            "encoder_layers": 20,
            "compressed_entry_bytes": 288, "indexer_entry_bytes": 68,
            "window_entry_bytes": 528,
            "compressor_state_dtype": "fp32",
            "hyperconnection_streams": config["hc_mult"],
            "sinkhorn_iterations": config["hc_sinkhorn_iters"],
            "q_lora_rank": config["q_lora_rank"], "o_lora_rank": config["o_lora_rank"],
            "o_groups": config["o_groups"],
        },
        "engram": {
            "layer_indices": config["engram_layer_ids"],
            "rows_per_layer": config["engram_num_embeddings"],
            "row_dim": config["engram_head_dim"],
            "scale_bytes_per_row": config["engram_head_dim"] // 32,
            "hashes_per_token_per_layer": (config["engram_max_ngram_size"] - 1)
                                            * config["engram_n_heads"],
            "ngram_sizes": [2, 3, 4], "hash_heads": config["engram_n_heads"],
            "bucket_sizes_by_layer": _engram_bucket_sizes(config),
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
                "num_moe_layers": config["num_hidden_layers"],
                "routing": {"distribution": "uniform", "synthetic_mode": "token_layer_uniform",
                            "seed": 0}},
        "weight_components": components,
        "notes": [
            "A2/A3 TP8 first-round runtime uses analytical CED/CSA2 and finite HBF Engram pages; B200/HBF latency is not measured.",
            "The 43-entry ratio list includes 3 excluded DSpark layers; only its first 40 backbone entries are represented.",
            "Global text includes Engram 202,758,032,400B; TP8 maximum rank weight 64,818,563,336B from row-ceil tables and a research per-expert sharding map.",
            "Main compressed KV 890B/token comes from four owning layers' 288B FP4 latents and 68B FP4 index keys with ratios 2,2,2,1; sliding window, partial state and Engram are extra.",
            "Anonymous trace does not contain real n-gram hashes, expert routes, candidate index scores or image spans. Prefix-on state snapshots remain mandatory later.",
            "Engram synthetic hash values use the source's 48 disjoint prime buckets; candidate/top-k IDs use bounded compact GPU arrays with synthetic affine membership.",
        ],
    }
    psla = {"name": MODEL_ID, "model": MODEL_ID, "qps": 4,
            "distribution": "uniform", "prefill_mean_len": 1024,
            "prefill_range_len": 0, "decode_mean_len": 256,
            "decode_range_len": 0, "decode_len_distribution": "uniform",
            "first_token_latency": {"max": 10, "p50": 2, "p99": 3},
            "decode_token_latency": {"max": 1, "p50": 0.05, "p99": 0.1}}
    audit = {"model_id": MODEL_ID, "source_revision": REVISION,
             "global_text_bytes": loaded, "rank_tp8_max_bytes": rank,
             "component_count": len(components)}
    return profile, psla, audit


def write_runtime_candidates(profile: dict) -> None:
    sys.path.insert(0, str(ROOT))
    from TokenSim.config.model_config import ModelSpec
    from TokenSim.hardware.campaign_memory import MemorySystemProfile

    model = ModelSpec.from_mapping(profile)
    sparse = model.sparse_attention
    cluster_dir = ROOT / "data/clusters/hbf_arch_v1"
    memory_dir = ROOT / "data/memory_systems/hbf_arch_v1"
    for arch, memory_file in (("a2", "a2_b200_hbf_sram_v1.json"),
                              ("a3", "a3_b200_h3_hbm_hbf_v1.json")):
        memory = MemorySystemProfile.from_file(memory_dir / memory_file)
        cluster_file = cluster_dir / f"m6_{arch}_b200_tp8.json"
        cluster = json.loads(cluster_file.read_text())
        if (cluster["parallel_config"]["tensor_parallel_size"] != 8
                or cluster["parallel_config"]["data_parallel_size"] != 1
                or cluster["num_workers"] != 8):
            raise ValueError("M6 runtime candidate requires TP8 x DP1")
        ranks = []
        for rank in range(8):
            rows = []
            for component in model.weight_components:
                rows.append({
                    "tensor_class": component.access_pattern,
                    "tensor": component.name,
                    "global_stored_bytes": component.global_stored_bytes,
                    "rank_stored_bytes": round(component.rank_stored_bytes(8, 1)),
                    "scale_bytes_global": component.scale_bytes,
                    "storage_dtype": component.dtype,
                    "tp_rule": component.tp_partition,
                    "access_stage": component.access_stage,
                    "layer_indices": list(component.layer_indices),
                    "backing_tier": "hbf",
                    "cache_tier": "hbm_cache" if arch == "a3" else "controller_sram",
                    "source_id": component.source_id,
                    "evidence_grade": ("B" if component.access_pattern == "engram_table"
                                       else "D"),
                })
            weight_bytes = sum(row["rank_stored_bytes"] for row in rows)
            if weight_bytes != 64818563336:
                raise ValueError("M6 candidate changed the exact maximum TP8 rank weight bytes")
            for layer, ratio in enumerate(sparse.compress_ratios):
                rows.append({"tensor_class": "local_window_kv", "layer": layer,
                             "rank_bytes_per_request_max": sparse.window_size
                             * sparse.window_entry_bytes,
                             "storage_dtype": "fp8_packed_window",
                             "backing_tier": "hbf", "source_id": "pinned-v41-inference",
                             "evidence_grade": "B"})
                if layer in sparse.kv_source_layers:
                    rows.extend((
                        {"tensor_class": "compressed_kv", "layer": layer,
                         "one_entry_per_tokens": ratio,
                         "rank_bytes_per_completed_entry": sparse.compressed_entry_bytes,
                         "storage_dtype": "fp4_e4m3_scale", "backing_tier": "hbf",
                         "source_id": "pinned-v41-inference", "evidence_grade": "B"},
                        {"tensor_class": "indexer_cache", "layer": layer,
                         "one_entry_per_tokens": ratio,
                         "rank_bytes_per_completed_entry": sparse.indexer_entry_bytes,
                         "storage_dtype": "fp4_ue8m0_scale", "backing_tier": "hbf",
                         "source_id": "pinned-v41-inference", "evidence_grade": "B"},
                    ))
                    if ratio > 1:
                        rows.append({"tensor_class": "compressor_state", "layer": layer,
                                     "rank_bytes_per_request": 2 * ratio
                                     * sparse.compressed_dim * 4,
                                     "storage_dtype": "fp32", "backing_tier": "hbf",
                                     "source_id": "pinned-v41-inference", "evidence_grade": "B"})
            ranks.append({
                "rank_id": rank, "tp_rank": rank, "dp_rank": 0,
                "weight_bytes_max_allocation": weight_bytes,
                "engram_table_bytes_max_allocation": model.engram.max_rank_stored_bytes(8),
                "window_bytes_per_request_max": sparse.local_window_bytes("bf16"),
                "compressor_state_bytes_per_request": sparse.compressor_state_bytes(),
                "compressed_history_bytes_per_token_approx":
                sparse.approximate_history_bytes_per_token("bf16"),
                "rows": rows,
            })
        bundle = {
            "schema_version": "hbf-residency-bundle-v1",
            "status": "local_fixture_passed_manager_review_pending",
            "source_revision": REVISION, "source_model": f"tokensim-hbf/data/models/{MODEL_ID}.yaml",
            "source_cluster": f"tokensim-hbf/data/clusters/hbf_arch_v1/{cluster_file.name}",
            "source_memory_profile": f"tokensim-hbf/data/memory_systems/hbf_arch_v1/{memory_file}",
            "scope": f"M6 {arch.upper()} B200 TP8 x DP1 EP1 prefix-off text-only analytical candidate",
            "hbf_capacity_bytes_per_rank": memory.stacks * memory.media_capacity_bytes_per_stack,
            "near_memory_bytes_per_stack": (memory.hbm_cache_bytes_per_stack
                                            if arch == "a3" else memory.controller_sram_bytes_per_stack),
            "indexer_score_workspace_reserved_bytes_per_stack":
            sparse.score_workspace_bytes_per_stack,
            "ranks": ranks,
            "limitations": [
                "No measured B200/HBF CED, compressor, indexer or Engram kernels.",
                "Anonymous trace has no real n-gram hashes, expert routes or index scores; synthetic locality is grade D.",
                "Compact int32 candidate/top-k IDs replace the reference boolean mask; candidate page occupancy is analytical and selected KV data stream-bypasses the near cache.",
                "Vision and DSpark/MTP are unloaded; prefix-on snapshots are not implemented.",
                "No FTL garbage collection or component energy measurement.",
            ],
        }
        (memory_dir / f"m6_{arch}_tensor_residency.json").write_text(
            json.dumps(bundle, indent=2) + "\n"
        )


def main() -> None:
    profile, psla, audit = build()
    (ROOT / "data/models" / f"{MODEL_ID}.yaml").write_text(
        yaml.safe_dump(profile, sort_keys=False, allow_unicode=True, width=100)
    )
    psla_dir = ROOT / "data/psla/hbf_arch_v1"
    psla_dir.mkdir(parents=True, exist_ok=True)
    (psla_dir / f"{MODEL_ID}.json").write_text(json.dumps(psla, indent=2) + "\n")
    write_runtime_candidates(profile)
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
