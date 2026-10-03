"""Build M3 from the pinned Kimi Linear BF16 safetensors shape headers.

The 60 KiB local shape snapshot contains names, dtypes and shapes only, not
weights. It was read by ranged requests from all 20 official checkpoint
headers at the pinned revision; every indexed tensor must map to one runtime
component. The compressed MLA cache is a vLLM-style serving assumption: the
official Transformers reference expands K/V in its DynamicCache.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[2]
MODEL_ID = "kimi-linear-48b-a3b-bf16"
REVISION = "e1df551a447157d4658b573f9a695d57658590e9"
CONFIG_SHA256 = "a6ac3c2c4b5aa72370f9727f49ffa4432715d20061889acdb37c688be853096e"
SHAPES = ROOT / "data/models/hf_headers/kimi-linear-48b-a3b-e1df551.json.gz"
CONFIG = ROOT / "data/models/hf_configs/kimi-linear-48b-a3b-config.json"
DTYPE_BYTES = {"BF16": 2, "F32": 4}

# (access_pattern, access_stage, TP rule, PP rule, storage dtype)
COMPONENTS = {
    "routed_experts_bf16": ("routed_expert", "", "sharded", "sharded", "bf16"),
    "shared_experts_bf16": ("shared_expert", "shared_ffn", "sharded", "sharded", "bf16"),
    "router_bf16": ("router", "router", "replicated", "sharded", "bf16"),
    "dense_ffn_bf16": ("per_layer", "dense_ffn", "sharded", "sharded", "bf16"),
    "kda_qkv_bf16": ("linear_layers", "mixer_pre", "sharded", "sharded", "bf16"),
    "kda_gate_inputs_bf16": ("linear_layers", "mixer_pre", "replicated", "sharded", "bf16"),
    "kda_gate_outputs_bf16": ("linear_layers", "mixer_pre", "sharded", "sharded", "bf16"),
    "kda_conv_bf16": ("linear_layers", "mixer_pre", "sharded", "sharded", "bf16"),
    "kda_rates_fp32": ("linear_layers", "mixer_pre", "sharded", "sharded", "fp32"),
    "kda_output_bf16": ("linear_layers", "mixer_post", "sharded", "sharded", "bf16"),
    "kda_output_norm_bf16": ("normalization", "mixer_post", "replicated", "sharded", "bf16"),
    "mla_q_kvb_bf16": ("attention_layers", "mixer_pre", "sharded", "sharded", "bf16"),
    "mla_kva_bf16": ("attention_layers", "mixer_pre", "replicated", "sharded", "bf16"),
    "mla_kva_norm_bf16": ("normalization", "mixer_pre", "replicated", "sharded", "bf16"),
    "mla_output_bf16": ("attention_layers", "mixer_post", "sharded", "sharded", "bf16"),
    "mixer_norms_bf16": ("normalization", "mixer_pre", "replicated", "sharded", "bf16"),
    "moe_ffn_norms_bf16": ("normalization", "router", "replicated", "sharded", "bf16"),
    "dense_ffn_norm_bf16": ("normalization", "dense_ffn", "replicated", "sharded", "bf16"),
    "final_norm_bf16": ("output", "", "replicated", "requires_mapping", "bf16"),
    "token_embedding_bf16": ("token_embedding", "", "sharded", "requires_mapping", "bf16"),
    "lm_head_bf16": ("output", "", "sharded", "requires_mapping", "bf16"),
}


def _component_for(name: str, full_layers: set[int], moe_layers: set[int]) -> tuple[str, int | None]:
    if name == "model.embed_tokens.weight":
        return "token_embedding_bf16", None
    if name == "lm_head.weight":
        return "lm_head_bf16", None
    if name == "model.norm.weight":
        return "final_norm_bf16", None
    match = re.fullmatch(r"model\.layers\.(\d+)\.(.+)", name)
    if match is None:
        raise ValueError(f"unmapped Kimi tensor {name}")
    layer = int(match.group(1))
    part = match.group(2)
    if part == "input_layernorm.weight":
        return "mixer_norms_bf16", layer
    if part == "post_attention_layernorm.weight":
        return ("moe_ffn_norms_bf16" if layer in moe_layers
                else "dense_ffn_norm_bf16"), layer
    if part.startswith("mlp."):
        if layer in moe_layers:
            raise ValueError(f"dense FFN on routed layer {layer}")
        return "dense_ffn_bf16", layer
    if part.startswith("block_sparse_moe.experts."):
        if layer not in moe_layers:
            raise ValueError(f"routed expert on dense layer {layer}")
        return "routed_experts_bf16", layer
    if part.startswith("block_sparse_moe.shared_experts."):
        if layer not in moe_layers:
            raise ValueError(f"shared expert on dense layer {layer}")
        return "shared_experts_bf16", layer
    if part.startswith("block_sparse_moe.gate."):
        if layer not in moe_layers:
            raise ValueError(f"router on dense layer {layer}")
        return "router_bf16", layer
    if not part.startswith("self_attn."):
        raise ValueError(f"unmapped Kimi tensor {name}")
    field = part.removeprefix("self_attn.")
    if layer in full_layers:
        if field in {"q_proj.weight", "kv_b_proj.weight"}:
            return "mla_q_kvb_bf16", layer
        if field == "kv_a_proj_with_mqa.weight":
            return "mla_kva_bf16", layer
        if field == "kv_a_layernorm.weight":
            return "mla_kva_norm_bf16", layer
        if field == "o_proj.weight":
            return "mla_output_bf16", layer
    else:
        if field in {"q_proj.weight", "k_proj.weight", "v_proj.weight"}:
            return "kda_qkv_bf16", layer
        if field in {"f_a_proj.weight", "g_a_proj.weight"}:
            return "kda_gate_inputs_bf16", layer
        if field in {"f_b_proj.weight", "g_b_proj.weight", "b_proj.weight"}:
            return "kda_gate_outputs_bf16", layer
        if field in {"q_conv1d.weight", "k_conv1d.weight", "v_conv1d.weight"}:
            return "kda_conv_bf16", layer
        if field in {"A_log", "dt_bias"}:
            return "kda_rates_fp32", layer
        if field == "o_proj.weight":
            return "kda_output_bf16", layer
        if field == "o_norm.weight":
            return "kda_output_norm_bf16", layer
    raise ValueError(f"unmapped Kimi attention tensor {name}")


def build() -> tuple[dict, dict, dict]:
    if hashlib.sha256(CONFIG.read_bytes()).hexdigest() != CONFIG_SHA256:
        raise ValueError("Kimi official config snapshot changed")
    config = json.loads(CONFIG.read_text())
    with gzip.open(SHAPES, "rt") as file:
        snapshot = json.load(file)
    if snapshot["source_revision"] != REVISION:
        raise ValueError("Kimi tensor shapes revision differs from pinned config")
    layers = config["num_hidden_layers"]
    full = {index - 1 for index in config["linear_attn_config"]["full_attn_layers"]}
    linear = {index - 1 for index in config["linear_attn_config"]["kda_layers"]}
    if full | linear != set(range(layers)) or full & linear:
        raise ValueError("Kimi full/KDA layer partition is incomplete")
    moe = set(range(config["first_k_dense_replace"], layers, config["moe_layer_freq"]))
    sums = defaultdict(lambda: {"parameters": 0, "stored_bytes": 0, "tensors": 0, "layers": set()})
    for name, spec in snapshot["tensors"].items():
        component, layer = _component_for(name, full, moe)
        metadata = COMPONENTS[component]
        expected_dtype = "BF16" if metadata[4] == "bf16" else "F32"
        if spec["dtype"] != expected_dtype:
            raise ValueError(f"unexpected Kimi tensor dtype {name}: {spec['dtype']}")
        parameters = math.prod(spec["shape"])
        row = sums[component]
        row["parameters"] += parameters
        row["stored_bytes"] += parameters * DTYPE_BYTES[spec["dtype"]]
        row["tensors"] += 1
        if layer is not None:
            row["layers"].add(layer)
    if set(sums) != set(COMPONENTS):
        raise ValueError(f"missing Kimi component groups: {set(COMPONENTS) - set(sums)}")
    expected_layers = {
        "routed_experts_bf16": moe, "shared_experts_bf16": moe,
        "router_bf16": moe, "dense_ffn_bf16": {0},
        "kda_qkv_bf16": linear, "kda_gate_inputs_bf16": linear,
        "kda_gate_outputs_bf16": linear, "kda_conv_bf16": linear,
        "kda_rates_fp32": linear, "kda_output_bf16": linear,
        "kda_output_norm_bf16": linear,
        "mla_q_kvb_bf16": full, "mla_kva_bf16": full,
        "mla_kva_norm_bf16": full, "mla_output_bf16": full,
        "mixer_norms_bf16": set(range(layers)),
        "moe_ffn_norms_bf16": moe, "dense_ffn_norm_bf16": {0},
    }
    for component, expected in expected_layers.items():
        if sums[component]["layers"] != expected:
            raise ValueError(f"Kimi component {component} is missing expected layer tensors")
    total = sum(row["stored_bytes"] for row in sums.values())
    if total != snapshot["source_index_total_bytes"] or len(snapshot["tensors"]) != 20493:
        raise ValueError("Kimi header and index byte/tensor totals differ")
    components = []
    for name, (pattern, stage, tp, pp, dtype) in COMPONENTS.items():
        row = sums[name]
        component = {
            "name": name, "parameters": row["parameters"], "stored_bytes": row["stored_bytes"],
            "dtype": dtype, "tp_partition": tp, "pp_partition": pp,
            "access_pattern": pattern, "source_id": "runtime-tp-mapping",
        }
        if stage:
            component["access_stage"] = stage
        if row["layers"]:
            component["layer_indices"] = sorted(row["layers"])
        components.append(component)
    source_root = f"https://huggingface.co/moonshotai/Kimi-Linear-48B-A3B-Instruct/blob/{REVISION}"
    linear_config = config["linear_attn_config"]
    layer_types = ["full_attention" if i in full else "linear_attention" for i in range(layers)]
    profile = {
        "schema_version": 1, "model_id": MODEL_ID,
        "display_name": "Kimi-Linear-48B-A3B-Instruct (BF16 compressed-MLA serving)",
        "sources": {
            "official-bf16-config": {
                "grade": "A", "reference": source_root + "/config.json", "revision": REVISION,
                "notes": f"Local exact config snapshot SHA256 {CONFIG_SHA256}.",
            },
            "official-bf16-headers": {
                "grade": "B", "reference": source_root + "/model.safetensors.index.json",
                "notes": (f"Ranged headers of all 20 shards: {len(snapshot['tensors'])} tensor shapes, "
                          f"{total} stored bytes; index SHA256 {snapshot['source_index_sha256']}. "
                          "Local shape-only snapshot data/models/hf_headers/kimi-linear-48b-a3b-e1df551.json.gz."),
            },
            "vllm-compressed-mla": {
                "grade": "C",
                "reference": "https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/models/kimi_linear.py",
                "notes": "Research serving path holds the 576-wide MLA latent per token per layer on every TP rank; transient expanded prefill work remains analytical. The official Transformers DynamicCache expands K/V and is not the serving cache path modeled here.",
            },
            "runtime-tp-mapping": {
                "grade": "C",
                "reference": "https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/models/kimi_linear.py",
                "notes": "Global tensor shapes and BF16/FP32 bytes come from official-bf16-headers; TP2 tensor partition, replicated gate/norm/MLA latent, and expert placement are the explicit serving mapping assessed here.",
            },
            "synthetic-route": {
                "grade": "D", "reference": "TokenSim.moe.routing.ExpertRouting token_layer_uniform",
                "notes": "Independent counter-based uniform top-k keyed by request/token/layer/seed; true Kimi expert routes are unavailable from length-only traces.",
            },
        },
        "hidden_size": config["hidden_size"], "intermediate_size": config["intermediate_size"],
        "num_layers": layers, "num_attention_heads": config["num_attention_heads"],
        "num_key_value_heads": config["num_key_value_heads"],
        "head_dim": config["qk_nope_head_dim"] + config["qk_rope_head_dim"],
        "vocab_size": config["vocab_size"],
        "max_position_embeddings": config["model_max_length"],
        "tie_word_embeddings": bool(config["tie_word_embeddings"]),
        "activation": "swiglu", "layer_types": layer_types,
        "linear_attention": {
            "kind": "kda", "num_k_heads": linear_config["num_heads"],
            "head_k_dim": linear_config["head_dim"],
            "num_v_heads": linear_config["num_heads"],
            "head_v_dim": linear_config["head_dim"],
            "conv_kernel": linear_config["short_conv_kernel_size"],
            "state_dtype": "fp32", "chunk_size": 64,
        },
        "kv_lora_rank": config["kv_lora_rank"], "q_lora_rank": config["q_lora_rank"] or 0,
        "qk_rope_head_dim": config["qk_rope_head_dim"],
        "qk_nope_head_dim": config["qk_nope_head_dim"],
        "v_head_dim": config["v_head_dim"],
        "dtype": "bf16", "activation_dtype": "bf16", "kv_cache_dtype": "bf16",
        "module_dtypes": {
            "attention": "bf16", "gdn_large": "bf16", "gdn_gate": "bf16",
            "routed_expert": "bf16", "shared_expert": "bf16", "router": "fp32",
            "embedding": "bf16", "lm_head": "bf16",
        },
        "shared_expert_intermediate_size": config["moe_intermediate_size"],
        "explicit_shared_expert_runtime": True,
        "shared_expert_output_gate": False,
        "kv_cache_tile_tokens": 1024,
        "moe": {
            "num_experts": config["num_experts"],
            "num_experts_per_tok": config["num_experts_per_token"],
            "moe_intermediate_size": config["moe_intermediate_size"],
            "num_shared_experts": config["num_shared_experts"],
            "num_moe_layers": len(moe),
            "first_k_dense_replace": config["first_k_dense_replace"],
            "moe_layer_freq": config["moe_layer_freq"],
            "routing": {"distribution": "uniform", "synthetic_mode": "token_layer_uniform", "seed": 0},
        },
        "weight_components": components,
        "notes": [
            "BF16 stored text weights are exact from all official shard headers; KDA A_log/dt_bias are FP32.",
            "MLA persistent KV is compressed 512+64 BF16 latent bytes replicated on each TP rank; official Transformers reference's expanded DynamicCache is not used.",
            "KDA matrix state is FP32, value heads TP-sharded; short convolution state is separate BF16.",
            "Router weights are BF16 in the checkpoint; FP32 scoring compute follows the reference cast, with conversion overhead only analytical.",
            "KDA chunk size 64 and compressed MLA execution are serving assumptions, not target-B200 operator measurements.",
            "Cross-request prefix cache is off in this first round; KDA state snapshots are required for prefix-on.",
        ],
    }
    psla = {
        "name": MODEL_ID, "model": MODEL_ID, "qps": 4, "distribution": "uniform",
        "prefill_mean_len": 1024, "prefill_range_len": 0,
        "decode_mean_len": 256, "decode_range_len": 0,
        "decode_len_distribution": "uniform",
        "first_token_latency": {"max": 10, "p50": 2, "p99": 3},
        "decode_token_latency": {"max": 1, "p50": 0.05, "p99": 0.1},
    }
    audit = {
        "model_id": MODEL_ID, "source_revision": REVISION,
        "checkpoint_payload_bytes": snapshot["source_index_total_bytes"],
        "loaded_text_bytes": total, "tensor_count": len(snapshot["tensors"]),
        "component_count": len(components),
        "dtype_bytes": {
            "bf16": sum(row["stored_bytes"] for name, row in sums.items()
                         if COMPONENTS[name][4] == "bf16"),
            "fp32": sum(row["stored_bytes"] for name, row in sums.items()
                         if COMPONENTS[name][4] == "fp32"),
        },
    }
    return profile, psla, audit


def main() -> None:
    profile, psla, audit = build()
    model_path = ROOT / "data/models" / f"{MODEL_ID}.yaml"
    model_path.write_text(yaml.safe_dump(profile, sort_keys=False, allow_unicode=True, width=100))
    psla_dir = ROOT / "data/psla/hbf_arch_v1"
    psla_dir.mkdir(parents=True, exist_ok=True)
    (psla_dir / f"{MODEL_ID}.json").write_text(json.dumps(psla, indent=2) + "\n")
    cluster_dir = ROOT / "data/clusters/hbf_arch_v1"
    memory_dir = ROOT / "data/memory_systems/hbf_arch_v1"
    for architecture, device_id, memory_file in (
        ("a2", "b200_hbf_sram_v1", "a2_b200_hbf_sram_v1.json"),
        ("a3", "b200_h3_hbm_hbf_v1", "a3_b200_h3_hbm_hbf_v1.json"),
    ):
        cluster_file = f"m3_{architecture}_b200_tp2_dp4.json"
        cluster = {
            "num_workers": 8, "topology": "common_fabric_v1",
            "networks": {"fabric": "common_fabric_v1"},
            "parallel_config": {"tensor_parallel_size": 2, "pipeline_parallel_size": 1,
                                "data_parallel_size": 4, "enable_expert_parallel": False},
            "worker_groups": [{"role": "hybrid", "hardware": device_id,
                               "num_workers": 8, "network": "fabric"}],
        }
        (cluster_dir / cluster_file).write_text(json.dumps(cluster, indent=2) + "\n")
        bundle = {
            "schema_version": "hbf-residency-bundle-v1", "source_revision": REVISION,
            "source_model": f"tokensim-hbf/data/models/{MODEL_ID}.yaml",
            "source_psla": f"tokensim-hbf/data/psla/hbf_arch_v1/{MODEL_ID}.json",
            "source_device": f"tokensim-hbf/data/devices/{device_id}.yaml",
            "source_memory_profile": f"tokensim-hbf/data/memory_systems/hbf_arch_v1/{memory_file}",
            "source_cluster": f"tokensim-hbf/data/clusters/hbf_arch_v1/{cluster_file}",
            "scope": f"M3 {architecture.upper()} B200 TP2 x DP4",
            "ranks": [],
        }
        (memory_dir / f"m3_{architecture}_tensor_residency.json").write_text(
            json.dumps(bundle, indent=2) + "\n"
        )
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
