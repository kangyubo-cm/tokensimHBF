"""Build text-only Qwen3.5-MoE FP8 research profiles from pinned configs.

The safetensors index contains checkpoint payload from vision and MTP too.
Those modules are not executed in the first text-only campaign. The explicit
component ledger below describes loaded text weights and 128x128 FP8 scales;
the difference from total checkpoint bytes is reported, not silently loaded.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[2]
MODELS = (
    {
        "name": "Qwen3.5-35B-A3B-FP8",
        "id": "qwen3.5-35b-a3b-fp8",
        "config": "qwen3.5-35b-a3b-fp8-config.json",
        "revision": "9d1823d2dee688a6b25e77009dc727688c44936e",
        "index_total_bytes": 37454799072,
        "index_sha256": "f92cc3d3a875af1377b94976749a5aea72b9a43ff933911c4af2181ccd14e5d9",
    },
    {
        "name": "Qwen3.5-397B-A17B-FP8",
        "id": "qwen3.5-397b-a17b-fp8",
        "config": "qwen3.5-397b-a17b-fp8-config.json",
        "revision": "ea5b4f81096f3901c91dea97f81324302495781d",
        "index_total_bytes": 406125181280,
        "index_sha256": "e4abd74eaf2011df705c09c802537c5a2b4c6bcdd1906b26ef98a369c2a97b4f",
    },
)


def _scale_bytes(rows: int, columns: int) -> int:
    return math.ceil(rows / 128) * math.ceil(columns / 128) * 4


def _component(
    name: str, params: int, dtype: str, tp_partition: str,
    access_pattern: str, layers: list[int] | None = None,
    *, scale_bytes: int = 0, tp_units: int | None = None, access_stage: str = "",
    pp_partition: str = "sharded", source_id: str = "analytic-shape",
) -> dict:
    result = {
        "name": name, "parameters": params, "dtype": dtype,
        "tp_partition": tp_partition, "pp_partition": pp_partition,
        "access_pattern": access_pattern, "source_id": source_id,
    }
    if scale_bytes:
        result["scale_bytes"] = scale_bytes
    if tp_units is not None:
        result["tp_units"] = tp_units
    if layers is not None:
        result["layer_indices"] = layers
    if access_stage:
        result["access_stage"] = access_stage
    return result


def build(item: dict) -> tuple[dict, dict, dict]:
    config = json.loads((ROOT / "data" / "models" / "hf_configs" / item["config"]).read_text())
    text = config["text_config"]
    layers = text["num_hidden_layers"]
    layer_types = list(text["layer_types"])
    full = [i for i, kind in enumerate(layer_types) if kind == "full_attention"]
    linear = [i for i, kind in enumerate(layer_types) if kind == "linear_attention"]
    if len(full) + len(linear) != layers:
        raise ValueError("unsupported Qwen3.5 layer layout")
    H = text["hidden_size"]
    I = text["moe_intermediate_size"]
    E = text["num_experts"]
    Vocab = text["vocab_size"]
    q_heads = text["num_attention_heads"]
    kv_heads = text["num_key_value_heads"]
    head_dim = text["head_dim"]
    Q = q_heads * head_dim
    KV = kv_heads * head_dim
    k_heads = text["linear_num_key_heads"]
    v_heads = text["linear_num_value_heads"]
    key_dim = text["linear_key_head_dim"]
    value_dim = text["linear_value_head_dim"]
    K = k_heads * key_dim
    Val = v_heads * value_dim
    conv = text["linear_conv_kernel_dim"]
    all_layers = list(range(layers))
    scale_expert = _scale_bytes(H, I)
    scale_attention_kv = 2 * _scale_bytes(KV, H)
    scale_gdn_pre = _scale_bytes(2 * K + Val, H) + _scale_bytes(Val, H)
    components = [
        _component("routed_experts_fp8", layers * E * 3 * H * I, "fp8_block", "sharded",
                   "routed_expert", all_layers,
                   scale_bytes=layers * E * 3 * scale_expert, source_id="official-fp8-index"),
        _component("shared_expert_fp8", layers * 3 * H * I, "fp8_block", "sharded",
                   "shared_expert", all_layers,
                   scale_bytes=layers * 3 * scale_expert, source_id="official-fp8-index",
                   access_stage="shared_ffn"),
        _component("attention_query_fp8", len(full) * 2 * H * Q,
                   "fp8_block", "sharded", "attention_layers", full,
                   scale_bytes=len(full) * _scale_bytes(2 * Q, H),
                   source_id="official-fp8-index", access_stage="mixer_pre"),
        _component("attention_output_fp8", len(full) * H * Q,
                   "fp8_block", "sharded", "attention_layers", full,
                   scale_bytes=len(full) * _scale_bytes(H, Q),
                   source_id="official-fp8-index", access_stage="mixer_post"),
        _component("attention_kv_fp8", len(full) * 2 * H * KV,
                   "fp8_block", "by_units", "attention_layers", full,
                   scale_bytes=len(full) * scale_attention_kv,
                   tp_units=kv_heads, source_id="official-fp8-index", access_stage="mixer_pre"),
        _component("gdn_input_fp8", len(linear) * H * (2 * K + 2 * Val),
                   "fp8_block", "sharded", "linear_layers", linear,
                   scale_bytes=len(linear) * scale_gdn_pre,
                   source_id="official-fp8-index", access_stage="mixer_pre"),
        _component("gdn_output_fp8", len(linear) * H * Val,
                   "fp8_block", "sharded", "linear_layers", linear,
                   scale_bytes=len(linear) * _scale_bytes(H, Val),
                   source_id="official-fp8-index", access_stage="mixer_post"),
        _component("gdn_gate_conv_bf16",
                   len(linear) * (H * 2 * v_heads + (2 * K + Val) * conv),
                   "bf16", "sharded", "linear_layers", linear,
                   source_id="official-fp8-index", access_stage="mixer_pre"),
        _component("gdn_rates_fp32", len(linear) * 2 * v_heads,
                   "fp32", "sharded", "linear_layers", linear,
                   source_id="analytic-shape", access_stage="mixer_pre"),
        _component("router_bf16", layers * H * E, "bf16", "replicated",
                   "router", all_layers, source_id="vllm-layout", access_stage="router"),
        _component("shared_gate_bf16", layers * H, "bf16", "replicated",
                   "router", all_layers, source_id="vllm-layout", access_stage="shared_ffn"),
        _component("token_embedding_bf16", Vocab * H, "bf16", "sharded",
                   "token_embedding", pp_partition="requires_mapping", source_id="vllm-layout"),
        _component("lm_head_bf16", Vocab * H, "bf16", "sharded",
                   "output", pp_partition="requires_mapping", source_id="vllm-layout"),
        _component("mixer_norms_bf16", layers * H, "bf16", "replicated",
                   "normalization", all_layers, source_id="analytic-shape", access_stage="mixer_pre"),
        _component("ffn_norms_bf16", layers * H, "bf16", "replicated",
                   "normalization", all_layers, source_id="analytic-shape", access_stage="router"),
        _component("final_norm_bf16", H, "bf16", "replicated", "output",
                   source_id="analytic-shape"),
        _component("qk_norms_bf16", len(full) * 2 * head_dim, "bf16", "replicated",
                   "normalization", full, source_id="official-fp8-index", access_stage="mixer_pre"),
    ]
    sources = {
        "official-fp8-config": {
            "grade": "A",
            "reference": f"https://huggingface.co/Qwen/{item['name']}/blob/{item['revision']}/config.json",
            "revision": item["revision"],
            "notes": f"Local snapshot data/models/hf_configs/{item['config']} matches this revision's config.json.",
        },
        "official-fp8-index": {
            "grade": "B",
            "reference": f"https://huggingface.co/Qwen/{item['name']}/blob/{item['revision']}/model.safetensors.index.json",
            "notes": f"Index total_size={item['index_total_bytes']} B, local cached SHA256={item['index_sha256']}; tensor names distinguish FP8 weight_scale_inv, BF16 exceptions, vision and MTP.",
        },
        "vllm-layout": {
            "grade": "C",
            "reference": "https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/models/qwen3_5.py",
            "notes": "Text path uses vocab-parallel embedding/head, replicated router/shared gate, tensor-sharded expert matrices; exact runtime is a research mapping.",
        },
        "analytic-shape": {
            "grade": "C",
            "reference": "official-fp8-config + 128x128 block-scale arithmetic",
            "notes": "Projection/FFN dimensions and small tensor counts; runtime module bytes are a prediction, not a full safetensors-header dump.",
        },
        "synthetic-route": {
            "grade": "D",
            "reference": "TokenSim.moe.routing.ExpertRouting token_layer_uniform",
            "notes": "Counter-based independent uniform top-k per request/token/layer with no replacement inside a token; actual expert routes unavailable in anonymous trace.",
        },
    }
    profile = {
        "schema_version": 1,
        "model_id": item["id"],
        "display_name": item["name"],
        "aliases": [item["name"]],
        "sources": sources,
        "hidden_size": H,
        "intermediate_size": I,
        "num_layers": layers,
        "num_attention_heads": q_heads,
        "num_key_value_heads": kv_heads,
        "head_dim": head_dim,
        "vocab_size": Vocab,
        "max_position_embeddings": text.get("max_position_embeddings", 262144),
        "tie_word_embeddings": bool(config.get("tie_word_embeddings", False)),
        "activation": "swiglu",
        "layer_types": layer_types,
        "linear_attention": {
            "kind": "gdn", "num_k_heads": k_heads, "head_k_dim": key_dim,
            "num_v_heads": v_heads, "head_v_dim": value_dim,
            "conv_kernel": conv, "state_dtype": "fp32", "chunk_size": 64,
        },
        "attn_output_gate": True,
        "qk_norm": True,
        "dtype": "fp8_block",
        "activation_dtype": "bf16",
        "kv_cache_dtype": "bf16",
        "module_dtypes": {
            "attention": "fp8_block", "gdn_large": "fp8_block", "gdn_gate": "bf16",
            "routed_expert": "fp8_block", "shared_expert": "fp8_block",
            "router": "bf16", "embedding": "bf16", "lm_head": "bf16",
        },
        "shared_expert_intermediate_size": text["shared_expert_intermediate_size"],
        "explicit_shared_expert_runtime": True,
        "kv_cache_tile_tokens": 1024,
        "moe": {
            "num_experts": E, "num_experts_per_tok": text["num_experts_per_tok"],
            "moe_intermediate_size": I, "num_shared_experts": 1,
            "num_moe_layers": layers, "first_k_dense_replace": 0, "moe_layer_freq": 1,
            "routing": {"distribution": "uniform", "synthetic_mode": "token_layer_uniform", "seed": 0},
        },
        "weight_components": components,
        "notes": [
            "Text-only first-round execution: visual encoder and MTP payload from the checkpoint are excluded.",
            "FP8 block weights and FP32 scale bytes are component-accounted; actual kernel latency is analytical until target measurements exist.",
            "Cross-request prefix cache is off in first round; state snapshots remain mandatory for later prefix-on phase.",
        ],
    }
    psla = {
        "name": item["id"], "model": item["id"], "qps": 4,
        "distribution": "uniform", "prefill_mean_len": 1024,
        "prefill_range_len": 0, "decode_mean_len": 256,
        "decode_range_len": 0, "decode_len_distribution": "uniform",
        "first_token_latency": {"max": 10, "p50": 2, "p99": 3},
        "decode_token_latency": {"max": 1, "p50": 0.05, "p99": 0.1},
    }
    stored = sum(
        component["parameters"] * {"fp8_block": 1, "bf16": 2, "fp32": 4}[component["dtype"]]
        + component.get("scale_bytes", 0) for component in components
    )
    audit = {
        "model_id": item["id"], "source_revision": item["revision"],
        "checkpoint_file_payload_bytes": item["index_total_bytes"],
        "estimated_loaded_text_bytes": stored,
        "excluded_or_unresolved_payload_bytes": item["index_total_bytes"] - stored,
        "note": "Residual includes visual/MTP checkpoint modules and any small shape/layout mismatch; it is not free runtime cache.",
    }
    if audit["excluded_or_unresolved_payload_bytes"] <= 0:
        raise ValueError("text runtime estimate unexpectedly exceeds full checkpoint payload")
    return profile, psla, audit


def main() -> None:
    audit_rows = []
    psla_dir = ROOT / "data" / "psla" / "hbf_arch_v1"
    psla_dir.mkdir(parents=True, exist_ok=True)
    for item in MODELS:
        profile, psla, audit = build(item)
        (ROOT / "data" / "models" / f"{item['id']}.yaml").write_text(
            yaml.safe_dump(profile, sort_keys=False, allow_unicode=True, width=100)
        )
        (psla_dir / f"{item['id']}.json").write_text(json.dumps(psla, indent=2) + "\n")
        audit_rows.append(audit)
    print(json.dumps(audit_rows, indent=2))


if __name__ == "__main__":
    main()
