#!/usr/bin/env python3
"""Transcribe a Hugging Face ``config.json`` into a TokenSim model YAML.

    python scripts/hf_config_to_model_yaml.py path/to/config.json \
        --model-id qwen3-32b --alias Qwen3-32B --out data/models/qwen3-32b.yaml

The script copies the fields TokenSim needs (dimensions, GQA/MLA attention,
MoE layout, dtypes) and lists everything it had to simplify under ``notes`` so
the approximation is visible in the catalog entry. Review the output before
using it for published results.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import yaml

GATED_ACTIVATIONS = {"silu": "swiglu", "swish": "swiglu", "swiglu": "swiglu", "gelu_pytorch_tanh": "geglu"}
UNGATED_ACTIVATIONS = {"relu2": "relu", "relu": "relu", "gelu": "gelu"}
HF_LAYER_TYPES = {
    "full_attention": "full_attention",
    "attention": "full_attention",
    "sliding_attention": "sliding_attention",
    "linear_attention": "linear_attention",
}
STATE_DTYPES = {"float32": "fp32", "bfloat16": "bf16", "float16": "fp16"}
# model_type prefixes whose attention always normalizes q and k per head (vLLM modeling code).
QK_NORM_MODEL_TYPES = ("qwen3", "gemma3", "olmo2", "olmo3", "olmoe")


def convert(config: dict[str, Any], *, model_id: str, aliases: list[str], reference: str) -> dict[str, Any]:
    text = config.get("text_config") or config
    notes: list[str] = []

    def first(*names: str, default: Any = None) -> Any:
        for name in names:
            if text.get(name) is not None:
                return text[name]
        return default

    hidden = int(first("hidden_size"))
    heads = int(first("num_attention_heads"))
    layers = int(first("num_hidden_layers", "num_layers"))
    out: dict[str, Any] = {
        "schema_version": 1,
        "model_id": model_id,
        "display_name": str(first("_name_or_path", default="") or model_id).split("/")[-1] or model_id,
        "aliases": aliases,
        "sources": {
            "hf-config": {
                "grade": "B",
                "reference": reference,
                "notes": "Transcribed by scripts/hf_config_to_model_yaml.py; re-check against the model card before publishing.",
            }
        },
        "hidden_size": hidden,
        # MoE-only models (Qwen3.5) have no dense FFN width; use the expert width.
        "intermediate_size": int(first("intermediate_size", "ffn_hidden_size", "moe_intermediate_size")),
        "num_layers": layers,
        "num_attention_heads": heads,
        "num_key_value_heads": int(first("num_key_value_heads", default=heads)),
        "head_dim": int(first("head_dim", default=hidden // heads)),
        "vocab_size": int(first("vocab_size")),
        "max_position_embeddings": int(first("max_position_embeddings", default=4096)),
        # Gemma configs omit the key because their class defaults to tied embeddings.
        "tie_word_embeddings": bool(
            first("tie_word_embeddings", default=str(text.get("model_type", "")).startswith("gemma"))
        ),
    }

    act = str(first("mlp_hidden_act", "hidden_act", "hidden_activation", default="silu")).lower()
    out["activation"] = GATED_ACTIVATIONS.get(act) or UNGATED_ACTIVATIONS.get(act) or "swiglu"
    if act not in GATED_ACTIVATIONS and act not in UNGATED_ACTIVATIONS:
        notes.append(f"activation {act!r} priced as swiglu")

    layer_types, ffn_types, linear = _layer_structure(text, layers, notes)
    window = first("sliding_window")
    if window and (first("use_sliding_window", default=True) or "sliding_attention" in layer_types):
        out["sliding_window"] = int(window)
        if not layer_types:
            if first("sliding_window_pattern"):
                pattern = int(first("sliding_window_pattern"))
                layer_types = [
                    "full_attention" if (i + 1) % pattern == 0 else "sliding_attention" for i in range(layers)
                ]
            elif first("max_window_layers") is not None:
                notes.append("sliding window applied to every layer; max_window_layers is not modeled")
    if layer_types:
        out["layer_types"] = layer_types
    if ffn_types:
        out["ffn_types"] = ffn_types
    if linear:
        out["linear_attention"] = linear
    if first("attn_output_gate") or str(text.get("model_type", "")).startswith("qwen3_next"):
        out["attn_output_gate"] = True
    # Per-head q/k RMSNorm: explicit flags, else the families whose modeling code always has it.
    qk_flag = first("use_qk_norm", "qk_layernorm", "qk_norm")
    model_type = str(text.get("model_type", ""))
    if qk_flag or (qk_flag is None and model_type.startswith(QK_NORM_MODEL_TYPES)):
        out["qk_norm"] = True

    if first("kv_lora_rank"):
        # q_lora_rank may be null (Kimi-Linear) -> no low-rank query path.
        for name in ("kv_lora_rank", "q_lora_rank", "qk_rope_head_dim", "qk_nope_head_dim", "v_head_dim"):
            out[name] = int(first(name, default=0) or 0)
        # HF MLA configs list num_key_value_heads == num_attention_heads; the
        # cache layout comes from kv_lora_rank + qk_rope_head_dim instead.
        out["head_dim"] = out["qk_nope_head_dim"] + out["qk_rope_head_dim"]
    if first("index_topk") is not None:
        notes.append(
            f"DeepSeek sparse attention (index_topk={first('index_topk')}) is not modeled: attention reads the whole context and the indexer cache is not counted"
        )
    if first("num_nextn_predict_layers", "num_mtp_modules"):
        notes.append("multi-token-prediction layers are not modeled")

    dtype, weight_note = _weight_dtype(text, config)
    out["dtype"] = dtype
    if dtype not in {"bf16", "fp16"}:
        out["activation_dtype"] = "bf16"
    out["kv_cache_dtype"] = "bf16"
    if weight_note:
        notes.append(weight_note)

    experts = first("n_routed_experts", "num_experts", "num_local_experts")
    if experts:
        moe_inter = int(first("moe_intermediate_size", default=out["intermediate_size"]))
        first_dense = int(first("first_k_dense_replace", default=0) or 0)
        freq = int(first("moe_layer_freq", default=1) or 1)
        shared = int(first("n_shared_experts", "num_shared_experts", default=0) or 0)
        shared_inter = first("shared_expert_intermediate_size", "shared_intermediate_size")
        if not shared and shared_inter:
            shared = max(1, round(int(shared_inter) / moe_inter))
            notes.append(f"shared expert of width {shared_inter} modeled as {shared} expert(s) of width {moe_inter}")
        dense_only = set(first("mlp_only_layers", default=[]) or [])
        sparse_step = int(first("decoder_sparse_step", default=1) or 1)
        moe_layer_ids = [
            i
            for i in range(first_dense, layers)
            if (i - first_dense) % freq == 0 and i not in dense_only and (i + 1) % sparse_step == 0
        ]
        moe_layers = len(moe_layer_ids)
        out["moe"] = {
            "num_experts": int(experts),
            "num_experts_per_tok": int(
                first("num_experts_per_tok", "num_experts_per_token", "experts_per_token", "moe_topk", default=1)
            ),
            "moe_intermediate_size": moe_inter,
            "num_shared_experts": shared,
            "num_moe_layers": moe_layers,
            "first_k_dense_replace": first_dense,
            "moe_layer_freq": freq,
        }
        if dense_only or sparse_step > 1:
            out["moe"]["moe_layers"] = moe_layer_ids
        if ffn_types:
            out["moe"]["num_moe_layers"] = sum(1 for f in ffn_types if f == "moe")
    if notes:
        out["notes"] = notes
    return out


def _layer_structure(text: dict[str, Any], layers: int, notes: list[str]) -> tuple[list[str], list[str], dict]:
    """Per-layer mixer / FFN types and the linear-attention block, from the many HF spellings."""
    layer_types: list[str] = []
    ffn_types: list[str] = []
    linear: dict[str, Any] = {}
    state_dtype = STATE_DTYPES.get(str(text.get("mamba_ssm_dtype", "float32")), "fp32")

    if isinstance(text.get("layer_types"), list):
        unknown = sorted({t for t in text["layer_types"] if t not in HF_LAYER_TYPES})
        if unknown:
            raise SystemExit(f"unsupported layer types {unknown}")
        layer_types = [HF_LAYER_TYPES[t] for t in text["layer_types"]]
    elif text.get("full_attention_interval"):
        k = int(text["full_attention_interval"])
        layer_types = ["full_attention" if (i + 1) % k == 0 else "linear_attention" for i in range(layers)]
    elif isinstance(text.get("linear_attn_config"), dict):  # Kimi-Linear
        cfg = text["linear_attn_config"]
        full = {int(i) - 1 for i in cfg.get("full_attn_layers", [])}  # 1-based in the config
        layer_types = ["full_attention" if i in full else "linear_attention" for i in range(layers)]
        heads, dim = int(cfg["num_heads"]), int(cfg["head_dim"])
        linear = {
            "kind": "kda",
            "num_k_heads": heads,
            "head_k_dim": dim,
            "num_v_heads": heads,
            "head_v_dim": dim,
            "conv_kernel": int(cfg.get("short_conv_kernel_size", 4)),
            "state_dtype": "fp32",
            "chunk_size": 64,
        }
    elif isinstance(text.get("attn_type_list"), list):  # MiniMax lightning attention
        layer_types = ["full_attention" if int(t) == 1 else "linear_attention" for t in text["attn_type_list"]]
        heads, dim = int(text["num_attention_heads"]), int(text.get("head_dim") or text["hidden_size"] // text["num_attention_heads"])
        linear = {
            "kind": "lightning",
            "num_k_heads": heads,
            "head_k_dim": dim,
            "num_v_heads": heads,
            "head_v_dim": dim,
            "conv_kernel": 0,
            "state_dtype": "fp32",
            "chunk_size": 256,
        }
    elif str(text.get("model_type", "")) == "bailing_moe_v3" or (
        text.get("layer_group_size") and text.get("kda_safe_gate") is not None
    ):  # Ling / Bailing-MoE-V3: KDA groups with one MLA layer per group
        group = int(text["layer_group_size"])
        layer_types = [
            "full_attention" if (i + 1) % group == 0 else "linear_attention" for i in range(layers)
        ]
        heads = int(text["num_attention_heads"])
        dim = int(text.get("head_dim") or text["hidden_size"] // heads)
        linear = {
            "kind": "kda",
            "num_k_heads": heads,
            "head_k_dim": dim,
            "num_v_heads": heads,
            "head_v_dim": dim,
            "conv_kernel": int(text.get("short_conv_kernel_size", 4)),
            "state_dtype": "fp32",
            "chunk_size": 64,
        }
        notes.append(
            f"bailing layer pattern: every layer_group_size={group} layers the last layer is full attention (MLA); "
            "the rest is KDA linear attention"
        )
    elif isinstance(text.get("hybrid_override_pattern"), str):  # Nemotron-H: one block per layer
        mapping = {"M": ("linear_attention", "none"), "*": ("full_attention", "none"),
                   "-": ("none", "dense"), "E": ("none", "moe")}
        pattern = text["hybrid_override_pattern"]
        if len(pattern) != layers or set(pattern) - set(mapping):
            raise SystemExit(f"cannot parse hybrid_override_pattern {pattern!r}")
        layer_types = [mapping[c][0] for c in pattern]
        ffn_types = [mapping[c][1] for c in pattern]
        linear = {
            "kind": "mamba2",
            "num_k_heads": int(text.get("n_groups") or text.get("mamba_num_groups") or 1),
            "head_k_dim": int(text.get("ssm_state_size") or text.get("mamba_state_dim")),
            "num_v_heads": int(text["mamba_num_heads"]),
            "head_v_dim": int(text["mamba_head_dim"]),
            "conv_kernel": int(text.get("conv_kernel", 4)),
            "state_dtype": state_dtype,
            "chunk_size": int(text.get("chunk_size", 128)),
        }
    if not linear and text.get("linear_num_value_heads"):  # Qwen3-Next / Qwen3.5 gated DeltaNet
        linear = {
            "kind": "gdn",
            "num_k_heads": int(text["linear_num_key_heads"]),
            "head_k_dim": int(text["linear_key_head_dim"]),
            "num_v_heads": int(text["linear_num_value_heads"]),
            "head_v_dim": int(text["linear_value_head_dim"]),
            "conv_kernel": int(text.get("linear_conv_kernel_dim", 4)),
            "state_dtype": state_dtype,
            "chunk_size": 64,
        }
    if "linear_attention" in layer_types and not linear:
        raise SystemExit("linear-attention layers found but no linear-attention geometry in the config")
    if linear:
        notes.append(
            f"{linear['kind']} linear attention: fixed state per request; prefix caching of its state is off "
            "(set linear_attention.prefix_caching: true if the serving stack caches states)"
        )
    return layer_types, ffn_types, linear


def _weight_dtype(text: dict[str, Any], config: dict[str, Any]) -> tuple[str, str | None]:
    base = str(text.get("torch_dtype") or text.get("dtype") or config.get("torch_dtype") or "bfloat16").lower()
    base = {"bfloat16": "bf16", "float16": "fp16", "float32": "fp32"}.get(base, base)
    quant = text.get("quantization_config") or config.get("quantization_config")
    if not quant:
        return base, None
    method = str(quant.get("quant_method", "")).lower()
    if method == "mxfp4":
        kept = quant.get("modules_to_not_convert") or []
        return "mxfp4_wo", (f"MXFP4 experts; {kept} stay {base} upstream but TokenSim uses one weight dtype" if kept else None)
    if method == "fp8":
        return ("fp8_block" if quant.get("weight_block_size") else "fp8"), None
    if method == "compressed-tensors":
        bits = {
            (group.get("weights") or {}).get("num_bits")
            for group in (quant.get("config_groups") or {}).values()
        }
        ignored = quant.get("ignore") or []
        if bits == {4}:
            note = (
                "upstream int4 weight-only quantization of the routed experts; "
                + f"modules {ignored} stay {base} upstream but TokenSim uses one weight dtype"
                if ignored
                else None
            )
            return "int4_wo", note
    return base, f"quantization {method!r} not mapped; weights priced as {base}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", type=Path, help="config.json (or a directory containing it)")
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--alias", action="append", default=[], help="extra catalog alias (repeatable)")
    parser.add_argument("--reference", help="provenance URL or path (default: the config path)")
    parser.add_argument("--out", type=Path, help="output YAML (default: stdout)")
    args = parser.parse_args(argv)
    path = args.config / "config.json" if args.config.is_dir() else args.config
    config = json.loads(path.read_text())
    entry = convert(config, model_id=args.model_id, aliases=args.alias, reference=args.reference or str(path))
    text = yaml.safe_dump(entry, sort_keys=False, allow_unicode=True, width=100)
    if args.out:
        args.out.write_text(text)
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
