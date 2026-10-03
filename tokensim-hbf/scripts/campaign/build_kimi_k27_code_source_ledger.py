"""Classify every pinned Kimi-K2.7-Code tensor without enabling execution.

The 598 KiB compressed snapshot contains only tensor names, dtypes and shapes.
The TP8 map is an explicit research placement. It is separate from source-exact
checkpoint bytes and from any later INT4 kernel/runtime choice.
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
REVISION = "74797c9c62378b951a1f6fcf5c4631024e9b8bef"
CONFIG_SHA256 = "ffbb57bff844e024f6c112640b63da80af228ceb8fb3e2e21908a21febbcdffb"
SHAPES_SHA256 = "bcf2f98eb76f56b9f526409d12df24804018a9b03517c3b1894c92a12ff6f42f"
INDEX_SHA256 = "f6dd3318271f0121445d2af1c0c3f75707127a84a625f86bc0eaae9deb848f40"
CONFIG = ROOT / "data/models/hf_configs/kimi-k2.7-code-config.json"
SHAPES = ROOT / "data/models/hf_headers/kimi-k2.7-code-74797c9.json.gz"
DEST = ROOT / "data/memory_systems/hbf_arch_v1/m7_source_rank_residency.json"
DTYPE_BYTES = {"BF16": 2, "F32": 4, "I32": 4}

# Category -> (dtype, TP allocation rule, execution stage). A source dtype
# identifies stored bytes; it does not assert a B200 kernel throughput.
RULES = {
    "routed_expert_packed_int4": ("I32", "sharded", "expert"),
    "routed_expert_scale_bf16": ("BF16", "sharded", "expert"),
    "routed_expert_shape_i32": ("I32", "replicated", "expert"),
    "shared_expert_bf16": ("BF16", "sharded", "shared_ffn"),
    "dense_ffn_bf16": ("BF16", "sharded", "dense_ffn"),
    "router_bf16": ("BF16", "replicated", "router"),
    "router_correction_fp32": ("F32", "replicated", "router"),
    "attn_q_a_bf16": ("BF16", "replicated", "mixer_pre"),
    "attn_q_b_bf16": ("BF16", "sharded", "mixer_pre"),
    "attn_kv_a_bf16": ("BF16", "replicated", "mixer_pre"),
    "attn_kv_b_bf16": ("BF16", "sharded", "mixer_pre"),
    "attn_o_bf16": ("BF16", "sharded", "mixer_post"),
    "attn_q_a_norm_bf16": ("BF16", "replicated", "mixer_pre"),
    "attn_kv_a_norm_bf16": ("BF16", "replicated", "mixer_pre"),
    "input_norm_bf16": ("BF16", "replicated", "mixer_pre"),
    "post_attn_norm_bf16": ("BF16", "replicated", "ffn_pre"),
    "embed_bf16": ("BF16", "sharded", "embedding"),
    "head_bf16": ("BF16", "sharded", "output"),
    "final_norm_bf16": ("BF16", "replicated", "output"),
    "excluded_vision": ("BF16", "excluded", "not_executed"),
    "excluded_projector": ("BF16", "excluded", "not_executed"),
}


def classify(name: str) -> tuple[str, int | None]:
    if name.startswith("vision_tower."):
        return "excluded_vision", None
    if name.startswith("mm_projector."):
        return "excluded_projector", None
    global_names = {
        "language_model.model.embed_tokens.weight": "embed_bf16",
        "language_model.lm_head.weight": "head_bf16",
        "language_model.model.norm.weight": "final_norm_bf16",
    }
    if name in global_names:
        return global_names[name], None
    match = re.fullmatch(r"language_model\.model\.layers\.(\d+)\.(.+)", name)
    if match is None:
        raise ValueError(f"unmapped M7 tensor {name}")
    layer, suffix = int(match.group(1)), match.group(2)
    if not 0 <= layer < 61:
        raise ValueError(f"out-of-range M7 text layer {name}")
    simple = {
        "input_layernorm.weight": "input_norm_bf16",
        "post_attention_layernorm.weight": "post_attn_norm_bf16",
        "self_attn.q_a_proj.weight": "attn_q_a_bf16",
        "self_attn.q_b_proj.weight": "attn_q_b_bf16",
        "self_attn.kv_a_proj_with_mqa.weight": "attn_kv_a_bf16",
        "self_attn.kv_b_proj.weight": "attn_kv_b_bf16",
        "self_attn.o_proj.weight": "attn_o_bf16",
        "self_attn.q_a_layernorm.weight": "attn_q_a_norm_bf16",
        "self_attn.kv_a_layernorm.weight": "attn_kv_a_norm_bf16",
    }
    if suffix in simple:
        return simple[suffix], layer
    if re.fullmatch(r"mlp\.(gate|up|down)_proj\.weight", suffix):
        if layer != 0:
            raise ValueError(f"M7 dense FFN tensor on MoE layer {name}")
        return "dense_ffn_bf16", layer
    if re.fullmatch(r"mlp\.shared_experts\.(gate|up|down)_proj\.weight", suffix):
        if layer == 0:
            raise ValueError(f"M7 shared expert on dense layer {name}")
        return "shared_expert_bf16", layer
    if suffix == "mlp.gate.weight":
        if layer == 0:
            raise ValueError(f"M7 router on dense layer {name}")
        return "router_bf16", layer
    if suffix == "mlp.gate.e_score_correction_bias":
        if layer == 0:
            raise ValueError(f"M7 correction bias on dense layer {name}")
        return "router_correction_fp32", layer
    expert = re.fullmatch(
        r"mlp\.experts\.(\d+)\.(gate|up|down)_proj\.(weight_packed|weight_scale|weight_shape)",
        suffix,
    )
    if expert is not None:
        if layer == 0 or int(expert.group(1)) >= 384:
            raise ValueError(f"M7 expert outside the 60×384 layout {name}")
        return {
            "weight_packed": "routed_expert_packed_int4",
            "weight_scale": "routed_expert_scale_bf16",
            "weight_shape": "routed_expert_shape_i32",
        }[expert.group(3)], layer
    raise ValueError(f"unmapped M7 text tensor {name}")


def build() -> dict:
    if hashlib.sha256(CONFIG.read_bytes()).hexdigest() != CONFIG_SHA256:
        raise ValueError("M7 pinned config changed")
    if hashlib.sha256(SHAPES.read_bytes()).hexdigest() != SHAPES_SHA256:
        raise ValueError("M7 pinned shape snapshot changed")
    config = json.loads(CONFIG.read_text())["text_config"]
    if (config["num_hidden_layers"] != 61
            or config["first_k_dense_replace"] != 1
            or config["n_routed_experts"] != 384
            or config["num_experts_per_tok"] != 8
            or config["num_nextn_predict_layers"] != 0):
        raise ValueError("M7 source architecture is not the selected Code checkpoint")
    with gzip.open(SHAPES, "rt") as file:
        snapshot = json.load(file)
    if (snapshot["source_revision"] != REVISION
            or snapshot["source_index_total_bytes"] != 595148192736
            or len(snapshot["tensors"]) != 208550):
        raise ValueError("M7 shape snapshot source identity changed")
    groups = defaultdict(lambda: {"tensor_count": 0, "global_stored_bytes": 0,
                                  "logical_weights": 0, "layer_indices": set()})
    for name, tensor in snapshot["tensors"].items():
        category, layer = classify(name)
        dtype, _, _ = RULES[category]
        if tensor["dtype"] != dtype:
            raise ValueError(f"M7 storage dtype mismatch {name}: {tensor['dtype']} != {dtype}")
        shape = tensor["shape"]
        count = math.prod(shape)
        row = groups[category]
        row["tensor_count"] += 1
        row["global_stored_bytes"] += count * DTYPE_BYTES[dtype]
        if category == "routed_expert_packed_int4":
            row["logical_weights"] += count * 8
        if layer is not None:
            row["layer_indices"].add(layer)
    if set(groups) != set(RULES):
        raise ValueError(f"M7 classification missed groups {set(RULES) - set(groups)}")
    expected_counts = {
        "routed_expert_packed_int4": 69120,
        "routed_expert_scale_bf16": 69120,
        "routed_expert_shape_i32": 69120,
        "shared_expert_bf16": 180,
        "dense_ffn_bf16": 3,
        "router_bf16": 60,
        "router_correction_fp32": 60,
        "excluded_vision": 329,
        "excluded_projector": 6,
    }
    for name, count in expected_counts.items():
        if groups[name]["tensor_count"] != count:
            raise ValueError(f"M7 tensor count changed for {name}")
    if (groups["routed_expert_packed_int4"]["global_stored_bytes"] != 507343011840
            or groups["routed_expert_scale_bf16"]["global_stored_bytes"] != 63417876480
            or groups["routed_expert_shape_i32"]["global_stored_bytes"] != 552960):
        raise ValueError("M7 INT4 expert packed/scale/shape bytes changed")
    total = sum(row["global_stored_bytes"] for row in groups.values())
    excluded = (groups["excluded_vision"]["global_stored_bytes"]
                + groups["excluded_projector"]["global_stored_bytes"])
    if total != 595148192736 or excluded != 942287840:
        raise ValueError("M7 checkpoint or text exclusion bytes changed")
    components = []
    for name, row in sorted(groups.items()):
        dtype, tp_rule, stage = RULES[name]
        global_bytes = row["global_stored_bytes"]
        rank_bytes = (math.ceil(global_bytes / 8) if tp_rule == "sharded"
                      else global_bytes if tp_rule == "replicated" else 0)
        components.append({
            "name": name, "storage_dtype": dtype, "tp_rule": tp_rule,
            "execution_stage": stage, "tensor_count": row["tensor_count"],
            "global_stored_bytes": global_bytes,
            "max_tp8_rank_stored_bytes": rank_bytes,
            "logical_weights": row["logical_weights"] or None,
            "layer_indices": sorted(row["layer_indices"]),
            "source_grade": "B", "tp_placement_grade": "D",
        })
    loaded_rank = sum(row["max_tp8_rank_stored_bytes"] for row in components)
    payload = {
        "schema_version": "m7-source-residency-v1",
        "status": "source_only_runtime_unsupported",
        "model_id": "kimi-k2.7-code-int4",
        "source_revision": REVISION,
        "source_config_sha256": CONFIG_SHA256,
        "source_index_sha256": INDEX_SHA256,
        "source_shape_snapshot_sha256": SHAPES_SHA256,
        "checkpoint_tensors": 208550,
        "checkpoint_bytes": total,
        "excluded_nontext_bytes": excluded,
        "loaded_text_bytes_global": total - excluded,
        "loaded_text_bytes_max_tp8_rank_research": loaded_rank,
        "compressed_mla_latent_bytes_per_token_per_rank": 1152,
        "compressed_mla_kv_bytes_per_token_per_rank": 61 * 1152,
        "expert_storage": {
            "packed_int4_bytes": groups["routed_expert_packed_int4"]["global_stored_bytes"],
            "bf16_scale_bytes": groups["routed_expert_scale_bf16"]["global_stored_bytes"],
            "i32_shape_metadata_bytes": groups["routed_expert_shape_i32"]["global_stored_bytes"],
            "shape_metadata_tp_rule": "replicated_per_rank_research_assumption",
        },
        "tp_mapping": "TP8xDP1_EP1_research; MLA_latent_replicated; expert_values_scales_sharded_shape_metadata_replicated",
        "components": components,
        "limitations": [
            "The shape snapshot has no model payload or router activations.",
            "The source config specifies packed symmetric weight-only INT4 with group size 32; it does not establish a B200 kernel throughput or activation conversion.",
            "This ledger does not enable a finite MLA+MoE HBF runtime or prefix snapshots.",
        ],
    }
    return payload


def main() -> None:
    ledger = build()
    DEST.parent.mkdir(parents=True, exist_ok=True)
    DEST.write_text(json.dumps(ledger, indent=2) + "\n")
    print(json.dumps({key: ledger[key] for key in (
        "checkpoint_tensors", "checkpoint_bytes", "excluded_nontext_bytes",
        "loaded_text_bytes_global", "loaded_text_bytes_max_tp8_rank_research",
    )}, indent=2))


if __name__ == "__main__":
    main()
