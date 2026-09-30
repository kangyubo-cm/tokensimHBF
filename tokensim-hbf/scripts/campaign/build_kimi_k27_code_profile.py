"""Build the pinned text-only Kimi-K2.7-Code mixed INT4/BF16 model."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_kimi_k27_code_source_ledger import (  # noqa: E402
    CONFIG, CONFIG_SHA256, REVISION, ROOT, build as build_source_ledger,
)


MODEL_ID = "kimi-k2.7-code-int4"


def _component(row: dict, *, name: str | None = None,
               stored_bytes: int | None = None, scale_bytes: int = 0,
               dtype: str | None = None) -> dict:
    access = {
        "routed_expert_packed_int4": "routed_expert",
        "routed_expert_shape_i32": "routed_expert",
        "shared_expert_bf16": "shared_expert",
        "dense_ffn_bf16": "per_layer",
        "router_bf16": "router",
        "router_correction_fp32": "router",
        "embed_bf16": "token_embedding",
        "head_bf16": "output",
        "final_norm_bf16": "output",
    }.get(row["name"])
    if access is None:
        access = "normalization" if "norm" in row["name"] else "attention_layers"
    dtype = dtype or {"BF16": "bf16", "F32": "fp32", "I32": "int32"}[row["storage_dtype"]]
    actual_stored = row["global_stored_bytes"] if stored_bytes is None else stored_bytes
    parameters = (row["logical_weights"] if row["logical_weights"] is not None
                  else actual_stored // {"bf16": 2, "fp32": 4, "int32": 4,
                                         "int4_wo": 1}[dtype])
    component = {
        "name": name or row["name"], "parameters": parameters,
        "stored_bytes": actual_stored, "scale_bytes": scale_bytes,
        "dtype": dtype, "tp_partition": row["tp_rule"],
        "pp_partition": "sharded" if row["layer_indices"] else "requires_mapping",
        "access_pattern": access, "source_id": "m7-headers-tp8-research",
    }
    if row["layer_indices"]:
        component["layer_indices"] = row["layer_indices"]
    if row["execution_stage"] not in {"expert", "embedding", "output"}:
        component["access_stage"] = row["execution_stage"]
    return component


def build() -> tuple[dict, dict, dict]:
    sys.path.insert(0, str(ROOT))
    if hashlib.sha256(CONFIG.read_bytes()).hexdigest() != CONFIG_SHA256:
        raise ValueError("M7 official config snapshot changed")
    config = json.loads(CONFIG.read_text())["text_config"]
    ledger = build_source_ledger()
    rows = {row["name"]: row for row in ledger["components"]}
    packed = rows["routed_expert_packed_int4"]
    scale = rows["routed_expert_scale_bf16"]
    components = [_component(
        packed, name="routed_expert_int4_group32",
        stored_bytes=packed["global_stored_bytes"] + scale["global_stored_bytes"],
        scale_bytes=scale["global_stored_bytes"], dtype="int4_wo",
    )]
    components += [_component(row) for row in ledger["components"]
                   if row["tp_rule"] != "excluded"
                   and row["name"] not in {"routed_expert_packed_int4",
                                           "routed_expert_scale_bf16"}]
    from TokenSim.config.model_config import ModelSpec

    profile = {
        "schema_version": 1, "model_id": MODEL_ID,
        "display_name": "Kimi-K2.7-Code (pinned mixed INT4/BF16 text profile)",
        "sources": {
            "official-k27-code-config": {
                "grade": "A",
                "reference": ("https://huggingface.co/moonshotai/Kimi-K2.7-Code/blob/"
                              + REVISION + "/config.json"),
                "revision": REVISION,
                "notes": "Exact pinned official config bytes and text architecture.",
            },
            "m7-headers-tp8-research": {
                "grade": "D",
                "reference": ("https://huggingface.co/moonshotai/Kimi-K2.7-Code/blob/"
                              + REVISION + "/model.safetensors.index.json"),
                "notes": "Tensor stored bytes are exact from 64 pinned headers; TP8 placement, including replicated shape metadata, is the named research mapping.",
            },
        },
        "hidden_size": config["hidden_size"],
        "intermediate_size": config["intermediate_size"],
        "num_layers": config["num_hidden_layers"],
        "num_attention_heads": config["num_attention_heads"],
        "num_key_value_heads": config["num_key_value_heads"],
        "head_dim": config["qk_nope_head_dim"] + config["qk_rope_head_dim"],
        "vocab_size": config["vocab_size"],
        "max_position_embeddings": config["max_position_embeddings"],
        "tie_word_embeddings": False,
        "activation": "swiglu",
        "kv_lora_rank": config["kv_lora_rank"],
        "q_lora_rank": config["q_lora_rank"],
        "qk_rope_head_dim": config["qk_rope_head_dim"],
        "qk_nope_head_dim": config["qk_nope_head_dim"],
        "v_head_dim": config["v_head_dim"],
        "dtype": "bf16", "activation_dtype": "bf16", "kv_cache_dtype": "bf16",
        "module_dtypes": {
            "attention": "bf16", "routed_expert": "int4_wo",
            "shared_expert": "bf16", "router": "bf16",
            "embedding": "bf16", "lm_head": "bf16",
        },
        "shared_expert_intermediate_size": config["moe_intermediate_size"],
        "explicit_shared_expert_runtime": True,
        "shared_expert_output_gate": False,
        "shared_expert_tp_partition": "sharded",
        "moe": {
            "num_experts": config["n_routed_experts"],
            "num_experts_per_tok": config["num_experts_per_tok"],
            "moe_intermediate_size": config["moe_intermediate_size"],
            "num_shared_experts": config["n_shared_experts"],
            "num_moe_layers": config["num_hidden_layers"] - config["first_k_dense_replace"],
            "first_k_dense_replace": config["first_k_dense_replace"],
            "moe_layer_freq": config["moe_layer_freq"],
            "routing": {"distribution": "uniform", "synthetic_mode": "token_layer_uniform",
                        "seed": 0},
        },
        "weight_components": components,
        "notes": [
            "Selected checkpoint is moonshotai/Kimi-K2.7-Code at pinned revision; the generic kimi-k2.7 catalog entry is not an alias.",
            "Text-only loaded checkpoint excludes 942,287,840 B vision/projector and contains no MTP payload.",
            "Routed expert weights are packed I32 nibbles plus BF16 group-32 scales and replicated I32 shape metadata; other loaded text weights remain BF16 or FP32 as measured in headers.",
            "TP8 expert/attention placement and weight-only INT4 dequant execution are research assumptions, not a measured B200 kernel.",
            "MLA compressed latent is replicated across TP ranks: 1,152 B/token/layer and 70,272 B/token across 61 layers.",
            "Anonymous trace has no actual expert routes. First round is text-only and prefix-off.",
        ],
    }
    model = ModelSpec.from_mapping(profile)
    global_bytes = sum(c.global_stored_bytes for c in model.weight_components)
    rank_bytes = sum(round(c.rank_stored_bytes(8, 1)) for c in model.weight_components)
    if (global_bytes != ledger["loaded_text_bytes_global"]
            or rank_bytes != ledger["loaded_text_bytes_max_tp8_rank_research"]
            or model.kv_cache_bytes_per_token() != 70272):
        raise ValueError("M7 mixed-component model does not conserve source bytes or MLA state")
    psla = {
        "name": MODEL_ID, "model": MODEL_ID, "qps": 4,
        "distribution": "uniform", "prefill_mean_len": 1024,
        "prefill_range_len": 0, "decode_mean_len": 256,
        "decode_range_len": 0, "decode_len_distribution": "uniform",
        "first_token_latency": {"max": 10, "p50": 2, "p99": 3},
        "decode_token_latency": {"max": 1, "p50": 0.05, "p99": 0.1},
    }
    audit = {"source_revision": REVISION, "global_text_bytes": global_bytes,
             "max_tp8_rank_bytes": rank_bytes, "components": len(components),
             "mla_kv_bytes_per_token_per_rank": model.kv_cache_bytes_per_token()}
    return profile, psla, audit


def write_runtime_candidates() -> None:
    from TokenSim.hardware import HardwareContext
    from TokenSim.hardware.campaign_memory import MemorySystemProfile
    from TokenSim.hardware.mla_moe_memory import MLAMoeMemorySystem

    context = HardwareContext.load(ROOT / "data")
    model = context.model(MODEL_ID)
    cluster_dir = ROOT / "data/clusters/hbf_arch_v1"
    memory_dir = ROOT / "data/memory_systems/hbf_arch_v1"
    for arch, memory_file in (("a2", "a2_b200_hbf_sram_v1.json"),
                              ("a3", "a3_b200_h3_hbm_hbf_v1.json")):
        cluster_file = cluster_dir / f"m7_{arch}_b200_tp8.json"
        cluster = json.loads(cluster_file.read_text())
        if (cluster["num_workers"] != 8
                or cluster["parallel_config"]["tensor_parallel_size"] != 8
                or cluster["parallel_config"]["data_parallel_size"] != 1):
            raise ValueError("M7 candidate must retain TP8 x DP1")
        memory_profile = MemorySystemProfile.from_file(memory_dir / memory_file)
        device = context.device(memory_profile.device_id)
        ranks = []
        for rank_id in range(8):
            system = MLAMoeMemorySystem(
                memory_profile, model, device,
                tensor_parallel_size=8, tp_rank=rank_id,
            )
            rank = system.residency_ledger(rank_id)
            rank["dp_rank"] = 0
            rank["weight_bytes"] = sum(
                int(round(component.rank_stored_bytes(8, 1)))
                for component in model.weight_components
            )
            rank["expert_scale_bytes_per_rank"] = (
                next(component.scale_bytes for component in model.weight_components
                     if component.name == "routed_expert_int4_group32") // 8
            )
            rank["expert_shape_metadata_bytes_per_rank"] = next(
                component.global_stored_bytes for component in model.weight_components
                if component.name == "routed_expert_shape_i32"
            )
            rank["compressed_mla_kv_bytes_per_token_per_rank"] = model.kv_cache_bytes_per_token()
            if (rank["weight_bytes"] != 76183146496
                    or rank["compressed_mla_kv_bytes_per_token_per_rank"] != 70272
                    or system.expert_base_bytes > memory_profile.weight_tile_bytes):
                raise ValueError("M7 finite rank residency differs from the source ledger")
            ranks.append(rank)
        bundle = {
            "schema_version": "hbf-residency-bundle-v1",
            "status": "local_fixture_passed_manager_review_pending",
            "source_revision": REVISION,
            "source_model": f"tokensim-hbf/data/models/{MODEL_ID}.yaml",
            "source_cluster": f"tokensim-hbf/data/clusters/hbf_arch_v1/{cluster_file.name}",
            "source_memory_profile": f"tokensim-hbf/data/memory_systems/hbf_arch_v1/{memory_file}",
            "scope": f"M7 {arch.upper()} B200 TP8 x DP1 EP1 prefix-off text-only analytical candidate",
            "global_text_stored_bytes": 594205904896,
            "excluded_vision_projector_bytes": 942287840,
            "max_rank_stored_weight_bytes": 76183146496,
            "compressed_mla_kv_bytes_per_token_per_rank": 70272,
            "ranks": ranks,
            "limitations": [
                "No measured B200/HBF INT4 weight-only GEMM, dequant, MLA or MoE kernel latency; compute is grade D analytical.",
                "Expert routes are deterministic synthetic top-8, not the checkpoint's real correction-biased choices.",
                "Vision and projector payload is unloaded; no MTP tensors exist in this selected checkpoint.",
                "Prefix-on MLA/KV state snapshots, FTL garbage collection and HBF component energy are not modeled.",
            ],
        }
        (memory_dir / f"m7_{arch}_tensor_residency.json").write_text(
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
    write_runtime_candidates()
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
