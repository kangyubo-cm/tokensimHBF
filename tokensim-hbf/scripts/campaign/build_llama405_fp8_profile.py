"""Build pinned Llama-3.1-405B-FP8 module precision and TP8 geometry.

The cached official public metadata has dtype totals and all quantization
exceptions, not individual Safetensors headers. Matrix shapes come from the
official architecture config. Per-output F32 scale geometry is inferred from
the exact F32 parameter count and is labeled as such in the research ledger.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[2]
MODEL_ID = "llama-3.1-405b-fp8"
REVISION = "cb4739810a51170037906b5daa2bb78ed13cd43c"
METADATA = ROOT / "data/models/hf_metadata/llama-3.1-405b-fp8-cb47398.json"
ARCH = ROOT / "data/models/hf_configs/llama-3.1-405b-config.json"
SOURCE_CACHE_SHA256 = "60f3b9a88dae18d8e5975d74a8fd0feb9421e1f380194001c1939b05653a7d69"
METADATA_SHA256 = "d9d2dcf63e0e31b9ae2e8680c02d2b820e8c067c611c53fd2e0506fe3dfe315c"


def build() -> tuple[dict, dict, dict]:
    sys.path.insert(0, str(ROOT))
    if hashlib.sha256(METADATA.read_bytes()).hexdigest() != METADATA_SHA256:
        raise ValueError("M8 pinned public metadata snapshot changed")
    public = json.loads(METADATA.read_text())
    config = json.loads(ARCH.read_text())
    if (public["source_revision"] != REVISION
            or public["source_cache_sha256"] != SOURCE_CACHE_SHA256
            or public["repo"] != "meta-llama/Llama-3.1-405B-FP8"):
        raise ValueError("M8 public metadata identity changed")
    if public["quantization_config"]["quant_method"] != "fbgemm_fp8":
        raise ValueError("M8 FP8 method changed")
    h = config["hidden_size"]
    inter = config["intermediate_size"]
    layers = config["num_hidden_layers"]
    heads = config["num_attention_heads"]
    kv_heads = config["num_key_value_heads"]
    head_dim = config.get("head_dim", h // heads)
    vocab = config["vocab_size"]
    if (h, inter, layers, heads, kv_heads, head_dim, vocab) != (
        16384, 53248, 126, 128, 8, 128, 128256
    ):
        raise ValueError("M8 selected 405B GQA architecture changed")
    edges = (0, layers - 1)
    fp8_layers = tuple(range(1, layers - 1))
    exceptions = set(public["quantization_config"]["modules_to_not_convert"])
    expected_exceptions = {"lm_head"}
    expected_exceptions.update(
        f"model.layers.{layer}.self_attn.{projection}_proj"
        for layer in range(layers) for projection in ("q", "k", "v", "o")
    )
    expected_exceptions.update(
        f"model.layers.{layer}.mlp.{projection}_proj"
        for layer in edges for projection in ("gate", "up", "down")
    )
    if exceptions != expected_exceptions or len(exceptions) != 511:
        raise ValueError("M8 per-module BF16 exceptions changed")

    rows = []

    def add(name: str, parameters: int, dtype: str, tp: str,
            pattern: str, stage: str = "", indices: tuple[int, ...] = (),
            *, source_id: str = "m8-source-module-map") -> None:
        bytes_per = {"bf16": 2, "fp8_block": 1, "fp32": 4}[dtype]
        row = {
            "name": name, "parameters": parameters,
            "stored_bytes": parameters * bytes_per,
            "dtype": dtype, "tp_partition": tp,
            "pp_partition": "sharded" if indices else "requires_mapping",
            "access_pattern": pattern, "source_id": source_id,
        }
        if stage:
            row["access_stage"] = stage
        if indices:
            row["layer_indices"] = list(indices)
        rows.append(row)

    all_layers = tuple(range(layers))
    q_width = heads * head_dim
    kv_width = kv_heads * head_dim
    add("attention_q_bf16", layers * q_width * h, "bf16", "sharded",
        "attention_layers", "mixer_pre", all_layers)
    add("attention_k_bf16", layers * kv_width * h, "bf16", "sharded",
        "attention_layers", "mixer_pre", all_layers)
    add("attention_v_bf16", layers * kv_width * h, "bf16", "sharded",
        "attention_layers", "mixer_pre", all_layers)
    add("attention_o_bf16", layers * h * q_width, "bf16", "sharded",
        "attention_layers", "mixer_post", all_layers)
    add("ffn_fp8_gate_up", len(fp8_layers) * 2 * inter * h,
        "fp8_block", "sharded", "per_layer", "dense_ffn", fp8_layers)
    add("ffn_fp8_down", len(fp8_layers) * h * inter,
        "fp8_block", "sharded", "per_layer", "dense_ffn", fp8_layers)
    add("ffn_scale_gate_up_fp32", len(fp8_layers) * 2 * inter,
        "fp32", "sharded", "quant_scale", "dense_ffn", fp8_layers,
        source_id="m8-f32-scale-layout-research")
    add("ffn_scale_down_fp32", len(fp8_layers) * h,
        "fp32", "replicated", "quant_scale", "dense_ffn", fp8_layers,
        source_id="m8-f32-scale-layout-research")
    add("ffn_bf16_edges", len(edges) * 3 * h * inter,
        "bf16", "sharded", "per_layer", "dense_ffn", edges)
    add("input_norm_bf16", layers * h, "bf16", "replicated",
        "normalization", "mixer_pre", all_layers)
    add("post_attn_norm_bf16", layers * h, "bf16", "replicated",
        "normalization", "ffn_pre", all_layers)
    add("final_norm_bf16", h, "bf16", "replicated", "output")
    add("embedding_bf16", vocab * h, "bf16", "sharded", "token_embedding")
    add("lm_head_bf16", vocab * h, "bf16", "sharded", "output")

    dtype_parameters = {"BF16": 0, "F32": 0, "F8_E4M3": 0}
    for row in rows:
        dtype_parameters[{"bf16": "BF16", "fp32": "F32",
                          "fp8_block": "F8_E4M3"}[row["dtype"]]] += row["parameters"]
    if dtype_parameters != public["safetensors"]["parameters"]:
        raise ValueError("M8 module shapes do not conserve official dtype totals")
    total_parameters = sum(dtype_parameters.values())
    global_bytes = sum(row["stored_bytes"] for row in rows)
    if total_parameters != public["safetensors"]["total"] or global_bytes != 487229259776:
        raise ValueError("M8 module ledger does not conserve source parameter/storage totals")
    profile = {
        "schema_version": 1, "model_id": MODEL_ID,
        "display_name": "Llama-3.1-405B-FP8 (pinned mixed module profile)",
        "sources": {
            "m8-source-module-map": {
                "grade": "B",
                "reference": ("https://huggingface.co/meta-llama/Llama-3.1-405B-FP8/tree/"
                              + REVISION),
                "revision": REVISION,
                "notes": "Public Safetensors dtype totals and 511 quantization exceptions exactly match the architecture-derived module parameters; individual shard headers were not cached.",
            },
            "m8-f32-scale-layout-research": {
                "grade": "D",
                "reference": ("https://huggingface.co/meta-llama/Llama-3.1-405B-FP8/tree/"
                              + REVISION),
                "notes": "15,237,120 F32 parameters equal one output-channel scale for each of 124 interior MLP gate/up/down projections. Gate/up scales are TP-sharded; row-parallel down scales are replicated by research placement.",
            },
        },
        "hidden_size": h, "intermediate_size": inter,
        "num_layers": layers, "num_attention_heads": heads,
        "num_key_value_heads": kv_heads, "head_dim": head_dim,
        "vocab_size": vocab,
        "max_position_embeddings": config["max_position_embeddings"],
        "tie_word_embeddings": False, "activation": "swiglu",
        "dtype": "bf16", "activation_dtype": "bf16", "kv_cache_dtype": "bf16",
        "module_dtypes": {"attention": "bf16", "embedding": "bf16",
                          "lm_head": "bf16"},
        "dense_ffn_dtypes": ["bf16", *(["fp8_block"] * (layers - 2)), "bf16"],
        "weight_components": rows,
        "notes": [
            "Selected checkpoint is meta-llama/Llama-3.1-405B-FP8 revision " + REVISION + "; the generic BF16 llama-3.1-405b entry is not an alias.",
            "All attention modules and the first/last MLP remain BF16; only 124 interior MLPs have FP8 E4M3 weights with F32 scales. Embedding, LM head and norms remain BF16.",
            "Official public metadata dtype totals are exact; per-module shapes and per-output scale placement are inferred from the official architecture and quantization exceptions, not checked against all 109 tensor headers.",
            "TP8 partitions eight KV heads one per rank; full BF16 GQA KV is 512 B/token/layer/rank and 64,512 B/token/rank across 126 layers.",
            "FP8 activation conversion and B200/HBF kernel latency are grade-D analytical assumptions, not measured precision claims.",
        ],
    }
    from TokenSim.config.model_config import ModelSpec

    model = ModelSpec.from_mapping(profile)
    rank_bytes = sum(round(component.rank_stored_bytes(8, 1))
                     for component in model.weight_components)
    rank_kv_bytes = 126 * 128 * 2 * 2
    if (model.kv_cache_bytes_per_token() != rank_kv_bytes * 8
            or model.dense_ffn_dtypes.count("fp8_block") != 124):
        raise ValueError("M8 GQA or FP8 layer layout changed")
    psla = {"name": MODEL_ID, "model": MODEL_ID, "qps": 4,
            "distribution": "uniform", "prefill_mean_len": 1024,
            "prefill_range_len": 0, "decode_mean_len": 256,
            "decode_range_len": 0, "decode_len_distribution": "uniform",
            "first_token_latency": {"max": 10, "p50": 2, "p99": 3},
            "decode_token_latency": {"max": 1, "p50": 0.05, "p99": 0.1}}
    audit = {"source_revision": REVISION, "global_stored_bytes": global_bytes,
             "tp8_rank_stored_bytes_research": rank_bytes,
             "dtype_parameters": dtype_parameters,
             "kv_bytes_per_token_per_rank": rank_kv_bytes,
             "components": len(rows)}
    return profile, psla, audit


def write_runtime_candidates() -> None:
    from TokenSim.hardware import HardwareContext
    from TokenSim.hardware.campaign_memory import MemorySystemProfile
    from TokenSim.hardware.dense_attention_memory import DenseAttentionMemorySystem

    context = HardwareContext.load(ROOT / "data")
    model = context.model(MODEL_ID)
    cluster_dir = ROOT / "data/clusters/hbf_arch_v1"
    memory_dir = ROOT / "data/memory_systems/hbf_arch_v1"
    for arch, memory_file in (("a2", "a2_b200_hbf_sram_v1.json"),
                              ("a3", "a3_b200_h3_hbm_hbf_v1.json")):
        cluster_file = cluster_dir / f"m8_{arch}_b200_tp8.json"
        cluster = json.loads(cluster_file.read_text())
        if (cluster["num_workers"] != 8
                or cluster["parallel_config"]["tensor_parallel_size"] != 8
                or cluster["parallel_config"]["data_parallel_size"] != 1):
            raise ValueError("M8 candidate requires TP8 x DP1")
        profile = MemorySystemProfile.from_file(memory_dir / memory_file)
        device = context.device(profile.device_id)
        ranks = []
        for rank_id in range(8):
            system = DenseAttentionMemorySystem(
                profile, model, device, tensor_parallel_size=8, tp_rank=rank_id
            )
            rank = system.residency_ledger(rank_id)
            rank["dp_rank"] = 0
            rank["weight_bytes"] = sum(round(component.rank_stored_bytes(8, 1))
                                       for component in model.weight_components)
            rank["f32_quant_scale_bytes"] = sum(
                round(component.rank_stored_bytes(8, 1))
                for component in model.weight_components
                if component.access_pattern == "quant_scale"
            )
            rank["full_gqa_kv_bytes_per_token_per_rank"] = (
                model.num_layers * system.kv_bytes_per_token_layer
            )
            if (rank["weight_bytes"] != 60918022144
                    or rank["f32_quant_scale_bytes"] != 14729216
                    or rank["full_gqa_kv_bytes_per_token_per_rank"] != 64512):
                raise ValueError("M8 rank weights, scales or GQA KV changed")
            ranks.append(rank)
        bundle = {
            "schema_version": "hbf-residency-bundle-v1",
            "status": "local_fixture_passed_manager_review_pending",
            "source_revision": REVISION,
            "source_model": f"tokensim-hbf/data/models/{MODEL_ID}.yaml",
            "source_cluster": f"tokensim-hbf/data/clusters/hbf_arch_v1/{cluster_file.name}",
            "source_memory_profile": f"tokensim-hbf/data/memory_systems/hbf_arch_v1/{memory_file}",
            "scope": f"M8 {arch.upper()} B200 TP8 x DP1 prefix-off dense GQA analytical candidate",
            "global_stored_bytes_from_public_dtype_totals": 487229259776,
            "max_tp8_rank_weight_bytes_research": 60918022144,
            "full_gqa_kv_bytes_per_token_per_rank": 64512,
            "ranks": ranks,
            "limitations": [
                "Public metadata dtype totals and 511 quantization exceptions are exact; per-module tensor shapes and per-output F32 scale layout are derived, not verified against 109 shard headers.",
                "FP8 activation conversion and B200/HBF kernel latency are grade-D analytical assumptions, not measured native FP8 performance.",
                "Prefix-on state restoration, A0/A1 serving, HBF FTL GC and component energy are outside this candidate.",
            ],
        }
        (memory_dir / f"m8_{arch}_tensor_residency.json").write_text(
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
