"""Dense full-GQA weight/KV streaming uses finite HBF resources."""

from __future__ import annotations

import unittest
from pathlib import Path

from TokenSim.config.model_config import ModelSpec
from TokenSim.config.parallel_config import ParallelConfig
from TokenSim.hardware import HardwareContext
from TokenSim.hardware.campaign_memory import MemorySystemProfile
from TokenSim.hardware.dense_attention_memory import DenseAttentionMemorySystem
from TokenSim.latency import build_latency_backend
from TokenSim.llm.llm_request import Request


ROOT = Path(__file__).resolve().parents[1]


def dense_fixture() -> ModelSpec:
    def component(name, parameters, pattern, stage="", tp="sharded", layers=()):
        row = {"name": name, "parameters": parameters, "dtype": "bf16",
               "tp_partition": tp, "pp_partition": "sharded" if layers else "requires_mapping",
               "access_pattern": pattern, "source_id": "toy-shape"}
        if stage:
            row["access_stage"] = stage
        if layers:
            row["layer_indices"] = layers
        return row

    return ModelSpec.from_mapping({
        "schema_version": 1, "model_id": "toy-dense-gqa-finite",
        "hidden_size": 256, "intermediate_size": 512,
        "num_layers": 2, "num_attention_heads": 8,
        "num_key_value_heads": 8, "head_dim": 32,
        "vocab_size": 1024, "activation": "swiglu",
        "dtype": "bf16", "activation_dtype": "bf16", "kv_cache_dtype": "bf16",
        "sources": {"toy-shape": {"grade": "D", "reference": "test fixture"}},
        "weight_components": [
            component("attn_pre", 2 * 4 * 256 * 256, "attention_layers",
                      "mixer_pre", layers=[0, 1]),
            component("attn_post", 2 * 256 * 256, "attention_layers",
                      "mixer_post", layers=[0, 1]),
            component("dense_ffn", 2 * 3 * 256 * 512, "per_layer",
                      "dense_ffn", layers=[0, 1]),
            component("norm", 2 * 256, "normalization", "mixer_pre",
                      tp="replicated", layers=[0, 1]),
            component("embedding", 1024 * 256, "token_embedding"),
            component("head", 1024 * 256, "output"),
        ],
    })


class DenseAttentionMemoryPathTest(unittest.TestCase):
    def test_tp8_gqa_kv_and_dense_ffn_cross_prefill_decode(self):
        ctx = HardwareContext.load(ROOT / "data")
        model = dense_fixture()
        profile = MemorySystemProfile.from_file(
            ROOT / "data/memory_systems/hbf_arch_v1/a2_b200_hbf_sram_v1.json"
        )
        device = ctx.device(profile.device_id)
        system = DenseAttentionMemorySystem(
            profile, model, device, tensor_parallel_size=8, tp_rank=0,
        )
        backend = build_latency_backend(
            "analytical", device=device, model=model,
            parallel_config=ParallelConfig(tensor_parallel_size=8,
                                           data_parallel_size=1),
        )
        self.assertEqual(system.kv_bytes_per_token_layer, 128)
        backend.internal_token_tile_limit = system._max_token_tile()
        req = Request(0, 2, 2, block_size=16)

        def run(start, count):
            req.num_computed_tokens = start
            req.scheduled_tokens = count
            baseline = backend.estimate_step_latency([req])
            result = system.process_step(
                [req], start * 10.0, baseline,
                lm_head_latency_s=backend.last_step["components_us"]["lm_head"] * 1e-6,
                expert_ids_by_layer=backend.moe_expert_ids_by_layer,
                layer_phase_budget_us=backend.last_step["layer_phase_budget_us"],
                step_overhead_budget_us=backend.last_step["step_overhead_budget_us"],
            )
            self.assertGreaterEqual(result["exposed_stall_s"], 0)
            self.assertFalse(result["moe_expert_union_per_layer"])

        run(0, 2)
        self.assertEqual(system.stats["logical_kv_write_bytes"], 2 * 2 * 128)
        req.generation_idx = 1
        run(2, 1)
        self.assertEqual(system.stats["logical_kv_write_bytes"], 3 * 2 * 128)
        self.assertGreater(system.stats["logical_kv_read_bytes"], 0)
        self.assertEqual(system.stats["logical_expert_weight_read_bytes"], 0)
        ledger = system.residency_ledger(0)
        kv = [row for row in ledger["rows"] if row["tensor_class"] == "kv_cache"]
        self.assertEqual(len(kv), 2)
        self.assertTrue(all(row["tp_rule"] == "kv_heads_sharded"
                            and row["rank_bytes_per_token"] == 128 for row in kv))


if __name__ == "__main__":
    unittest.main()
