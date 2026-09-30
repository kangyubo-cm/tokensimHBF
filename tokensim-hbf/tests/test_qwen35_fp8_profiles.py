"""M1/M2 source-derived mixed precision, TP replication and routed MoE work."""

from __future__ import annotations

import unittest
import json
from pathlib import Path

from TokenSim.config.cache_config import CacheConfig
from TokenSim.config.parallel_config import ParallelConfig
from TokenSim.hardware import HardwareContext
from TokenSim.latency import build_latency_backend
from TokenSim.llm.llm_request import Request
from TokenSim.moe.placement import build_expert_placement


ROOT = Path(__file__).resolve().parents[1]
CASES = (
    ("qwen3.5-35b-a3b-fp8", 2, 4, 35_712_078_336, 17_877_263_616,
     10_240, 32_194_560, 30, 10, 8),
    ("qwen3.5-397b-a17b-fp8", 8, 1, 398_629_212_672, 50_073_762_112,
     15_360, 24_007_680, 45, 15, 10),
)


class Qwen35FP8ProfilesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ctx = HardwareContext.load(ROOT / "data")

    def test_mixed_weights_and_per_rank_state_kv(self):
        for name, tp, dp, global_bytes, rank_bytes, kv, state, gdn, full, top_k in CASES:
            with self.subTest(model=name):
                model = self.ctx.model(name)
                parallel = ParallelConfig(tensor_parallel_size=tp, data_parallel_size=dp)
                experts = build_expert_placement(model.moe, parallel,
                                                 total_layers=model.num_layers)
                cache = CacheConfig(16, self.ctx.device("b200_sxm"), model, parallel,
                                    expert_placement=experts, prefix_cache_enabled=False)
                self.assertEqual(model.mixer_counts()["linear_attention"], gdn)
                self.assertEqual(model.mixer_counts()["full_attention"], full)
                self.assertEqual(model.moe.num_experts_per_tok, top_k)
                self.assertEqual(model.moe.routing.synthetic_mode, "token_layer_uniform")
                self.assertEqual((model.dtype, model.module_dtype("gdn_gate"),
                                  model.module_dtype("router")),
                                 ("fp8_block", "bf16", "bf16"))
                self.assertEqual(cache.model_param_size_unsharded, global_bytes)
                self.assertEqual(cache.model_param_size, rank_bytes)
                self.assertEqual(cache.size_per_token, kv)
                self.assertEqual(cache.linear_state_bytes, state)
                self.assertGreater(sum(c.scale_bytes for c in model.weight_components), 0)
                kv_component = next(c for c in model.weight_components
                                    if c.name == "attention_kv_fp8")
                # Two KV-head units are copied when TP8 exceeds their count.
                self.assertEqual(kv_component.rank_stored_bytes(tp, 1),
                                 kv_component.global_stored_bytes / 2)

    def test_analytical_step_uses_per_layer_expert_union_and_shared_expert(self):
        for name, tp, dp, _, _, _, _, _, _, top_k in CASES:
            with self.subTest(model=name):
                model = self.ctx.model(name)
                parallel = ParallelConfig(tensor_parallel_size=tp, data_parallel_size=dp)
                placement = build_expert_placement(model.moe, parallel,
                                                   total_layers=model.num_layers)
                backend = build_latency_backend(
                    "analytical", device=self.ctx.device("b200_sxm"), model=model,
                    parallel_config=parallel, expert_placement=placement,
                )
                req = Request(7, 32, 2, block_size=16)
                req.scheduled_tokens = 32
                self.assertGreater(backend.estimate_step_latency([req]), 0)
                req.generation_idx = 1
                req.num_computed_tokens = 32
                req.scheduled_tokens = 1
                decode_s = backend.estimate_step_latency([req])
                self.assertGreater(decode_s, 0)
                step = backend.last_step
                self.assertEqual(len(step["moe_expert_union_per_layer"]), model.num_layers)
                self.assertTrue(all(count == top_k for count in
                                    step["moe_expert_union_per_layer"].values()))
                self.assertGreater(step["components_us"]["shared_expert"], 0)
                self.assertTrue(model.shared_expert_output_gate)
                self.assertGreater(step["state_bytes"], 0)
                self.assertGreater(step["kv_bytes"], 0)
                budgets = step["layer_phase_budget_us"]
                self.assertEqual(len(budgets), model.num_layers)
                phase_sum_us = sum(sum(value for key, value in item.items()
                                       if key.endswith("_us") and key != "mixer_compute_us")
                                   for item in budgets)
                phase_sum_us += step["lm_head_budget_us"] + step["step_overhead_budget_us"]
                self.assertAlmostEqual(phase_sum_us * 1e-6, decode_s, places=12)
                for item in budgets:
                    self.assertAlmostEqual(
                        item["mixer_pre_us"] + item["mixer_core_us"] + item["mixer_post_us"],
                        item["mixer_compute_us"], places=9,
                    )
                self.assertNotEqual(
                    next(item["mixer_compute_us"] for item in budgets if item["mixer_kind"] == "linear_attention"),
                    next(item["mixer_compute_us"] for item in budgets if item["mixer_kind"] == "full_attention"),
                )

    def test_four_architecture_ledgers_cover_every_rank(self):
        for label, (_, _, _, _, rank_bytes, kv, _, _, _, _) in zip(("m1", "m2"), CASES):
            for arch in ("a2", "a3"):
                with self.subTest(model=label, architecture=arch):
                    path = ROOT / "data" / "memory_systems" / "hbf_arch_v1" / f"{label}_{arch}_tensor_residency.json"
                    bundle = json.loads(path.read_text())
                    self.assertEqual(len(bundle["ranks"]), 8)
                    for rank in bundle["ranks"]:
                        rows = rank["rows"]
                        self.assertEqual(sum(row["rank_stored_bytes"] for row in rows
                                             if row.get("logical_parameters") is not None), rank_bytes)
                        self.assertEqual(sum(row["rank_bytes_per_token"] for row in rows
                                             if row["tensor_class"] == "kv_cache"), kv)


if __name__ == "__main__":
    unittest.main()
