"""M7 mixed INT4/all-MLA MoE finite HBF candidate fixtures."""

from __future__ import annotations

import unittest
import json
from pathlib import Path

import simpy

from TokenSim.config.cache_config import CacheConfig
from TokenSim.config.cluster_config import ClusterConfig
from TokenSim.config.parallel_config import ParallelConfig
from TokenSim.config.psla_config import PSLAConfig
from TokenSim.hardware import HardwareContext
from TokenSim.hardware.campaign_memory import MemorySystemProfile
from TokenSim.hardware.mla_moe_memory import MLAMoeMemorySystem
from TokenSim.latency import build_latency_backend
from TokenSim.llm.llm_engine import LLMEngine
from TokenSim.llm.llm_request import Request, reset_g_time
from util.request import LLMSource


ROOT = Path(__file__).resolve().parents[1]


class KimiK27CodeRuntimeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ctx = HardwareContext.load(ROOT / "data")
        cls.model = cls.ctx.model("kimi-k2.7-code-int4")

    def test_source_locked_mixed_components_and_replicated_mla_latent(self):
        model = self.model
        self.assertEqual((model.num_layers, model.moe.num_moe_layers), (61, 60))
        self.assertEqual(model.layer_ffns[0], "dense")
        self.assertEqual(sum(c.global_stored_bytes for c in model.weight_components),
                         594205904896)
        self.assertEqual(sum(round(c.rank_stored_bytes(8, 1))
                             for c in model.weight_components), 76183146496)
        self.assertEqual(model.kv_cache_bytes_per_token(), 70272)
        self.assertEqual(model.module_dtype("routed_expert"), "int4_wo")
        self.assertEqual(model.module_dtype("attention"), "bf16")
        components = {c.name: c for c in model.weight_components}
        self.assertEqual(components["routed_expert_int4_group32"].scale_bytes,
                         63417876480)
        self.assertEqual(components["routed_expert_shape_i32"].tp_partition,
                         "replicated")
        self.assertEqual(components["router_correction_fp32"].dtype, "fp32")
        parallel = ParallelConfig(tensor_parallel_size=8, data_parallel_size=1)
        cache = CacheConfig(
            16, self.ctx.device("b200_hbf_sram_v1"), model,
            parallel_config=parallel, prefix_cache_enabled=False,
        )
        self.assertEqual(round(cache.model_param_size), 76183146496)
        self.assertFalse(cache.prefix_caching)

    def test_a2_a3_rank_ledgers_keep_expert_scales_and_mla_copy(self):
        for arch in ("a2", "a3"):
            with self.subTest(arch=arch):
                bundle = json.loads((ROOT / "data/memory_systems/hbf_arch_v1"
                                     / f"m7_{arch}_tensor_residency.json").read_text())
                self.assertEqual(bundle["status"],
                                 "local_fixture_passed_manager_review_pending")
                self.assertEqual(len(bundle["ranks"]), 8)
                self.assertEqual(bundle["global_text_stored_bytes"], 594205904896)
                self.assertEqual(bundle["excluded_vision_projector_bytes"], 942287840)
                for rank in bundle["ranks"]:
                    self.assertEqual(rank["weight_bytes"], 76183146496)
                    self.assertEqual(rank["expert_scale_bytes_per_rank"], 7927234560)
                    self.assertEqual(rank["expert_shape_metadata_bytes_per_rank"], 552960)
                    self.assertEqual(rank["compressed_mla_kv_bytes_per_token_per_rank"],
                                     70272)
                    kv = [row for row in rank["rows"]
                          if row["tensor_class"] == "kv_cache"]
                    self.assertEqual(len(kv), 61)
                    self.assertTrue(all(row["rank_bytes_per_token"] == 1152
                                        and row["tp_rule"] == "replicated_mla_latent"
                                        for row in kv))

    def test_active_experts_and_compressed_mla_kv_cross_decode(self):
        profile = MemorySystemProfile.from_file(
            ROOT / "data/memory_systems/hbf_arch_v1/a2_b200_hbf_sram_v1.json"
        )
        device = self.ctx.device(profile.device_id)
        memory = MLAMoeMemorySystem(profile, self.model, device,
                                    tensor_parallel_size=8, tp_rank=0)
        backend = build_latency_backend(
            "analytical", device=device, model=self.model,
            parallel_config=ParallelConfig(tensor_parallel_size=8,
                                           data_parallel_size=1),
        )
        self.assertEqual(type(backend).__name__, "MLAMoeInt4LatencyBackend")
        backend.internal_token_tile_limit = memory._max_token_tile()
        req = Request(0, 2, 2, block_size=16)
        req.hash_ids = ["same-prefix"]

        def run(start, count):
            req.num_computed_tokens = start
            req.scheduled_tokens = count
            baseline = backend.estimate_step_latency([req])
            result = memory.process_step(
                [req], start * 10.0, baseline,
                lm_head_latency_s=backend.last_step["components_us"]["lm_head"] * 1e-6,
                expert_ids_by_layer=backend.moe_expert_ids_by_layer,
                layer_phase_budget_us=backend.last_step["layer_phase_budget_us"],
                step_overhead_budget_us=backend.last_step["step_overhead_budget_us"],
            )
            self.assertGreaterEqual(result["exposed_stall_s"], 0)
            self.assertEqual(len(result["moe_expert_union_per_layer"]), 60)
            self.assertGreater(backend.last_step["int4_weight_only_dequant_us"], 0)
            self.assertGreater(backend.last_step["router_fp32_correction_us"], 0)
            self.assertGreater(backend.last_step["scale_bytes"], 0)
            self.assertEqual(
                round(backend.last_step["scale_bytes"]),
                round(sum(backend._step_moe_union.values()) * 344064),
            )
            return result

        run(0, 2)
        self.assertEqual(memory.stats["logical_kv_write_bytes"], 2 * 70272)
        self.assertGreater(memory.stats["logical_expert_weight_read_bytes"], 0)
        req.generation_idx = 1
        run(2, 1)
        self.assertEqual(memory.stats["logical_kv_write_bytes"], 3 * 70272)
        self.assertGreater(memory.stats["logical_kv_read_bytes"], 0)
        self.assertLess(memory.expert_base_bytes, profile.weight_tile_bytes)

    def test_a2_a3_one_request_engine_resource_events(self):
        for arch, memory_name in (("a2", "a2_b200_hbf_sram_v1.json"),
                                  ("a3", "a3_b200_h3_hbm_hbf_v1.json")):
            with self.subTest(arch=arch):
                reset_g_time()
                env = simpy.Environment()
                cluster = ClusterConfig.from_file(
                    ROOT / "data/clusters/hbf_arch_v1" / f"m7_{arch}_b200_tp8.json"
                )
                psla = PSLAConfig.from_file(
                    ROOT / "data/psla/hbf_arch_v1/kimi-k2.7-code-int4.json"
                )
                engine = LLMEngine(
                    env=env, block_size=16, batching="paged-attn",
                    kv_transfer_config=cluster.effective_kv_transfer(),
                    psla_config=psla, cluster_config=cluster, hardware=self.ctx,
                    parallel_config=cluster.parallel_config,
                    prefill_worker_pool_type="round_robin",
                    decode_worker_pool_type="round_robin",
                    max_parallem_sum=256, latency_backend_type="analytical",
                    prefix_cache_enabled=False, dp_affinity_policy="stable_hash",
                    memory_system_profile_path=str(ROOT / "data/memory_systems/hbf_arch_v1"
                                                   / memory_name),
                )
                events = []
                engine.set_campaign_event_sink(events.append)
                req = Request(0, 1, 1, block_size=16, arrival_timestamp=0.0,
                              session_root_id="0")
                engine.validate_request_capacity([req])
                env.process(LLMSource(env, engine, [req], qps=4,
                                      distribution="uniform"))
                env.run()
                engine.raise_if_failed()
                self.assertTrue(req.is_done)
                resources = {event["payload"]["tensor_class"] for event in events
                             if event["event_type"] == "resource"}
                self.assertTrue({"expert_weights", "kv_cache", "shared_expert_weights"}
                                <= resources)
                capabilities = {event["payload"]["component"] for event in events
                                if event["event_type"] == "capability"}
                self.assertIn("mla_int4_moe_compressed_kv", capabilities)
                operators = [event["payload"] for event in events
                             if event["event_type"] == "operator"]
                self.assertTrue(any(row["kind"] == "mla_int4_moe" and row["scale_bytes"] > 0
                                    for row in operators))


if __name__ == "__main__":
    unittest.main()
