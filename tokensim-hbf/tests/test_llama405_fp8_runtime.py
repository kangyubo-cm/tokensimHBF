"""M8 source dtype conservation and finite A2/A3 GQA execution."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import simpy

from TokenSim.config.cache_config import CacheConfig
from TokenSim.config.cluster_config import ClusterConfig
from TokenSim.config.parallel_config import ParallelConfig
from TokenSim.config.psla_config import PSLAConfig
from TokenSim.hardware import HardwareContext
from TokenSim.hardware.campaign_memory import MemorySystemProfile
from TokenSim.hardware.dense_attention_memory import DenseAttentionMemorySystem
from TokenSim.latency import build_latency_backend
from TokenSim.llm.llm_engine import LLMEngine
from TokenSim.llm.llm_request import Request, reset_g_time
from scripts.campaign.build_llama405_fp8_profile import build
from util.request import LLMSource


ROOT = Path(__file__).resolve().parents[1]


class Llama405FP8RuntimeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ctx = HardwareContext.load(ROOT / "data")
        cls.model = cls.ctx.model("llama-3.1-405b-fp8")

    def test_public_dtype_totals_module_exceptions_and_rank_capacity(self):
        profile, _, audit = build()
        model = self.model
        self.assertEqual(profile["model_id"], "llama-3.1-405b-fp8")
        self.assertEqual(audit["source_revision"],
                         "cb4739810a51170037906b5daa2bb78ed13cd43c")
        self.assertEqual(audit["dtype_parameters"], {
            "BF16": 81314922496,
            "F32": 15237120,
            "F8_E4M3": 324538466304,
        })
        self.assertEqual(audit["global_stored_bytes"], 487229259776)
        self.assertEqual(audit["tp8_rank_stored_bytes_research"], 60918022144)
        self.assertEqual((model.num_layers, model.num_attention_heads,
                          model.num_key_value_heads), (126, 128, 8))
        self.assertEqual(model.dense_ffn_dtypes.count("fp8_block"), 124)
        self.assertEqual((model.dense_ffn_dtype(0), model.dense_ffn_dtype(125)),
                         ("bf16", "bf16"))
        self.assertEqual(model.module_dtype("attention"), "bf16")
        self.assertEqual(model.kv_cache_bytes_per_token(), 516096)
        components = {c.name: c for c in model.weight_components}
        self.assertEqual(components["ffn_scale_gate_up_fp32"].tp_partition,
                         "sharded")
        self.assertEqual(components["ffn_scale_down_fp32"].tp_partition,
                         "replicated")
        self.assertEqual(sum(c.global_stored_bytes for c in components.values()),
                         487229259776)
        cache = CacheConfig(
            16, self.ctx.device("b200_hbf_sram_v1"), model,
            parallel_config=ParallelConfig(tensor_parallel_size=8,
                                           data_parallel_size=1),
            prefix_cache_enabled=False,
        )
        self.assertEqual(round(cache.model_param_size), 60918022144)
        self.assertEqual(cache.size_per_token, 64512)
        self.assertFalse(cache.prefix_caching)

    def test_a2_a3_residency_ledgers_preserve_scales_and_one_kv_head(self):
        for arch in ("a2", "a3"):
            with self.subTest(arch=arch):
                bundle = json.loads((ROOT / "data/memory_systems/hbf_arch_v1"
                                     / f"m8_{arch}_tensor_residency.json").read_text())
                self.assertEqual(bundle["status"],
                                 "local_fixture_passed_manager_review_pending")
                self.assertEqual(len(bundle["ranks"]), 8)
                for rank in bundle["ranks"]:
                    self.assertEqual(rank["weight_bytes"], 60918022144)
                    self.assertEqual(rank["f32_quant_scale_bytes"], 14729216)
                    self.assertEqual(rank["full_gqa_kv_bytes_per_token_per_rank"],
                                     64512)
                    self.assertEqual(rank["scale_workspace_reserved_bytes_per_stack"],
                                     118784)
                    scale_buffers = [row for row in rank["rows"]
                                     if row["tensor_class"] == "quant_scale_workspace"]
                    self.assertEqual(len(scale_buffers), 8)
                    self.assertTrue(all(row["rank_reserved_bytes_per_stack"] == 118784
                                        for row in scale_buffers))
                    kv = [row for row in rank["rows"]
                          if row["tensor_class"] == "kv_cache"]
                    self.assertEqual(len(kv), 126)
                    self.assertTrue(all(row["rank_bytes_per_token"] == 512
                                        and row["tp_rule"] == "kv_heads_sharded"
                                        for row in kv))

    def test_analytical_layer_precision_and_scale_cost(self):
        model = self.model
        device = self.ctx.device("b200_hbf_sram_v1")
        backend = build_latency_backend(
            "analytical", device=device, model=model,
            parallel_config=ParallelConfig(tensor_parallel_size=8,
                                           data_parallel_size=1),
        )
        self.assertEqual(type(backend).__name__, "DenseMixedFP8LatencyBackend")
        req = Request(0, 1, 1, block_size=16)
        req.scheduled_tokens = 1
        backend.estimate_step_latency([req])
        step = backend.last_step
        self.assertEqual(round(step["scale_bytes"]), 14729216)
        self.assertGreater(step["fp8_ffn_activation_pack_us"], 0)
        rows = step["layer_phase_budget_us"]
        self.assertEqual(len(rows), 126)
        self.assertNotEqual(rows[0]["ffn_dense_us"], rows[1]["ffn_dense_us"])
        self.assertEqual(rows[0]["ffn_dense_us"], rows[125]["ffn_dense_us"])
        self.assertEqual(rows[1]["ffn_dense_us"], rows[124]["ffn_dense_us"])

    def test_tp8_workspace_matches_local_dense_ffn_geometry(self):
        profile = MemorySystemProfile.from_file(
            ROOT / "data/memory_systems/hbf_arch_v1/a2_b200_hbf_sram_v1.json"
        )
        system = DenseAttentionMemorySystem(
            profile, self.model, self.ctx.device(profile.device_id),
            tensor_parallel_size=8, tp_rank=0,
        )
        # Global FFN width53248 has local width6656 at TP8. Two persistent
        # hidden buffers plus local gate/up and the full-hidden down output.
        self.assertEqual(self.model.intermediate_size // 8, 6656)
        self.assertEqual(system.activation_workspace_bytes_per_token,
                         (2 * 16384 + 2 * 6656 + 16384) * 2)
        self.assertEqual(system.scale_workspace_bytes_per_stack, 118784)
        self.assertEqual(system._max_token_tile(), 798)

    def test_fp8_scale_buffer_precedes_weight_compute_under_cache_pressure(self):
        profile = MemorySystemProfile.from_file(
            ROOT / "data/memory_systems/hbf_arch_v1/a2_b200_hbf_sram_v1.json"
        )
        system = DenseAttentionMemorySystem(
            profile, self.model, self.ctx.device(profile.device_id),
            tensor_parallel_size=8, tp_rank=0,
        )
        self.assertEqual(system.scale_workspace_bytes_per_stack, 118784)
        system._shrink_for_tile(1, 0.0)
        for stack, cache in enumerate(system.caches):
            cache.insert(("pressure", stack), cache.capacity_bytes
                         - profile.weight_tile_bytes)
        system._record_near_occupancy()
        stages = []
        original_consume = system._consume_phase

        def consume(cursor, budget, kind, **kwargs):
            stages.append(kind)
            if kind == "weights" and budget > 0:
                self.assertGreaterEqual(
                    system.stats["logical_fp8_scale_buffer_fill_bytes"], 118784
                )
            return original_consume(cursor, budget, kind, **kwargs)

        system._consume_phase = consume
        cursor = system._run_fixed_stage(1, "dense_ffn", 0.0, 1e-4)
        self.assertLess(stages.index("quant_scale_buffer"), stages.index("weights"))
        self.assertEqual(system.stats["logical_fp8_scale_buffer_fill_bytes"], 118784)
        self.assertTrue(all(cache.occupancy_bytes
                            + system._current_workspace_bytes_per_stack
                            <= system.near_bytes_per_stack for cache in system.caches))

        # Evict the LRU source pages explicitly. A later invocation must ask
        # the finite cache again; no stage-seen shortcut may imply residency.
        for stack, cache in enumerate(system.caches):
            cache.insert(("pressure-after", stack), cache.capacity_bytes)
        before_remote = system.stats["h2f_read_bytes"]
        system._run_fixed_stage(1, "dense_ffn", cursor + 1.0, 1e-4)
        self.assertEqual(system.stats["logical_fp8_scale_buffer_fill_bytes"],
                         2 * 118784)
        self.assertGreater(system.stats["h2f_read_bytes"], before_remote)

    def test_a2_a3_one_request_engine_resource_events(self):
        for arch, memory_name in (("a2", "a2_b200_hbf_sram_v1.json"),
                                  ("a3", "a3_b200_h3_hbm_hbf_v1.json")):
            with self.subTest(arch=arch):
                reset_g_time()
                env = simpy.Environment()
                cluster = ClusterConfig.from_file(
                    ROOT / "data/clusters/hbf_arch_v1" / f"m8_{arch}_b200_tp8.json"
                )
                psla = PSLAConfig.from_file(
                    ROOT / "data/psla/hbf_arch_v1/llama-3.1-405b-fp8.json"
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
                self.assertTrue({"quant_scale", "kv_cache", "weights"} <= resources)
                self.assertNotIn("expert_weights", resources)
                capabilities = {event["payload"]["component"] for event in events
                                if event["event_type"] == "capability"}
                self.assertIn("dense_gqa_full_kv", capabilities)
                operators = [event["payload"] for event in events
                             if event["event_type"] == "operator"]
                self.assertTrue(any(row["kind"] == "dense_gqa_hbf"
                                    and row["scale_bytes"] > 0 for row in operators))


if __name__ == "__main__":
    unittest.main()
