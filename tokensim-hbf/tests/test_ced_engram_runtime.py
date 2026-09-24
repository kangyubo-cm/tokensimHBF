"""Source-owned CED and Engram remain causal across prefill/decode boundaries."""

from __future__ import annotations

import unittest
from pathlib import Path

import simpy

from TokenSim.config.cluster_config import ClusterConfig
from TokenSim.config.parallel_config import ParallelConfig
from TokenSim.config.psla_config import PSLAConfig
from TokenSim.hardware import HardwareContext
from TokenSim.hardware.campaign_memory import MemorySystemProfile
from TokenSim.hardware.ced_engram_memory import CEDEngramMemorySystem
from TokenSim.latency import build_latency_backend
from TokenSim.llm.llm_engine import LLMEngine
from TokenSim.llm.llm_request import Request, reset_g_time
from util.request import LLMSource


ROOT = Path(__file__).resolve().parents[1]


class CEDEngramRuntimeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ctx = HardwareContext.load(ROOT / "data")
        cls.model = cls.ctx.model("deepseek-v4.1-flash-fp4")
        cls.profile = MemorySystemProfile.from_file(
            ROOT / "data/memory_systems/hbf_arch_v1/a2_b200_hbf_sram_v1.json"
        )

    def test_four_owner_layers_and_engram_pages_cross_ratio_two_boundary(self):
        parallel = ParallelConfig(tensor_parallel_size=8, data_parallel_size=1)
        device = self.ctx.device(self.profile.device_id)
        backend = build_latency_backend("analytical", device=device,
                                        model=self.model, parallel_config=parallel)
        system = CEDEngramMemorySystem(
            self.profile, self.model, device, tensor_parallel_size=8, tp_rank=0,
        )
        backend.internal_token_tile_limit = system._max_token_tile()
        backend.score_stack_count = system.profile.stacks
        req = Request(0, 4, 3, block_size=16)
        req.hash_ids = ["shared-block"]

        def run(count, start):
            req.num_computed_tokens = start
            req.scheduled_tokens = count
            baseline = backend.estimate_step_latency([req])
            result = system.process_step(
                [req], start * 10.0, baseline,
                lm_head_latency_s=backend.last_step["lm_head_budget_us"] * 1e-6,
                expert_ids_by_layer=backend.moe_expert_ids_by_layer,
                layer_phase_budget_us=backend.last_step["layer_phase_budget_us"],
                step_overhead_budget_us=backend.last_step["step_overhead_budget_us"],
                score_comm_schedule=backend.score_comm_schedule,
            )
            self.assertGreaterEqual(result["exposed_stall_s"], 0)
            self.assertEqual(len(result["moe_expert_union_per_layer"]), 40)
            return result

        run(4, 0)
        self.assertEqual(system.stats["logical_compressed_write_bytes"], 10 * 288)
        self.assertEqual(system.stats["logical_indexer_write_bytes"], 10 * 68)
        self.assertEqual(system.stats["logical_window_write_bytes"], 4 * 40 * 528)
        self.assertEqual(system.stats["ced_compression_source_steps"], 4)
        self.assertEqual(system.stats["ced_index_source_steps"], 8)
        self.assertEqual({key[2] for key in system.history_entries
                          if key[0] == "compressed_kv"}, {2, 8, 14, 20})
        self.assertTrue(all(backend.last_step["layer_phase_budget_us"][layer]
                            ["compressor_projection_us"] == 0
                            for layer in range(40) if layer not in {2, 8, 14, 20}))
        self.assertTrue(all(backend.last_step["layer_phase_budget_us"][layer]
                            ["indexer_score_us"] == 0
                            for layer in range(40)
                            if layer not in {2, 8, 14, 20, 24, 28, 32, 36}))
        self.assertGreater(system.stats["engram_hash_rows_total"], 0)
        self.assertGreater(system.stats["engram_weight_unique_pages"], 0)
        self.assertGreater(system.stats["engram_scale_unique_pages"], 0)
        req.generation_idx = 1
        run(1, 4)
        self.assertEqual(system.stats["logical_compressed_write_bytes"], 11 * 288)
        req.generation_idx = 2
        run(1, 5)
        self.assertEqual(system.stats["logical_compressed_write_bytes"], 15 * 288)
        self.assertGreater(system.stats["logical_indexer_read_bytes"], 0)
        self.assertGreater(system.stats["logical_compressed_read_bytes"], 0)
        system.release_request(req.id)
        self.assertFalse(system.sparse_keys_by_request)

    def test_long_context_candidate_work_keeps_full_score_and_capped_selection(self):
        backend = build_latency_backend(
            "analytical", device=self.ctx.device(self.profile.device_id),
            model=self.model,
            parallel_config=ParallelConfig(tensor_parallel_size=8,
                                           data_parallel_size=1),
        )
        req = Request(7, 20000, 2, block_size=16)
        req.num_computed_tokens = 20000
        req.generation_idx = 1
        req.scheduled_tokens = 1
        backend.estimate_step_latency([req])
        rows = backend.last_step["layer_phase_budget_us"]
        self.assertEqual(rows[20]["indexer_score_cells_total"], 20001)
        self.assertEqual(rows[21]["indexer_score_cells_total"], 0)
        self.assertEqual(rows[21]["selected_positions_total"], 512)
        self.assertGreater(backend.last_step["components_us"]["sparse_candidate"], 0)

    def test_a2_a3_single_request_through_engine(self):
        for arch, memory_name in (("a2", "a2_b200_hbf_sram_v1.json"),
                                  ("a3", "a3_b200_h3_hbm_hbf_v1.json")):
            with self.subTest(arch=arch):
                reset_g_time()
                env = simpy.Environment()
                cluster = ClusterConfig.from_file(
                    ROOT / "data/clusters/hbf_arch_v1" / f"m6_{arch}_b200_tp8.json"
                )
                psla = PSLAConfig.from_file(
                    ROOT / "data/psla/hbf_arch_v1/deepseek-v4.1-flash-fp4.json"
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
                req = Request(0, 2, 2, block_size=16, arrival_timestamp=0.0,
                              session_root_id="0")
                req.hash_ids = ["shared-prefix"]
                engine.validate_request_capacity([req])
                env.process(LLMSource(env, engine, [req], qps=4,
                                      distribution="uniform"))
                env.run()
                engine.raise_if_failed()
                self.assertTrue(req.is_done)
                resources = {event["payload"]["tensor_class"] for event in events
                             if event["event_type"] == "resource"}
                self.assertIn("engram_weight", resources)
                self.assertIn("engram_scale", resources)
                capabilities = {event["payload"]["component"] for event in events
                                if event["event_type"] == "capability"}
                self.assertIn("ced_sparse_engram_moe_kv", capabilities)
                last = engine.workers[0].latency_backend.last_step
                self.assertGreater(last["layer_phase_budget_us"][1]["engram_comm_us"], 0)
                self.assertGreater(last["layer_phase_budget_us"][14]["engram_comm_us"], 0)
                self.assertEqual(last["indexer_score_query_subtiles"],
                                 last["campaign_memory"]["indexer_score_subtiles_executed"])


if __name__ == "__main__":
    unittest.main()
