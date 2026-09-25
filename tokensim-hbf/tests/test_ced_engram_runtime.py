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
from TokenSim.hardware.ced_selection import CandidateBlocks, PublishedTopK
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
        self.assertGreater(system.stats["logical_candidate_block_write_bytes"], 0)
        self.assertGreater(system.stats["logical_candidate_block_read_bytes"], 0)
        self.assertGreater(system.stats["logical_topk_id_write_bytes"], 0)
        self.assertGreater(system.stats["logical_topk_id_read_bytes"],
                           system.stats["logical_topk_id_write_bytes"])
        self.assertFalse(system._topk_by_request)
        self.assertFalse(system._candidate_by_request)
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
        self.assertGreater(rows[20]["candidate_select_us"], 0)
        self.assertEqual(rows[20]["candidate_mask_us"], 0)
        self.assertEqual(rows[21]["candidate_select_us"], 0)
        self.assertGreater(rows[24]["candidate_mask_us"], 0)
        self.assertEqual(rows[24]["candidate_select_us"], 0)

        system = CEDEngramMemorySystem(
            self.profile, self.model, self.ctx.device(self.profile.device_id),
            tensor_parallel_size=8, tp_rank=0,
        )
        groups = 500064
        subtiles = system._score_subtiles(500000, 64, 1, groups)
        self.assertGreater(len(subtiles), 1)
        capacity = system._extra_workspace_bytes_per_stack * self.profile.stacks
        self.assertTrue(all(subcount * system._score_bytes_per_query(groups) <= capacity
                            for _, subcount in subtiles))
        system._shrink_for_tile(64, 0.0)
        self.assertLessEqual(system.stats["workspace_peak_bytes_per_stack"],
                             self.profile.controller_sram_bytes_per_stack)

    def test_source_stage_and_engram_dequant_dependencies(self):
        system = CEDEngramMemorySystem(
            self.profile, self.model, self.ctx.device(self.profile.device_id),
            tensor_parallel_size=8, tp_rank=0,
        )
        events = []
        original_fixed = system._run_fixed_stage
        original_consume = system._consume_phase
        original_append = system._append_history
        original_read_indexer = system._read_indexer

        def fixed(layer, stage, cursor, budget):
            events.append(stage)
            return original_fixed(layer, stage, cursor, budget)

        def consume(cursor, budget, kind, **kwargs):
            events.append(kind)
            return original_consume(cursor, budget, kind, **kwargs)

        def append(req_id, layer, kind, *args):
            events.append(kind + ":append")
            return original_append(req_id, layer, kind, *args)

        def read_indexer(*args, **kwargs):
            events.append("indexer_cache:read")
            return original_read_indexer(*args, **kwargs)

        system._run_fixed_stage = fixed
        system._consume_phase = consume
        system._append_history = append
        system._read_indexer = read_indexer
        system._step_score_subtile_max = 0
        system._shrink_for_tile(1, 0.0)
        phase = {key: 1e-6 for key in (
            "compressor_projection_us", "compressor_pool_us", "compressor_quant_us",
            "indexer_key_us", "indexer_projection_us", "indexer_score_us",
            "indexer_topk_us", "mixer_window_us", "mixer_selected_us",
        )}
        phase.update(indexer_comm_us=0.0, indexer_pool_us=0.0,
                     candidate_select_us=0.0, candidate_mask_us=0.0)
        system._sparse_mixer(0, 2, 0, 2, 0.0, phase, is_prefill=True)
        ordered = ["compressor", "compressor_state", "indexer_key",
                   "indexer_cache:append", "indexer", "indexer_cache:read",
                   "indexer_topk", "compressor_fp4_pack", "compressed_kv:append"]
        self.assertEqual([events.index(name) for name in ordered],
                         sorted(events.index(name) for name in ordered))
        first_weight_read = system.stats["logical_weight_read_bytes"]
        cursor = system._sparse_mixer(1, 2, 0, 2, 1.0, phase, is_prefill=True)
        # The second request consumes projection weights again. Physical
        # reuse is determined by finite cache residency, not a seen-stage flag.
        self.assertGreater(system.stats["logical_weight_read_bytes"], first_weight_read)

        events.clear()
        req = Request(11, 1, 1, block_size=16)
        req.hash_ids = ["same-prefix"]
        system._before_layer([(req, 1, 0)], 1, cursor, 1e-6, 1e-6, 1e-6)
        self.assertLess(events.index("engram_dequant"),
                        events.index("engram_tp_allreduce"))
        self.assertLess(events.index("engram_tp_allreduce"),
                        events.index("engram"))
        self.assertGreaterEqual(system.activation_workspace_bytes_per_token,
                                system.engram_output_bytes_per_token
                                + system.selection_workspace_bytes_per_token)

    def test_candidate_blocks_are_pinned_and_limit_synthetic_topk_pages(self):
        candidate = CandidateBlocks(7, 20000, 1, 1, 8, 2048, 20)
        blocks = candidate.blocks_for(20000)
        self.assertEqual(len(blocks), 2048)
        self.assertEqual(len(set(blocks)), 2048)
        self.assertEqual(blocks[0], 2500)
        source = PublishedTopK(7, 20000, 1, 1, 20, 20, 512, 128, candidate)
        later = PublishedTopK(7, 20000, 1, 1, 20, 24, 512, 128, candidate)
        source_groups = source.groups_for(20000)
        later_groups = later.groups_for(20000)
        self.assertEqual(len(set(source_groups)), 512)
        self.assertEqual(len(set(later_groups)), 512)
        self.assertTrue(all(group // 8 in blocks for group in source_groups + later_groups))
        self.assertNotEqual(source_groups, later_groups)
        self.assertEqual(candidate.block_id_bytes(), 2048 * 4)
        self.assertEqual(source.group_id_bytes(), 512 * 4)
        unconstrained = PublishedTopK(7, 20000, 1, 1, 20, 24, 512, 128)
        self.assertNotEqual(later.selected_pages_for_one_query(288, 4096),
                            unconstrained.selected_pages_for_one_query(288, 4096))
        system = CEDEngramMemorySystem(
            self.profile, self.model, self.ctx.device(self.profile.device_id),
            tensor_parallel_size=8, tp_rank=0,
        )
        remote, pages = system._single_query_remote_selection(7, 20, later)
        self.assertEqual(remote, 512)
        self.assertEqual(pages, later.selected_pages_for_one_query(288, 4096))
        system._selected_compressed(
            7, 20, 20001, 1, 0.0, 0.0, query_start=20000, ratio=1,
            remote_entries_override=remote, selected_pages_override=pages,
        )
        self.assertEqual(system.stats["physical_page_read_bytes"], pages * 4096)
        self.assertEqual(system.stats["logical_compressed_read_bytes"], 512 * 288)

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
                self.assertIn("engram_dequant", resources)
                self.assertIn("ced_candidate_block_ids", resources)
                self.assertIn("ced_topk_ids", resources)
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
