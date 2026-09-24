"""Direct finite-cache sparse mechanism fixture before latency approval."""

from __future__ import annotations

import unittest
from pathlib import Path

from TokenSim.hardware import HardwareContext
from TokenSim.hardware.campaign_memory import MemorySystemProfile
from TokenSim.hardware.sparse_moe_memory import SparseMoeMemorySystem
from TokenSim.llm.llm_request import Request


ROOT = Path(__file__).resolve().parents[1]


class SparseMoeMemoryPathTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ctx = HardwareContext.load(ROOT / "data")

    @staticmethod
    def budgets(model):
        rows = []
        for layer, ratio in enumerate(model.sparse_attention.compress_ratios):
            rows.append({
                "layer": layer,
                "mixer_pre_us": 3.0,
                "compressor_us": 2.0 if ratio else 0.0,
                "indexer_us": 2.0 if ratio == 4 else 0.0,
                "mixer_core_us": 4.0,
                "mixer_post_us": 3.0,
                "mixer_comm_us": 1.0,
                "ffn_router_us": 1.0,
                "ffn_expert_us": 3.0,
                "ffn_shared_us": 1.0,
                "ffn_comm_us": 1.0,
            })
        return rows

    def test_a2_short_prefill_then_decode_preserves_sparse_states(self):
        model = self.ctx.model("deepseek-v4-flash-fp4")
        profile = MemorySystemProfile.from_file(
            ROOT / "data/memory_systems/hbf_arch_v1/a2_b200_hbf_sram_v1.json"
        )
        system = SparseMoeMemorySystem(
            profile, model, self.ctx.device(profile.device_id),
            tensor_parallel_size=4, tp_rank=0,
        )
        budgets = self.budgets(model)
        baseline = sum(sum(value for key, value in row.items() if key.endswith("_us"))
                       for row in budgets) * 1e-6
        req = Request(0, 8, 2, block_size=16)
        req.scheduled_tokens = 8
        prefill = system.process_step(
            [req], 0.0, baseline, layer_phase_budget_us=budgets,
            step_overhead_budget_us=0.0,
        )
        self.assertEqual(prefill["internal_token_tiles"], 1)
        self.assertEqual(system.stats["logical_window_write_bytes"], 8 * 43 * 1024)
        self.assertEqual(system.stats["logical_compressed_write_bytes"], 2 * 21 * 1024)
        self.assertEqual(system.stats["logical_indexer_write_bytes"], 2 * 21 * 256)
        self.assertEqual(system.stats["logical_hash_table_read_bytes"], 8 * 3 * 6 * 8)
        self.assertEqual(len(prefill["moe_expert_union_per_layer"]), 43)
        req.generation_idx = 1
        req.num_computed_tokens = 8
        req.scheduled_tokens = 1
        system.process_step(
            [req], baseline + prefill["exposed_stall_s"], baseline,
            layer_phase_budget_us=budgets, step_overhead_budget_us=0.0,
        )
        self.assertGreater(system.stats["logical_indexer_read_bytes"], 0)
        self.assertGreater(system.stats["logical_compressed_read_bytes"], 0)
        self.assertTrue(all(cache.occupancy_bytes <= cache.capacity_bytes
                            for cache in system.caches))
        system.release_request(req.id)
        self.assertFalse(system.sparse_keys_by_request)

    def test_ratio_four_indexer_and_ratio_128_compression_cross_boundaries(self):
        model = self.ctx.model("deepseek-v4-flash-fp4")
        profile = MemorySystemProfile.from_file(
            ROOT / "data/memory_systems/hbf_arch_v1/a2_b200_hbf_sram_v1.json"
        )
        system = SparseMoeMemorySystem(
            profile, model, self.ctx.device(profile.device_id),
            tensor_parallel_size=4, tp_rank=0,
        )
        budgets = self.budgets(model)
        baseline = sum(sum(value for key, value in row.items() if key.endswith("_us"))
                       for row in budgets) * 1e-6
        req = Request(3, 129, 2, block_size=16)
        req.hash_ids = [f"block-{i}" for i in range(9)]
        req.scheduled_tokens = 129
        first = system.process_step([req], 0.0, baseline,
                                    layer_phase_budget_us=budgets,
                                    step_overhead_budget_us=0.0)
        self.assertEqual(system.stats["logical_compressed_write_bytes"],
                         (21 * (129 // 4) + 20 * (129 // 128)) * 1024)
        self.assertEqual(system.stats["logical_indexer_write_bytes"],
                         21 * (129 // 4) * 256)
        req.generation_idx = 1
        req.num_computed_tokens = 129
        req.scheduled_tokens = 1
        second = system.process_step(
            [req], baseline + first["exposed_stall_s"], baseline,
            layer_phase_budget_us=budgets, step_overhead_budget_us=0.0,
        )
        self.assertGreater(second["physical_page_read_bytes"], 0)
        self.assertEqual(system.stats["logical_indexer_read_bytes"], 21 * 32 * 256)
        self.assertEqual(system.stats["logical_compressed_read_bytes"],
                         (21 * 32 + 20) * 1024)
        self.assertGreater(system.stats["synthetic_selected_unique_pages"], 0)
        self.assertTrue(all(cache.occupancy_bytes <= cache.capacity_bytes
                            for cache in system.caches))

    def test_a2_prefill_over_workspace_tile_remains_bounded(self):
        model = self.ctx.model("deepseek-v4-flash-fp4")
        profile = MemorySystemProfile.from_file(
            ROOT / "data/memory_systems/hbf_arch_v1/a2_b200_hbf_sram_v1.json"
        )
        system = SparseMoeMemorySystem(
            profile, model, self.ctx.device(profile.device_id),
            tensor_parallel_size=4, tp_rank=0,
        )
        prompt = system._max_token_tile() + 1
        req = Request(11, prompt, 1, block_size=16)
        req.hash_ids = [f"tile-{i}" for i in range((prompt + 15) // 16)]
        req.scheduled_tokens = prompt
        budgets = self.budgets(model)
        baseline = sum(sum(value for key, value in row.items() if key.endswith("_us"))
                       for row in budgets) * 1e-6
        result = system.process_step(
            [req], 0.0, baseline, layer_phase_budget_us=budgets,
            step_overhead_budget_us=0.0,
        )
        self.assertEqual(result["internal_token_tiles"], 2)
        self.assertEqual(system.stats["logical_window_write_bytes"], prompt * 43 * 1024)
        self.assertEqual(system.stats["logical_compressed_write_bytes"],
                         (21 * (prompt // 4) + 20 * (prompt // 128)) * 1024)
        self.assertEqual(system.stats["logical_indexer_write_bytes"],
                         21 * (prompt // 4) * 256)
        self.assertLessEqual(result["workspace_peak_bytes_per_stack"],
                             profile.controller_sram_bytes_per_stack)

    def test_long_context_sparse_selection_uses_bounded_dma_waves(self):
        model = self.ctx.model("deepseek-v4-flash-fp4")
        profile = MemorySystemProfile.from_file(
            ROOT / "data/memory_systems/hbf_arch_v1/a2_b200_hbf_sram_v1.json"
        )
        system = SparseMoeMemorySystem(
            profile, model, self.ctx.device(profile.device_id),
            tensor_parallel_size=4, tp_rank=0,
        )
        original_transfer = system.fabric.transfer_many
        maximum_chunk = 0
        waves = 0

        def observe(requests, **kwargs):
            nonlocal maximum_chunk, waves
            waves += 1
            maximum_chunk = max(maximum_chunk, *(row[2] for row in requests))
            return original_transfer(requests, **kwargs)

        system.fabric.transfer_many = observe
        old_groups = 22_000
        queries = 1_200
        system._selected_compressed(5, 2, old_groups, queries, 0.0, 0.001)
        self.assertGreater(waves, 1)
        self.assertLessEqual(maximum_chunk, profile.pipeline_chunk_bytes)
        self.assertEqual(system.stats["logical_compressed_read_bytes"],
                         512 * queries * 1024)
        self.assertGreaterEqual(system.stats["physical_page_read_bytes"],
                                old_groups * 1024)


if __name__ == "__main__":
    unittest.main()
