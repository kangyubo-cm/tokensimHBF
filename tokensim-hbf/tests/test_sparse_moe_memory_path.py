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
                "compressor_projection_us": 2.0 if ratio else 0.0,
                "compressor_pool_us": 0.0,
                "indexer_projection_us": 2.0 if ratio == 4 else 0.0,
                "indexer_pool_us": 0.0,
                "indexer_score_us": 0.5 if ratio == 4 else 0.0,
                "indexer_comm_us": 0.0,
                "indexer_topk_us": 0.5 if ratio == 4 else 0.0,
                "mixer_window_us": 4.0 if not ratio else 2.0,
                "mixer_selected_us": 2.0 if ratio else 0.0,
                "mixer_post_us": 3.0,
                "mixer_comm_us": 1.0,
                "ffn_router_us": 1.0,
                "ffn_expert_us": 3.0,
                "ffn_shared_us": 1.0,
                "ffn_comm_us": 1.0,
            })
        return rows

    def test_a3_compressed_index_matches_full_cache_scan_through_eviction(self):
        model = self.ctx.model("deepseek-v4-flash-fp4")
        profile = MemorySystemProfile.from_file(
            ROOT / "data/memory_systems/hbf_arch_v1/a3_b200_h3_hbm_hbf_v1.json"
        )
        system = SparseMoeMemorySystem(
            profile, model, self.ctx.device(profile.device_id),
            tensor_parallel_size=4, tp_rank=0,
        )
        layer = next(iter(model.sparse_attention.indexer_layers))
        entry_bytes = (model.sparse_attention.compressed_entry_bytes
                       or model.sparse_attention.compressed_dim * 2)
        per_tile = system._history_tile_entries("compressed_kv", entry_bytes)
        first = ("compressed_kv", 7, layer, 0)
        second = ("compressed_kv", 7, layer, 1)
        other = ("hash_table", layer, 17)
        left, right = system.caches[:2]
        left.shrink(12 * entry_bytes)
        right.shrink(12 * entry_bytes)

        def check():
            for available in (0, 1, 4, per_tile - 1, per_tile + 2, 2 * per_tile):
                scanned = sum(
                    max(0, min(entry.bytes // entry_bytes,
                               available - entry.key[3] * per_tile))
                    for cache in system.caches for entry in cache.entries.values()
                    if len(entry.key) == 4 and entry.key[:3] == first[:3]
                )
                self.assertEqual(
                    system._cached_compressed_entry_count(
                        7, layer, available, entry_bytes, per_tile
                    ), scanned,
                )

        left.insert(first, 5 * entry_bytes)
        check()
        right.insert(first, 3 * entry_bytes)
        check()
        left.insert(other, 8 * entry_bytes)  # evicts left's compressed tile
        check()
        right.insert(second, 6 * entry_bytes)
        check()
        right.touch(second, dirty=True)
        right.insert(second, 4 * entry_bytes)  # resize without changing owner
        check()
        right.shrink(2 * entry_bytes)  # evicts both compressed tiles
        check()
        left.remove(other)
        self.assertFalse(system._compressed_cached_tiles)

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
        self.assertFalse(system._compressed_cached_tiles)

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
        self.assertEqual(system.stats["logical_indexer_read_bytes"],
                         21 * 32 * (129 + 1) * 256)
        self.assertEqual(system.stats["logical_compressed_read_bytes"],
                         (21 * (2048 + 32) + 20 * (2 + 1)) * 1024)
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
        self.assertEqual(result["indexer_score_workspace_reserved_bytes_per_stack"],
                         2 << 20)
        score_columns = prompt // 4
        score_per_query = score_columns * 2 + 512 * (2 + 4)
        self.assertLessEqual(result["indexer_score_query_subtile_tokens_max"]
                             * score_per_query, (2 << 20) * profile.stacks)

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

    def test_one_cold_compressed_group_reads_one_page_from_owner_stack(self):
        model = self.ctx.model("deepseek-v4-flash-fp4")
        profile = MemorySystemProfile.from_file(
            ROOT / "data/memory_systems/hbf_arch_v1/a2_b200_hbf_sram_v1.json"
        )
        system = SparseMoeMemorySystem(
            profile, model, self.ctx.device(profile.device_id),
            tensor_parallel_size=4, tp_rank=0,
        )
        captured = []
        original = system.fabric.transfer_many

        def observe(requests, **kwargs):
            captured.extend(requests)
            return original(requests, **kwargs)

        system.fabric.transfer_many = observe
        # One previously completed group was written to (req0+layer2)%8=2
        # and has since been evicted from the near cache.
        system._selected_compressed(0, 2, 1, 1, 0.0, 0.0001)
        self.assertEqual(len(captured), 1)
        self.assertEqual((captured[0][0], captured[0][2], captured[0][5]),
                         (2, 1024, 4096))
        self.assertEqual(system.stats["physical_page_read_bytes"], 4096)
        self.assertEqual(system.stats["logical_compressed_read_bytes"], 1024)

    def test_partial_compressor_updates_only_live_rows_and_pools_on_boundary(self):
        model = self.ctx.model("deepseek-v4-flash-fp4")
        profile = MemorySystemProfile.from_file(
            ROOT / "data/memory_systems/hbf_arch_v1/a2_b200_hbf_sram_v1.json"
        )
        system = SparseMoeMemorySystem(
            profile, model, self.ctx.device(profile.device_id),
            tensor_parallel_size=4, tp_rank=0,
        )
        cursor = system._update_partial_state(
            0, 3, "compressor_state", ratio=128, head_dim=512,
            overlap=False, start=0, count=1, is_prefill=False,
            cursor=0.0, pool_budget_s=0.0,
        )
        key = ("compressor_state", 0, 3)
        stack = (0 + 3) % profile.stacks
        self.assertEqual(system.caches[stack].entries[key].bytes, 4096)
        self.assertEqual(system.stats["logical_compressor_state_read_bytes"], 0)
        self.assertEqual(system.stats["logical_compressor_state_write_bytes"], 4096)
        cursor = system._update_partial_state(
            0, 3, "compressor_state", ratio=128, head_dim=512,
            overlap=False, start=1, count=1, is_prefill=False,
            cursor=cursor, pool_budget_s=0.0,
        )
        self.assertEqual(system.caches[stack].entries[key].bytes, 8192)
        self.assertEqual(system.stats["logical_compressor_state_read_bytes"], 0)
        cursor = system._update_partial_state(
            0, 3, "compressor_state", ratio=128, head_dim=512,
            overlap=False, start=2, count=125, is_prefill=True,
            cursor=cursor, pool_budget_s=0.0,
        )
        self.assertEqual(system.caches[stack].entries[key].bytes, 127 * 4096)
        cursor = system._update_partial_state(
            0, 3, "compressor_state", ratio=128, head_dim=512,
            overlap=False, start=127, count=1, is_prefill=False,
            cursor=cursor, pool_budget_s=0.001,
        )
        self.assertEqual(system.stats["logical_compressor_state_read_bytes"], 128 * 4096)
        self.assertNotIn(key, system.caches[stack].entries)
        self.assertEqual(system.stats["physical_page_write_bytes"], 0)

        cursor = system._update_partial_state(
            0, 2, "compressor_state", ratio=4, head_dim=512,
            overlap=True, start=0, count=3, is_prefill=False,
            cursor=cursor, pool_budget_s=0.0,
        )
        cursor = system._update_partial_state(
            0, 2, "compressor_state", ratio=4, head_dim=512,
            overlap=True, start=3, count=1, is_prefill=False,
            cursor=cursor, pool_budget_s=0.001,
        )
        overlap_key = ("compressor_state", 0, 2)
        overlap_stack = (0 + 2) % profile.stacks
        self.assertEqual(system.caches[overlap_stack].entries[overlap_key].bytes, 4 * 8192)
        self.assertEqual(system.stats["logical_compressor_state_read_bytes"],
                         128 * 4096 + 2 * 4 * 8192)

    def test_indexer_score_waits_for_history_then_reduces_before_topk(self):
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
        req = Request(0, 4, 2, block_size=16)
        req.scheduled_tokens = 4
        first = system.process_step([req], 0.0, baseline,
                                    layer_phase_budget_us=budgets,
                                    step_overhead_budget_us=0.0)
        start = baseline + first["exposed_stall_s"]
        seen = []
        original = system._consume_phase

        def observe(cursor, budget_s, tensor_class, **kwargs):
            seen.append(tensor_class)
            return original(cursor, budget_s, tensor_class, **kwargs)

        system._consume_phase = observe
        phase_s = {key: budgets[2][key] * 1e-6 for key in (
            "compressor_pool_us", "indexer_pool_us", "indexer_score_us",
            "indexer_comm_us", "indexer_topk_us", "mixer_window_us",
            "mixer_selected_us",
        )}
        system._sparse_mixer(0, 2, 4, 1, start, phase_s, is_prefill=False)
        required = ("indexer_compressor_state", "indexer_cache",
                    "indexer_tp_reduce", "indexer_topk", "compressor_state",
                    "window_kv", "compressed_kv")
        self.assertTrue(all(kind in seen for kind in required))
        self.assertEqual(tuple(sorted(required, key=seen.index)), required)

    def test_129_token_prefill_scores_new_index_keys_and_causally_reads_new_kv(self):
        model = self.ctx.model("deepseek-v4-flash-fp4")
        profile = MemorySystemProfile.from_file(
            ROOT / "data/memory_systems/hbf_arch_v1/a2_b200_hbf_sram_v1.json"
        )
        system = SparseMoeMemorySystem(
            profile, model, self.ctx.device(profile.device_id),
            tensor_parallel_size=4, tp_rank=0,
        )
        cursor = system._shrink_for_tile(129, 0.0)
        phases = {key: 0.0 for key in (
            "compressor_pool_us", "indexer_pool_us", "indexer_score_us",
            "indexer_comm_us", "indexer_topk_us", "mixer_window_us",
            "mixer_selected_us",
        )}
        system._sparse_mixer(0, 2, 0, 129, cursor, phases, is_prefill=True)
        self.assertEqual(system.history_entries[("indexer_cache", 0, 2)], 32)
        self.assertEqual(system.history_entries[("compressed_kv", 0, 2)], 32)
        self.assertEqual(system.stats["logical_indexer_read_bytes"], 129 * 32 * 256)
        self.assertEqual(system.stats["logical_compressed_read_bytes"], 2097152)
        self.assertEqual(system.stats["indexer_score_query_subtiles"], 1)

    def test_long_context_score_executes_bounded_query_subtiles(self):
        model = self.ctx.model("deepseek-v4-flash-fp4")
        profile = MemorySystemProfile.from_file(
            ROOT / "data/memory_systems/hbf_arch_v1/a2_b200_hbf_sram_v1.json"
        )
        system = SparseMoeMemorySystem(
            profile, model, self.ctx.device(profile.device_id),
            tensor_parallel_size=4, tp_rank=0,
        )
        req_id, layer, start, count, ratio = 0, 2, 130572, 500, 4
        old_groups, new_groups = start // ratio, (start + count) // ratio
        system.history_entries[("indexer_cache", req_id, layer)] = old_groups
        system.history_entries[("compressed_kv", req_id, layer)] = old_groups
        system.partial_state_live_slots[("indexer_compressor_state", req_id, layer)] = 4
        system.partial_state_live_slots[("compressor_state", req_id, layer)] = 4
        system.window_valid[("window_kv", req_id, layer)] = 128
        cursor = system._shrink_for_tile(count, 0.0)
        calls = []
        original_read = system._read_indexer

        def observe(req, layer_id, groups, queries, at, score_budget_s=0.0):
            calls.append((groups, queries))
            return original_read(req, layer_id, groups, queries, at, score_budget_s)

        system._read_indexer = observe
        phase_s = {key: 0.001 for key in (
            "compressor_pool_us", "indexer_pool_us", "indexer_score_us",
            "indexer_comm_us", "indexer_topk_us", "mixer_window_us",
            "mixer_selected_us",
        )}
        system._sparse_mixer(req_id, layer, start, count, cursor, phase_s,
                             is_prefill=True)
        self.assertEqual(new_groups, 32768)
        self.assertEqual(calls, [(32768, 244), (32768, 244), (32768, 12)])
        self.assertEqual(system.stats["indexer_score_query_subtiles"], 3)
        self.assertEqual(system.stats["indexer_score_subtile_max_tokens"], 244)
        self.assertEqual(system.stats["logical_indexer_read_bytes"],
                         500 * 32768 * 256)
        self.assertTrue(all(cache.occupancy_bytes <= cache.capacity_bytes
                            for cache in system.caches))


if __name__ == "__main__":
    unittest.main()
