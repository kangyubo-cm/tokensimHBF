"""Engram row weights and scales hit distinct finite HBF-backed pages."""

from __future__ import annotations

import unittest
from pathlib import Path

from TokenSim.hardware import HardwareContext
from TokenSim.hardware.campaign_memory import MemorySystemProfile
from TokenSim.hardware.engram_access import EngramPageAccess
from TokenSim.hardware.sparse_moe_memory import SparseMoeMemorySystem
from TokenSim.llm.llm_request import Request


ROOT = Path(__file__).resolve().parents[1]


class EngramPageAccessTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ctx = HardwareContext.load(ROOT / "data")

    def test_separate_weight_scale_pages_and_lru_reuse(self):
        # The M5 object supplies the same bounded fabric/cache primitives;
        # this is a component test, not an M6 runtime or formal case.
        model = self.ctx.model("deepseek-v4-flash-fp4")
        m6 = self.ctx.model("deepseek-v4.1-flash-fp4")
        profile = MemorySystemProfile.from_file(
            ROOT / "data/memory_systems/hbf_arch_v1/a2_b200_hbf_sram_v1.json"
        )
        memory = SparseMoeMemorySystem(
            profile, model, self.ctx.device(profile.device_id),
            tensor_parallel_size=8, tp_rank=0,
        )
        access = EngramPageAccess(memory, m6.engram, tp_size=8, tp_rank=0,
                                  vocab_size=m6.vocab_size)
        req = Request(0, 32, 1, block_size=16)
        req.hash_ids = ["same-0", "same-1"]
        members = [(req, 32, 0)]
        end = access.process_members(members, 1, 0.0, 0.001)
        first_physical = memory.stats["physical_page_read_bytes"]
        first_weight = memory.stats["logical_engram_weight_read_bytes"]
        first_scale = memory.stats["logical_engram_scale_read_bytes"]
        self.assertEqual(memory.stats["engram_hash_rows_total"], 32 * 24)
        self.assertEqual(memory.stats["engram_hash_rows_local"], 32 * 3)
        self.assertEqual(first_weight, memory.stats["engram_hash_rows_local"] * 256)
        self.assertEqual(first_scale, memory.stats["engram_hash_rows_local"] * 8)
        self.assertGreater(first_physical, 0)
        self.assertGreater(memory.stats["engram_weight_unique_pages"], 0)
        self.assertGreater(memory.stats["engram_scale_unique_pages"], 0)
        access.process_members(members, 1, end, 0.001)
        self.assertEqual(memory.stats["physical_page_read_bytes"], first_physical)
        self.assertEqual(memory.stats["logical_engram_weight_read_bytes"], 2 * first_weight)
        self.assertEqual(memory.stats["logical_engram_scale_read_bytes"], 2 * first_scale)
        self.assertTrue(all(cache.occupancy_bytes <= cache.capacity_bytes
                            for cache in memory.caches))

    def test_official_bucket_ranges_and_tp8_columns(self):
        m6 = self.ctx.model("deepseek-v4.1-flash-fp4")
        spec = m6.engram
        self.assertEqual([sum(sizes) for sizes in spec.bucket_sizes_by_layer],
                         list(spec.rows_per_layer))
        access = EngramPageAccess(
            type("Sink", (), {"profile": type("P", (), {"page_bytes": 4096})(),
                              "stats": {}})(), spec, tp_size=8, tp_rank=0,
            vocab_size=m6.vocab_size,
        )
        req = Request(0, 16, 1, block_size=16)
        req.hash_ids = ["same"]
        for layer_index, layer in enumerate(spec.layer_indices):
            sizes = spec.bucket_sizes_by_layer[layer_index]
            offsets = [0]
            for size in sizes:
                offsets.append(offsets[-1] + size)
            part = (spec.rows_per_layer[layer_index] + 7) // 8
            for row_ids in access.hash.rows_for_range(req, 0, 16, layer):
                self.assertEqual(len(row_ids), 24)
                for column, row in enumerate(row_ids):
                    self.assertLessEqual(offsets[column], row)
                    self.assertLess(row, offsets[column + 1])
                self.assertEqual([sum(rank * part <= row < min((rank + 1) * part,
                                                               spec.rows_per_layer[layer_index])
                                      for row in row_ids)
                                  for rank in range(8)], [3] * 8)


if __name__ == "__main__":
    unittest.main()
