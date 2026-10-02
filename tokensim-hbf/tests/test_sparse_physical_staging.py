"""Random selected-KV physical pages must fit each finite DMA slot."""

from __future__ import annotations

import unittest
from dataclasses import replace
from pathlib import Path

from TokenSim.hardware import HardwareContext
from TokenSim.hardware.campaign_memory import MemorySystemProfile
from TokenSim.hardware.sparse_moe_memory import SparseMoeMemorySystem
from TokenSim.operator_data.sparse_work import sparse_range_work


ROOT = Path(__file__).resolve().parents[1]


class SparsePhysicalStagingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.context = HardwareContext.load(ROOT / "data")
        cls.base = MemorySystemProfile.from_file(
            ROOT / "data/memory_systems/hbf_arch_v1/a2_b200_hbf_sram_v1.json"
        )

    def _system(self, profile):
        system = SparseMoeMemorySystem(
            profile, self.context.model("deepseek-v4-flash-fp4"),
            self.context.device(profile.device_id), tensor_parallel_size=4,
            tp_rank=0,
        )
        waves = []
        original = system.fabric.transfer_many

        def capture(requests, *, aggregate=False):
            for request in requests:
                if (len(request) == 6 and request[1] == "read"
                        and request[5] is not None):
                    waves.append((request[2], request[5]))
            return original(requests, aggregate=aggregate)

        system.fabric.transfer_many = capture
        return system, waves

    def test_88000_context_eight_queries_split_only_oversized_physical_wave(self):
        system, waves = self._system(self.base)
        system._selected_compressed(
            0, 2, 22000, 8, 0.0, 0.0,
            query_start=87992, ratio=4,
        )
        self.assertGreater(len(waves), 1)
        self.assertLessEqual(max(physical for _, physical in waves),
                             self.base.staging_buffer_bytes_per_slot)
        self.assertEqual(sum(logical for logical, _ in waves),
                         system.stats["h2f_read_bytes"])
        self.assertEqual(sum(physical for _, physical in waves),
                         system.stats["physical_page_read_bytes"])
        expected = sparse_range_work(
            87992, 8, ratio=4, window=128, topk=512, indexed=True,
        ).selected_positions * 1024
        self.assertEqual(system.stats["logical_compressed_read_bytes"], expected)
        self.assertTrue(all(physical % self.base.page_bytes == 0
                            for _, physical in waves))

    def test_one_mib_slot_random_single_query_stays_physically_bounded(self):
        profile = replace(self.base, staging_buffer_bytes_per_slot=1 << 20)
        profile.validate()
        system, waves = self._system(profile)
        system._selected_compressed(
            0, 2, 22000, 1, 0.0, 0.0,
            query_start=87999, ratio=4,
        )
        self.assertGreater(len(waves), 1)
        self.assertTrue(all(0 < logical <= profile.pipeline_chunk_bytes
                            and logical <= physical <= profile.staging_buffer_bytes_per_slot
                            for logical, physical in waves))
        self.assertEqual(sum(logical for logical, _ in waves),
                         system.stats["h2f_read_bytes"])
        self.assertEqual(sum(physical for _, physical in waves),
                         system.stats["physical_page_read_bytes"])

    def test_already_fitting_single_page_keeps_exact_old_wave(self):
        system, waves = self._system(self.base)
        system._selected_compressed(
            0, 2, 1, 1, 0.0, 0.0, query_start=3, ratio=4,
        )
        self.assertEqual(waves, [(1024, 4096)])
        self.assertEqual(system.stats["physical_page_read_bytes"], 4096)
        self.assertEqual(system.stats["h2f_read_bytes"], 1024)


if __name__ == "__main__":
    unittest.main()
