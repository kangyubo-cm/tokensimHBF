"""Finite projection residency and identity candidate masks preserve traffic."""
import unittest
from pathlib import Path
from TokenSim.hardware import HardwareContext
from TokenSim.hardware.campaign_memory import MemorySystemProfile
from TokenSim.hardware.ced_engram_memory import CEDEngramMemorySystem
from TokenSim.hardware.ced_selection import CandidateBlocks, PublishedTopK


class CEDLivenessCorrectionsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1]
        cls.ctx = HardwareContext.load(root / "data")
        cls.profile = MemorySystemProfile.from_file(root / "data/memory_systems/hbf_arch_v1/a2_b200_hbf_sram_v1.json")

    def test_evicted_projection_weights_are_fetched_again(self):
        memory = CEDEngramMemorySystem(self.profile,
            self.ctx.model("deepseek-v4.1-flash-fp4"), self.ctx.device(self.profile.device_id),
            tensor_parallel_size=8, tp_rank=0)
        cursor = memory._shrink_for_tile(2, 0.0)
        cursor = memory._run_fixed_stage(2, "compressor", cursor, 0.0)
        first = memory.stats["physical_page_read_bytes"]
        self.assertGreater(first, 0)
        # Unrelated resident data fills each finite cache and evicts the
        # previously read, clean projection tiles before another request.
        for stack, cache in enumerate(memory.caches):
            cache.insert(("unrelated", stack), cache.capacity_bytes, dirty=False)
        memory._run_fixed_stage(2, "compressor", cursor, 0.0)
        self.assertEqual(memory.stats["physical_page_read_bytes"] - first, first)

    def test_all_candidate_blocks_kept_uses_original_page_estimate(self):
        for groups in [4096, 16384]:
            candidate = CandidateBlocks(0, groups - 1, 1, 1, 8, 2048, 20)
            topk = PublishedTopK(0, groups - 1, 1, 1, 20, 24, 512, 128, candidate)
            self.assertEqual(candidate.candidate_groups(groups - 1), groups)
            self.assertIsNone(topk.estimated_candidate_pages(288, 4096))

    def test_pruned_candidate_blocks_keep_explicit_page_estimate(self):
        candidate = CandidateBlocks(0, 20000, 1, 1, 8, 2048, 20)
        topk = PublishedTopK(0, 20000, 1, 1, 20, 24, 512, 128, candidate)
        self.assertLess(candidate.candidate_groups(20000), 20001)
        self.assertGreater(topk.estimated_candidate_pages(288, 4096), 0)


if __name__ == "__main__":
    unittest.main()
