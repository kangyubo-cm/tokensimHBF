"""Cold traffic follows full coverage or distinct causal top-k subsets."""
import itertools
import unittest
from pathlib import Path

from TokenSim.hardware import HardwareContext
from TokenSim.hardware.campaign_memory import MemorySystemProfile
from TokenSim.hardware.sparse_moe_memory import SparseMoeMemorySystem
from TokenSim.operator_data.sparse_work import expected_selected_unique_groups


class SparseSelectionCoverageTest(unittest.TestCase):
    def test_single_query_uses_distinct_groups_and_full_attention_reads_all(self):
        self.assertEqual(expected_selected_unique_groups(100, 1, topk=512, indexed=False), 100)
        self.assertAlmostEqual(expected_selected_unique_groups(4096, 1, topk=512, indexed=True), 512)
        self.assertEqual(expected_selected_unique_groups(100, 1, topk=512, indexed=True), 100)

    def test_causal_cohorts_match_enumerated_subset_unions(self):
        for start, count, ratio, topk in [(1, 4, 2, 1), (0, 9, 2, 2), (5, 3, 2, 1)]:
            choices = [list(itertools.combinations(range(pos // ratio), min(topk, pos // ratio)))
                       for pos in range(start + 1, start + count + 1)]
            sizes = [len(set().union(*map(set, selected))) for selected in itertools.product(*choices)]
            expected = sum(sizes) / len(sizes)
            actual = expected_selected_unique_groups((start + count) // ratio, count,
                        topk=topk, indexed=True, query_start=start, ratio=ratio)
            self.assertAlmostEqual(actual, expected, places=12)

    def test_cold_full_attention_transfers_all_100_groups(self):
        root = Path(__file__).resolve().parents[1]
        ctx = HardwareContext.load(root / "data")
        profile = MemorySystemProfile.from_file(root / "data/memory_systems/hbf_arch_v1/a2_b200_hbf_sram_v1.json")
        system = SparseMoeMemorySystem(profile, ctx.model("deepseek-v4-flash-fp4"),
                    ctx.device(profile.device_id), tensor_parallel_size=4, tp_rank=0)
        system._selected_compressed(0, 3, 100, 1, 0.0, 0.0)
        self.assertEqual(system.stats["logical_compressed_read_bytes"], 100 * 1024)
        self.assertEqual(system.stats["h2f_read_bytes"], 100 * 1024)
        self.assertEqual(system.stats["physical_page_read_bytes"], 25 * 4096)


if __name__ == "__main__":
    unittest.main()
