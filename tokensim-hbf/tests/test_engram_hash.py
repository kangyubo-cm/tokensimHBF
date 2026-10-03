"""Synthetic n-gram identities remain paired across requests and chunking."""

from __future__ import annotations

import unittest
from pathlib import Path

from TokenSim.hardware import HardwareContext
from TokenSim.llm.llm_request import Request
from TokenSim.moe.engram_hash import SyntheticEngramHash


ROOT = Path(__file__).resolve().parents[1]


class EngramHashTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ctx = HardwareContext.load(ROOT / "data")

    def test_same_block_hash_reuses_rows_and_split_matches_whole(self):
        model = self.ctx.model("deepseek-v4.1-flash-fp4")
        access = SyntheticEngramHash(model.engram, vocab_size=model.vocab_size, seed=0)
        first = Request(1, 32, 1, block_size=16)
        second = Request(2, 32, 1, block_size=16)
        first.hash_ids = ["same-0", "same-1"]
        second.hash_ids = ["same-0", "same-1"]
        for layer, table_rows in zip(model.engram.layer_indices, model.engram.rows_per_layer):
            whole = list(access.rows_for_range(first, 0, 32, layer))
            self.assertEqual(whole, list(access.rows_for_range(second, 0, 32, layer)))
            self.assertEqual(whole, list(access.rows_for_range(first, 0, 17, layer))
                             + list(access.rows_for_range(first, 17, 15, layer)))
            self.assertTrue(all(len(rows) == 24 and all(0 <= row < table_rows for row in rows)
                                for rows in whole))


if __name__ == "__main__":
    unittest.main()
