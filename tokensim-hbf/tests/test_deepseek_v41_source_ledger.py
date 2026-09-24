"""Pinned M6 header totals stay distinct from analytical runtime assumptions."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from scripts.campaign.build_deepseek_v41_source_ledger import build


ROOT = Path(__file__).resolve().parents[1]


class DeepSeekV41SourceLedgerTest(unittest.TestCase):
    def test_all_headers_map_and_engram_row_padding_is_exact(self):
        bundle = build()
        self.assertEqual(bundle["status"], "source_only_runtime_unsupported")
        self.assertEqual(bundle["checkpoint_tensors"], 96085)
        self.assertEqual(bundle["checkpoint_bytes"], 510286023000)
        self.assertEqual(bundle["excluded_nontext_bytes"], 8903411592)
        self.assertEqual(bundle["loaded_text_bytes_global"], 501382611408)
        self.assertEqual(bundle["engram_table_bytes_global"], 202758032400)
        self.assertEqual(bundle["engram_table_bytes_max_tp8_rank"], 25344754248)
        self.assertEqual(bundle["loaded_text_bytes_max_tp8_rank"], 64818563336)
        self.assertEqual(sum(row["tensor_count"] for row in bundle["rows"]), 96085)
        self.assertEqual(sum(row["global_stored_bytes"] for row in bundle["rows"]),
                         510286023000)
        stored = json.loads((ROOT / "data/memory_systems/hbf_arch_v1"
                             / "m6_source_rank_residency.json").read_text())
        self.assertEqual(stored, bundle)


if __name__ == "__main__":
    unittest.main()
