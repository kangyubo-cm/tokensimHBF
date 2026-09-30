"""Engram row shards account for the final partially filled TP partition."""

from __future__ import annotations

import unittest

from TokenSim.config.weights import WeightComponentSpec


class WeightComponentRowShardTest(unittest.TestCase):
    def test_two_m6_engram_tables_max_rank_bytes(self):
        rows = (384006168, 384016682)
        components = [WeightComponentSpec(
            name=f"engram_{index}", parameters=count * 256,
            stored_bytes=count * 264, scale_bytes=count * 8,
            dtype="fp8_block", tp_partition="row_sharded_ceil",
            pp_partition="requires_mapping", tp_units=count,
            source_id="m6-official-header", access_pattern="unclassified",
        ) for index, count in enumerate(rows)]
        self.assertEqual(sum(component.global_stored_bytes for component in components),
                         202758032400)
        self.assertEqual(sum(round(component.rank_stored_bytes(8, 1))
                             for component in components), 25344754248)
        self.assertEqual(sum(component.global_stored_bytes / 8 for component in components),
                         25344754050)


if __name__ == "__main__":
    unittest.main()
