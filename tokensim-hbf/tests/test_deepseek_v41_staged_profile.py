"""M6 source-exact component stages before the CED runtime is enabled."""

from __future__ import annotations

import unittest
from pathlib import Path

from TokenSim.hardware import HardwareContext


ROOT = Path(__file__).resolve().parents[1]


class DeepSeekV41StagedProfileTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ctx = HardwareContext.load(ROOT / "data")

    def test_owner_and_engram_components_keep_exact_bytes(self):
        model = self.ctx.model("deepseek-v4.1-flash-fp4")
        components = {component.name: component for component in model.weight_components}
        self.assertEqual(len(components), 25)
        self.assertEqual(sum(component.global_stored_bytes
                             for component in components.values()), 501382611408)
        self.assertEqual(sum(round(component.rank_stored_bytes(8, 1))
                             for component in components.values()), 64818563336)
        self.assertEqual({name for name, component in components.items()
                          if component.access_pattern == "engram_table"},
                         {"engram_table_layer_1_fp8_scale", "engram_table_layer_14_fp8_scale"})
        self.assertEqual(components["compressor_ratio_2_bf16_replicated"].layer_indices,
                         (2, 8, 14))
        self.assertEqual(components["compressor_ratio_1_bf16_replicated"].layer_indices,
                         (20,))
        self.assertTrue(all(component.access_stage == "engram"
                            for component in components.values()
                            if component.access_pattern == "engram_projection"))


if __name__ == "__main__":
    unittest.main()
