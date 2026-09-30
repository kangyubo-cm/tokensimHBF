"""M6 source-exact component stages and first-round residency candidates."""

from __future__ import annotations

import unittest
import json
from pathlib import Path

from TokenSim.hardware import HardwareContext
from TokenSim.hardware.device import dtype_bytes
from TokenSim.operator_data.workload import activation_bytes_for


ROOT = Path(__file__).resolve().parents[1]


class DeepSeekV41StagedProfileTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ctx = HardwareContext.load(ROOT / "data")

    def test_owner_and_engram_components_keep_exact_bytes(self):
        model = self.ctx.model("deepseek-v4.1-flash-fp4")
        self.assertEqual(model.module_dtype("routed_expert"), "nvfp4_a8")
        self.assertEqual(dtype_bytes("nvfp4_a8"), 0.5)
        self.assertEqual(activation_bytes_for("nvfp4_a8"), 1.0)
        device = self.ctx.device("b200_hbf_sram_v1")
        self.assertEqual(device.peak_compute_for("nvfp4_a8").value,
                         device.peak_compute_for("fp8").value)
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
        self.assertEqual(components["indexer_owner_bf16_replicated"].access_stage,
                         "indexer_key")

    def test_a2_a3_candidate_residency_is_source_owned_and_conserved(self):
        for arch in ("a2", "a3"):
            with self.subTest(arch=arch):
                bundle = json.loads((ROOT / "data/memory_systems/hbf_arch_v1"
                                     / f"m6_{arch}_tensor_residency.json").read_text())
                self.assertEqual(len(bundle["ranks"]), 8)
                self.assertEqual(bundle["source_revision"],
                                 "dba1be0a40aa45a94ad051997016db3960a90277")
                for rank in bundle["ranks"]:
                    self.assertEqual(rank["weight_bytes_max_allocation"], 64818563336)
                    self.assertEqual(rank["engram_table_bytes_max_allocation"], 25344754248)
                    self.assertEqual(rank["compressed_history_bytes_per_token_approx"], 890)
                    self.assertEqual(rank["compressor_state_bytes_per_request"], 24576)
                    self.assertEqual([row["layer"] for row in rank["rows"]
                                      if row["tensor_class"] == "compressed_kv"],
                                     [2, 8, 14, 20])
                    self.assertEqual([row["layer"] for row in rank["rows"]
                                      if row["tensor_class"] == "indexer_cache"],
                                     [2, 8, 14, 20])


if __name__ == "__main__":
    unittest.main()
