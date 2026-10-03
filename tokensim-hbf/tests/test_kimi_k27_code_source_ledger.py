"""M7 pinned header accounting before the MLA+MoE HBF runtime is enabled."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from scripts.campaign.build_kimi_k27_code_source_ledger import build, classify


ROOT = Path(__file__).resolve().parents[1]


class KimiK27CodeSourceLedgerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ledger = build()

    def test_exact_text_only_bytes_and_tp8_research_placement(self):
        ledger = self.ledger
        self.assertEqual(ledger["source_revision"],
                         "74797c9c62378b951a1f6fcf5c4631024e9b8bef")
        self.assertEqual(ledger["checkpoint_tensors"], 208550)
        self.assertEqual(ledger["checkpoint_bytes"], 595148192736)
        self.assertEqual(ledger["excluded_nontext_bytes"], 942287840)
        self.assertEqual(ledger["loaded_text_bytes_global"], 594205904896)
        self.assertEqual(ledger["loaded_text_bytes_max_tp8_rank_research"], 76183146496)
        self.assertEqual(ledger["compressed_mla_kv_bytes_per_token_per_rank"],
                         61 * (512 + 64) * 2)
        self.assertEqual(sum(row["global_stored_bytes"] for row in ledger["components"]),
                         ledger["checkpoint_bytes"])
        self.assertEqual(sum(row["max_tp8_rank_stored_bytes"]
                             for row in ledger["components"]),
                         ledger["loaded_text_bytes_max_tp8_rank_research"])
        saved = json.loads((ROOT / "data/memory_systems/hbf_arch_v1"
                            / "m7_source_rank_residency.json").read_text())
        self.assertEqual(saved, ledger)

    def test_int4_expert_group32_scales_and_shape_metadata_are_separate(self):
        components = {row["name"]: row for row in self.ledger["components"]}
        packed = components["routed_expert_packed_int4"]
        scale = components["routed_expert_scale_bf16"]
        shape = components["routed_expert_shape_i32"]
        self.assertEqual((packed["tensor_count"], scale["tensor_count"],
                          shape["tensor_count"]), (69120, 69120, 69120))
        self.assertEqual(packed["global_stored_bytes"], 507343011840)
        self.assertEqual(scale["global_stored_bytes"], packed["global_stored_bytes"] // 8)
        self.assertEqual(shape["global_stored_bytes"], 552960)
        self.assertEqual(packed["logical_weights"], packed["global_stored_bytes"] * 2)
        self.assertEqual(shape["tp_rule"], "replicated")
        self.assertEqual(components["attn_kv_a_bf16"]["tp_rule"], "replicated")
        self.assertEqual(components["attn_kv_b_bf16"]["tp_rule"], "sharded")
        self.assertEqual(components["router_correction_fp32"]["storage_dtype"], "F32")

    def test_text_only_source_boundary_and_dense_first_layer(self):
        self.assertEqual(classify("language_model.model.layers.0.mlp.down_proj.weight"),
                         ("dense_ffn_bf16", 0))
        self.assertEqual(classify("language_model.model.layers.1.mlp.experts.0.down_proj.weight_scale"),
                         ("routed_expert_scale_bf16", 1))
        self.assertEqual(classify("vision_tower.blocks.0.attn.qkv.weight"),
                         ("excluded_vision", None))
        with self.assertRaises(ValueError):
            classify("language_model.model.layers.0.mlp.experts.0.down_proj.weight_packed")
        with self.assertRaises(ValueError):
            classify("language_model.model.layers.60.mlp.up_proj.weight")


if __name__ == "__main__":
    unittest.main()
