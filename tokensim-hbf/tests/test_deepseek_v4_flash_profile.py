"""M5 source-exact bytes and explicit unsupported sparse execution gate."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from TokenSim.config.cache_config import CacheConfig
from TokenSim.config.parallel_config import ParallelConfig
from TokenSim.errors import ConfigurationError
from TokenSim.hardware import HardwareContext
from TokenSim.latency import build_latency_backend


ROOT = Path(__file__).resolve().parents[1]


class DeepSeekV4FlashProfileTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ctx = HardwareContext.load(ROOT / "data")

    def test_pinned_checkpoint_precision_and_mtp_exclusion(self):
        model = self.ctx.model("deepseek-v4-flash-fp4")
        sparse = model.sparse_attention
        self.assertEqual((model.num_layers, model.sliding_window), (43, 128))
        self.assertEqual(len(sparse.compress_ratios), 43)
        self.assertEqual((sparse.compress_ratios.count(0),
                          sparse.compress_ratios.count(4),
                          sparse.compress_ratios.count(128)), (2, 21, 20))
        self.assertEqual(len(sparse.indexer_layers), 21)
        self.assertEqual(sparse.hash_router_layers, 3)
        self.assertEqual(sum(c.global_stored_bytes for c in model.weight_components),
                         156015698140)
        self.assertEqual(sum(c.scale_bytes for c in model.weight_components), 8657400960)
        self.assertEqual(model.kv_cache_tensors, 1)
        self.assertEqual(model.kv_cache_head_dim, 512)
        self.assertEqual(model.moe.num_moe_layers, 43)

    def test_tp4_rank_ledger_and_dynamic_sparse_state(self):
        model = self.ctx.model("deepseek-v4-flash-fp4")
        sparse = model.sparse_attention
        self.assertEqual(sparse.compressor_state_bytes(), 12206080)
        self.assertEqual(sparse.approximate_history_bytes_per_token("bf16"), 6880)
        self.assertEqual(sparse.compressed_history_bytes(1024, "bf16"), 7045120)
        for arch in ("a2", "a3"):
            with self.subTest(arch=arch):
                bundle = json.loads((ROOT / "data/memory_systems/hbf_arch_v1"
                                     / f"m5_{arch}_tensor_residency.json").read_text())
                self.assertEqual(bundle["status"], "source_accounting_only_sparse_runtime_unsupported")
                self.assertEqual(len(bundle["ranks"]), 8)
                self.assertTrue(all(rank["weight_bytes"] == 40662817564
                                    and rank["compressor_state_bytes_per_request"] == 12206080
                                    for rank in bundle["ranks"]))
        device = self.ctx.device("b200_hbf_sram_v1")
        parallel = ParallelConfig(tensor_parallel_size=4, data_parallel_size=2)
        cache = CacheConfig(16, device, model, parallel_config=parallel)
        self.assertFalse(cache.prefix_caching)
        request = type("Req", (), {"prefill_len": 1024, "decode_len": 0})()
        reserved = 43 * (128 + 16) * 512 * 2 + 12206080 + 7045120
        self.assertEqual(cache.request_state_blocks(request), reserved // 16)
        with self.assertRaisesRegex(ConfigurationError, "snapshot"):
            CacheConfig(16, device, model, parallel_config=parallel,
                        prefix_cache_enabled=True)
        with self.assertRaisesRegex(ConfigurationError, "compressor and indexer"):
            build_latency_backend("analytical", device=device, model=model,
                                  parallel_config=parallel)


if __name__ == "__main__":
    unittest.main()
