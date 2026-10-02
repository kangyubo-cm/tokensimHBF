"""Compressed history, window and incremental compressor state stay distinct."""

from __future__ import annotations

import unittest

from TokenSim.config.cache_config import CacheConfig
from TokenSim.config.model_config import ModelSpec
from TokenSim.config.parallel_config import ParallelConfig
from TokenSim.errors import ConfigurationError
from TokenSim.hardware import HardwareContext
from TokenSim.latency import build_latency_backend


class SparseAttentionSpecTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from pathlib import Path
        cls.ctx = HardwareContext.load(Path(__file__).resolve().parents[1] / "data")

    @staticmethod
    def model():
        return ModelSpec.from_mapping({
            "model_id": "sparse-cache-fixture", "hidden_size": 64,
            "intermediate_size": 256, "num_layers": 3,
            "num_attention_heads": 4, "num_key_value_heads": 1,
            "head_dim": 512, "vocab_size": 512,
            "dtype": "bf16", "kv_cache_dtype": "bf16",
            "sliding_window": 128,
            "layer_types": ["sliding_attention"] * 3,
            "sparse_attention": {
                "window_size": 128, "compress_ratios": [0, 4, 128],
                "compressed_dim": 512, "indexer_dim": 128,
                "indexer_topk": 512, "indexer_layers": [1],
                "compressor_state_dtype": "fp32", "hyperconnection_streams": 4,
            },
        })

    def test_single_latent_and_exact_completed_group_bytes(self):
        model = self.model()
        sparse = model.sparse_attention
        self.assertEqual(model.attention_type, "compressed_sparse")
        self.assertEqual((model.kv_cache_heads, model.kv_cache_head_dim,
                          model.kv_cache_tensors), (1, 512, 1))
        self.assertEqual(sparse.compressor_state_bytes(), 606208)
        self.assertEqual(sparse.compressed_history_bytes(256, "bf16"), 83968)
        self.assertEqual(sparse.approximate_history_bytes_per_token("bf16"), 328)
        self.assertEqual(sparse.local_window_bytes("bf16", block_size=16), 442368)

    def test_allocator_reserves_all_three_state_kinds_and_rejects_prefix_on(self):
        model = self.model()
        parallel = ParallelConfig(tensor_parallel_size=4)
        device = self.ctx.device("b200_hbf_sram_v1")
        cache = CacheConfig(16, device, model, parallel_config=parallel)
        self.assertFalse(cache.prefix_caching)
        self.assertEqual(cache.sliding_bytes_per_token, 3 * 512 * 2)
        self.assertEqual(cache.sparse_compressor_state_bytes, 606208)
        request = type("Req", (), {"prefill_len": 255, "decode_len": 1})()
        expected_bytes = 442368 + 606208 + 83968
        self.assertEqual(cache.request_state_blocks(request), expected_bytes // 16)
        with self.assertRaisesRegex(ConfigurationError, "snapshot"):
            CacheConfig(16, device, model, parallel_config=parallel,
                        prefix_cache_enabled=True)
        with self.assertRaisesRegex(ConfigurationError, "not interchangeable"):
            build_latency_backend("operator_table", device=device, model=model,
                                  parallel_config=parallel)


if __name__ == "__main__":
    unittest.main()
