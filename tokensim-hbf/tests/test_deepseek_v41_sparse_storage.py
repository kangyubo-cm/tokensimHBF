"""M6 source-owned compressed KV formula stays distinct from M5."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from TokenSim.config.sparse_attention import SparseAttentionSpec
from TokenSim.config.engram import EngramSpec
from TokenSim.config.cache_config import CacheConfig
from TokenSim.config.parallel_config import ParallelConfig
from TokenSim.errors import ConfigurationError
from TokenSim.hardware import HardwareContext
from TokenSim.latency import build_latency_backend


ROOT = Path(__file__).resolve().parents[1]


class DeepSeekV41SparseStorageTest(unittest.TestCase):
    def test_four_source_layers_reproduce_scoped_890_bytes_per_token(self):
        config = json.loads((ROOT / "data/models/hf_configs/deepseek-v4.1-flash-config.json").read_text())
        text = config["text_config"]
        ratios = text["compress_ratios"][:text["num_hidden_layers"]]
        spec = SparseAttentionSpec(
            window_size=128, compress_ratios=tuple(ratios),
            compressed_dim=512, indexer_dim=128, indexer_topk=512,
            indexer_layers=tuple(text["index_source_layer_ids"]),
            kv_source_layers=tuple(text["kv_source_layer_ids"]),
            index_cache_source_layers=tuple(text["kv_source_layer_ids"]),
            overlap_compressor_layers=(), indexer_compressor_layers=(),
            candidate_source_layer=text["candidate_source_layer_id"],
            candidate_topk_blocks=text["candidate_topk_blocks"],
            candidate_block_size=text["candidate_block_size"],
            encoder_layers=20, compressed_entry_bytes=288,
            indexer_entry_bytes=68, window_entry_bytes=528,
        )
        self.assertEqual(len(spec.compress_ratios), 40)
        self.assertEqual((spec.compress_ratios.count(0), spec.compress_ratios.count(1),
                          spec.compress_ratios.count(2)), (2, 20, 18))
        self.assertEqual(spec.actual_kv_source_layers, (2, 8, 14, 20))
        self.assertEqual(spec.compressed_history_bytes(1024, "bf16"), 890 * 1024)
        self.assertEqual(spec.approximate_history_bytes_per_token("bf16"), 890)
        self.assertEqual(spec.compressor_state_bytes(), 3 * 2 * 2 * 512 * 4)
        self.assertEqual(spec.local_window_bytes("bf16"), 40 * 128 * 528)

    def test_engram_table_and_collective_bytes_follow_source_rows(self):
        text = json.loads((ROOT / "data/models/hf_configs/deepseek-v4.1-flash-config.json")
                          .read_text())["text_config"]
        spec = EngramSpec.from_mapping({
            "layer_indices": text["engram_layer_ids"],
            "rows_per_layer": text["engram_num_embeddings"],
            "row_dim": text["engram_head_dim"],
            "scale_bytes_per_row": text["engram_head_dim"] // 32,
            "hashes_per_token_per_layer": (
                (text["engram_max_ngram_size"] - 1) * text["engram_n_heads"]
            ),
            "ngram_sizes": [2, 3, 4],
            "hash_heads": text["engram_n_heads"],
        })
        self.assertEqual(spec.global_stored_bytes(), 202758032400)
        self.assertEqual(spec.max_rank_stored_bytes(8), 25344754248)
        self.assertEqual(spec.nominal_lookup_stored_bytes_per_token(), 2 * 24 * 264)
        self.assertEqual(spec.allreduce_bf16_bytes_per_token_per_layer(), 12288)

    def test_source_owned_model_reserves_distinct_state_and_uses_ced_backend(self):
        ctx = HardwareContext.load(ROOT / "data")
        model = ctx.model("deepseek-v4.1-flash-fp4")
        self.assertEqual(model.num_layers, 40)
        self.assertEqual(sum(component.global_stored_bytes
                             for component in model.weight_components), 501382611408)
        self.assertEqual(sum(round(component.rank_stored_bytes(8, 1))
                             for component in model.weight_components), 64818563336)
        self.assertEqual(model.sparse_attention.actual_kv_source_layers, (2, 8, 14, 20))
        self.assertEqual(model.sparse_attention.compressed_history_bytes(1024, "bf16"),
                         890 * 1024)
        self.assertEqual(model.sparse_attention.compressor_state_bytes(), 24576)
        self.assertEqual(model.kv_cache_bytes_per_token(), 40 * 528)
        self.assertEqual(model.engram.max_rank_stored_bytes(8), 25344754248)
        parallel = ParallelConfig(tensor_parallel_size=8, data_parallel_size=1)
        device = ctx.device("b200_hbf_sram_v1")
        cache = CacheConfig(16, device, model, parallel_config=parallel)
        self.assertFalse(cache.prefix_caching)
        self.assertEqual(round(cache.engram_table_bytes_per_rank), 25344754248)
        request = type("Req", (), {"prefill_len": 1024, "decode_len": 0})()
        self.assertEqual(cache.request_state_blocks(request),
                         (40 * 144 * 528 + 890 * 1024 + 24576) // 16)
        with self.assertRaisesRegex(ConfigurationError, "snapshot"):
            CacheConfig(16, device, model, parallel_config=parallel,
                        prefix_cache_enabled=True)
        backend = build_latency_backend("analytical", device=device, model=model,
                                        parallel_config=parallel)
        self.assertEqual(type(backend).__name__, "CEDEngramLatencyBackend")


if __name__ == "__main__":
    unittest.main()
