"""Block-boundary snapshot bytes remain distinct from ordinary KV blocks."""

from __future__ import annotations

import unittest
from pathlib import Path

from TokenSim.config.cache_config import CacheConfig
from TokenSim.config.parallel_config import ParallelConfig
from TokenSim.block.block_manager import BlockManager
from TokenSim.hardware import HardwareContext
from TokenSim.hardware.prefix_state import (
    PrefixSnapshotStore, requires_prefix_snapshot, snapshot_layout, snapshot_pieces,
)
from TokenSim.llm.llm_request import Request


ROOT = Path(__file__).resolve().parents[1]


class PrefixStateGeometryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.context = HardwareContext.load(ROOT / "data")

    def _config(self, model_id: str, tp: int) -> tuple:
        model = self.context.model(model_id)
        config = CacheConfig(
            16, self.context.device("b200_hbf_sram_v1"), model,
            parallel_config=ParallelConfig(tensor_parallel_size=tp,
                                           data_parallel_size=8 // tp),
            prefix_cache_enabled=False,
        )
        return model, config

    def test_linear_sparse_and_full_kv_have_distinct_snapshots(self):
        pure, pure_cache = self._config("gdn2-1.3b-pure", 1)
        self.assertTrue(requires_prefix_snapshot(pure, pure_cache))
        pure_16 = snapshot_layout(pure, pure_cache, 16, 0)
        self.assertEqual(pure_16.linear_state_bytes, round(pure_cache.linear_state_bytes))
        self.assertGreater(pure_16.linear_state_bytes, 18 * 1024 * 1024)
        self.assertEqual((pure_16.window_bytes,
                          pure_16.compressed_history_delta_bytes), (0, 0))

        ced, ced_cache = self._config("deepseek-v4.1-flash-fp4", 8)
        ced_16 = snapshot_layout(ced, ced_cache, 16, 0)
        self.assertEqual(ced_16.window_bytes, 16 * 40 * 528)
        self.assertEqual(ced_16.compressed_history_delta_bytes, 16 * 890)
        self.assertEqual(ced_16.compressor_partial_bytes, 0)
        self.assertEqual(ced_16.engram_ngram_context_bytes, 48)
        ced_32 = snapshot_layout(ced, ced_cache, 32, 16)
        self.assertEqual(ced_32.compressed_history_delta_bytes, 16 * 890)

        sparse, sparse_cache = self._config("deepseek-v4-flash-fp4", 4)
        sparse_16 = snapshot_layout(sparse, sparse_cache, 16, 0)
        self.assertGreater(sparse_16.compressor_partial_bytes, 0)
        self.assertEqual(sparse_16.window_bytes, 16 * 43 * 1024)

        for model_id in ("kimi-k2.7-code-int4", "llama-3.1-405b-fp8"):
            model, cache = self._config(model_id, 8)
            self.assertFalse(requires_prefix_snapshot(model, cache))
            self.assertEqual(snapshot_layout(model, cache, 16, 0).stored_bytes, 0)

    def test_layer_pieces_conserve_the_checkpoint_and_history_delta(self):
        for model_id, tp in (
            ("qwen3.5-35b-a3b-fp8", 2),
            ("qwen3.5-397b-a17b-fp8", 8),
            ("kimi-linear-48b-a3b-bf16", 2),
            ("gdn2-1.3b-pure", 1),
            ("deepseek-v4-flash-fp4", 4),
            ("deepseek-v4.1-flash-fp4", 8),
            ("kimi-k2.7-code-int4", 8),
            ("llama-3.1-405b-fp8", 8),
        ):
            with self.subTest(model=model_id):
                model, cache = self._config(model_id, tp)
                for tokens, previous in ((16, 0), (32, 16), (128, 112)):
                    layout = snapshot_layout(model, cache, tokens, previous)
                    pieces = snapshot_pieces(model, cache, tokens, previous)
                    self.assertEqual(sum(piece.stored_bytes for piece in pieces),
                                     layout.stored_bytes)
                    self.assertEqual(sum(piece.stored_bytes for piece in pieces
                                         if piece.kind in {"compressed_kv", "indexer_cache"}),
                                     layout.compressed_history_delta_bytes)

    def test_finite_snapshot_lru_does_not_claim_evicted_prefixes(self):
        model, cache = self._config("gdn2-1.3b-pure", 1)
        first = snapshot_layout(model, cache, 16, 0)
        store = PrefixSnapshotStore(2 * first.stored_bytes)
        self.assertEqual(store.publish("a", first), (True, ()))
        self.assertEqual(store.publish("b", first), (True, ()))
        self.assertIsNotNone(store.get("a"))
        accepted, evicted = store.publish("c", first)
        self.assertTrue(accepted)
        self.assertEqual(evicted, ("b",))
        self.assertFalse(store.has("b"))
        self.assertEqual(store.used_bytes, 2 * first.stored_bytes)
        store.drop("a")
        self.assertEqual(store.used_bytes, first.stored_bytes)

    def test_stateful_prefix_blocks_require_real_snapshot_quota(self):
        device = self.context.device("b200_hbf_sram_v1")
        for model_id, tp in (("gdn2-1.3b-pure", 1),
                             ("deepseek-v4.1-flash-fp4", 8)):
            with self.subTest(model=model_id):
                model = self.context.model(model_id)
                quota = 1 << 30
                config = CacheConfig(
                    16, device, model,
                    parallel_config=ParallelConfig(tensor_parallel_size=tp,
                                                   data_parallel_size=8 // tp),
                    prefix_cache_enabled=True,
                    prefix_state_snapshots_enabled=True,
                    prefix_snapshot_capacity_bytes=quota,
                )
                self.assertTrue(config.prefix_caching)
                self.assertEqual(config.prefix_snapshot_capacity_bytes, quota)
                self.assertFalse(config.zero_token_kv)
        full = self.context.model("llama-3.1-405b-fp8")
        config = CacheConfig(
            16, device, full,
            parallel_config=ParallelConfig(tensor_parallel_size=8,
                                           data_parallel_size=1),
            prefix_cache_enabled=True,
        )
        self.assertTrue(config.prefix_caching)
        self.assertEqual(config.prefix_snapshot_capacity_bytes, 0)

    def test_allocator_hit_stops_at_first_missing_state_snapshot(self):
        manager = BlockManager(
            block_size=16, num_gpu_blocks=8, num_cpu_blocks=8,
            model="prefix-state-fixture", prefix_caching=True,
            cache_policy="vllm", watermark=0,
        )
        seed = Request(0, 32, 1, block_size=16, hash_ids=["a", "b"])
        manager.allocate(seed, scheduled_tokens=32)
        seed.num_computed_tokens = 32
        manager.commit_computed_context(seed, 32)
        manager.release_request_blocks(seed)
        probe = Request(1, 33, 1, block_size=16,
                        hash_ids=["a", "b", "new"])
        self.assertEqual(manager.kv_cache_manager.plan_reuse(probe).hit_tokens, 32)
        first, second = manager.kv_cache_manager.context_keys(probe, 2)
        available = {first}
        manager.kv_cache_manager.snapshot_available = available.__contains__
        self.assertEqual(manager.kv_cache_manager.plan_reuse(probe).hit_tokens, 16)
        available.clear()
        self.assertEqual(manager.kv_cache_manager.plan_reuse(probe).hit_tokens, 0)


if __name__ == "__main__":
    unittest.main()
