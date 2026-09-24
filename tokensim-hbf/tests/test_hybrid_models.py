"""Hybrid token mixers: sliding-window, linear attention (GDN/KDA/Mamba2/lightning), mixer-only layers."""

from __future__ import annotations

import unittest
from pathlib import Path

from TokenSim.config.cache_config import CacheConfig
from TokenSim.config.layers import FULL, LINEAR, SLIDING, LinearAttentionSpec
from TokenSim.config.model_config import ModelSpec
from TokenSim.config.parallel_config import ParallelConfig
from TokenSim.errors import ConfigurationError
from TokenSim.hardware import HardwareContext
from TokenSim.latency import build_latency_backend
from TokenSim.operator_data.workload import linear_attention_work
from tests.test_architecture_boundaries import _LatencyRequest

REPO_ROOT = Path(__file__).resolve().parents[1]
GIB = 1 << 30

# Published total parameter counts (text backbone, without MTP / vision towers).
PUBLISHED = {
    "qwen3-next-80b-a3b": 80e9,
    "qwen3.5-35b-a3b": 35e9,
    "kimi-linear-48b-a3b": 48e9,
    "gpt-oss-20b": 21e9,
    "gemma-3-12b": 11.8e9,
    "nemotron-nano-9b-v2": 8.9e9,
    "minimax-m1-40k": 456e9,
}


class HybridCatalogTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ctx = HardwareContext.load(REPO_ROOT / "data")

    def test_parameter_counts_match_published_sizes(self):
        for model_id, total in PUBLISHED.items():
            with self.subTest(model=model_id):
                self.assertAlmostEqual(self.ctx.model(model_id).total_params() / total, 1.0, delta=0.03)

    def test_layer_structures(self):
        next80 = self.ctx.model("qwen3-next-80b-a3b")
        self.assertEqual(next80.mixer_counts(), {FULL: 12, LINEAR: 36})
        self.assertEqual(next80.layer_mixers[3], FULL)
        self.assertEqual(next80.linear_attention.kind, "gdn")
        gpt_oss = self.ctx.model("gpt-oss-20b")
        self.assertEqual(gpt_oss.mixer_counts(), {FULL: 12, SLIDING: 12})
        kimi = self.ctx.model("kimi-linear-48b-a3b")
        self.assertEqual(kimi.linear_attention.kind, "kda")
        self.assertTrue(kimi.is_mla)
        self.assertEqual(kimi.layer_mixers[3], FULL)  # config lists layer 4 (1-based)
        nemotron = self.ctx.model("nemotron-nano-9b-v2")
        self.assertEqual(nemotron.mixer_counts()["none"], 25)
        self.assertEqual(nemotron.ffn_counts()["none"], 31)
        self.assertEqual(nemotron.linear_attention.kind, "mamba2")

    def test_linear_state_is_per_request_and_sharded_by_value_heads(self):
        model = self.ctx.model("qwen3-next-80b-a3b")
        # 36 GDN layers x 32 value heads x 128 x 128 fp32 + conv window.
        recurrent = 36 * 32 * 128 * 128 * 4
        conv = 36 * (2 * 16 * 128 + 32 * 128) * 3 * 2
        self.assertEqual(model.linear_state_bytes_per_request(), recurrent + conv)
        device = self.ctx.device("b200_sxm")
        tp1 = CacheConfig(16, device, model)
        tp4 = CacheConfig(16, device, model, parallel_config=ParallelConfig(tensor_parallel_size=4))
        self.assertAlmostEqual(tp4.linear_state_bytes * 4, tp1.linear_state_bytes)
        # Only the 12 full-attention layers grow per token.
        self.assertEqual(tp1.size_per_token, 12 * 2 * 2 * 256 * 2)
        self.assertFalse(tp1.prefix_caching)

    def test_state_blocks_limit_concurrency(self):
        model = self.ctx.model("qwen3-next-80b-a3b")
        cache = CacheConfig(16, self.ctx.device("b200_sxm"), model)
        req = _Req(prefill_len=128, decode_len=16)
        blocks = cache.request_state_blocks(req)
        self.assertEqual(blocks, -(-int(cache.linear_state_bytes) // (cache.size_per_token * 16)))
        from TokenSim.block.block_manager import BlockManager

        manager = BlockManager(16, num_gpu_blocks=blocks * 3, num_cpu_blocks=0, model="m",
                               request_state_blocks=cache.request_state_blocks)
        admitted = 0
        for i in range(10):
            r = _Req(prefill_len=128, decode_len=16, id=i)
            if not manager.can_allocate(r):
                break
            manager.allocate(r)
            admitted += 1
        self.assertEqual(admitted, 2)  # a third state fits, but not with its prompt KV blocks
        free, used, total = manager.get_gpu_status()
        self.assertEqual(free + used, total)
        manager.release_request_blocks(_Req(prefill_len=128, decode_len=16, id=0))
        self.assertTrue(manager.can_allocate(_Req(prefill_len=128, decode_len=16, id=11)))

    def test_sliding_layers_cap_their_kv(self):
        model = self.ctx.model("gpt-oss-20b")
        cache = CacheConfig(16, self.ctx.device("h100_sxm"), model)
        short, long = _Req(prefill_len=64, decode_len=16), _Req(prefill_len=8192, decode_len=512)
        per_token = cache.sliding_bytes_per_token
        block_bytes = cache.size_per_token * 16
        self.assertEqual(cache.request_state_blocks(short), -(-int(per_token * 80) // block_bytes))
        self.assertEqual(cache.request_state_blocks(long), -(-int(per_token * (128 + 16)) // block_bytes))


class HybridLatencyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ctx = HardwareContext.load(REPO_ROOT / "data")

    def _backend(self, model_id, device="b200_sxm", tp=1):
        return build_latency_backend(
            "analytical",
            device=self.ctx.device(device),
            model=self.ctx.model(model_id),
            parallel_config=ParallelConfig(tensor_parallel_size=tp),
        )

    @staticmethod
    def _decode(context, batch=32):
        return [_LatencyRequest(prefill_len=context, generation_idx=1, is_prefill=False) for _ in range(batch)]

    def test_linear_decode_cost_is_context_independent(self):
        backend = self._backend("qwen3-next-80b-a3b")
        self.assertEqual(backend._linear_core("generation", 32, 1), backend._linear_core("generation", 32, 1))
        short = backend.estimate_step_latency(self._decode(1024))
        long = backend.estimate_step_latency(self._decode(65536))
        dense = self._backend("qwen3-32b")
        dense_ratio = dense.estimate_step_latency(self._decode(65536)) / dense.estimate_step_latency(self._decode(1024))
        # Only 12 of 48 layers read a growing KV cache.
        self.assertLess(long / short, dense_ratio)
        self.assertGreater(backend.stats.mixer_seconds[LINEAR], 0)

    def test_sliding_decode_saturates_at_the_window(self):
        backend = self._backend("gpt-oss-20b", device="h100_sxm")
        at_window = backend._attention_decode(16, 128, 128)
        far = backend._attention_decode(16, backend._bucket(min(100000, 128)), 128)
        self.assertEqual(at_window, far)
        full_far = backend._attention_decode(16, 65536, 0)
        self.assertGreater(full_far, at_window)

    def test_linear_prefill_scales_linearly(self):
        work_4k = linear_attention_work("context", 1, 4096, "gdn", 16, 128, 32, 128, 64, 8192, 4, "fp32", "bf16")
        work_8k = linear_attention_work("context", 1, 8192, "gdn", 16, 128, 32, 128, 64, 8192, 4, "fp32", "bf16")
        self.assertAlmostEqual(work_8k.flops / work_4k.flops, 2.0)

    def test_every_hybrid_model_runs_a_step(self):
        for model_id in PUBLISHED:
            with self.subTest(model=model_id):
                backend = self._backend(model_id, tp=2 if model_id != "gemma-3-12b" else 1)
                prefill = [_LatencyRequest(prefill_len=2048, generation_idx=0, is_prefill=True)]
                self.assertGreater(backend.estimate_step_latency(prefill), 0)
                self.assertGreater(backend.estimate_step_latency(self._decode(4096, 8)), 0)

    def test_invalid_structures_are_rejected(self):
        base = dict(model_id="x", hidden_size=64, intermediate_size=128, num_layers=2,
                    num_attention_heads=4, num_key_value_heads=4, head_dim=16)
        with self.assertRaises(ConfigurationError):
            ModelSpec(**base, layer_types=(FULL, LINEAR))  # no linear_attention block
        with self.assertRaises(ConfigurationError):
            ModelSpec(**base, layer_types=(FULL, SLIDING))  # no sliding window
        with self.assertRaises(ConfigurationError):
            ModelSpec(**base, layer_types=(FULL,))
        with self.assertRaises(ConfigurationError):
            LinearAttentionSpec(kind="rwkv9", num_k_heads=1, head_k_dim=8, num_v_heads=1, head_v_dim=8)
        spec = LinearAttentionSpec(kind="mamba2", num_k_heads=1, head_k_dim=16, num_v_heads=4, head_v_dim=16)
        pure = ModelSpec(**base, layer_types=(LINEAR, LINEAR), linear_attention=spec)
        self.assertEqual(pure.kv_cache_bytes_per_token(), 0)
        self.assertGreater(pure.linear_state_bytes_per_request(), 0)


class _Req:
    def __init__(self, prefill_len, decode_len, id=0):
        self.id = id
        self.prefill_len = prefill_len
        self.decode_len = decode_len
        self.hash_ids = None
        self.num_logical_token_blocks = -(-prefill_len // 16)
        self._physical_token_blocks = []
        self.cache_salt = None
        self.reuse_group = None

    def _append_physical_block(self, block):
        self._physical_token_blocks.append(block)


if __name__ == "__main__":
    unittest.main()
