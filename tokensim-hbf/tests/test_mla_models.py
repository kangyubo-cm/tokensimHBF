"""Model catalog entries of the HBF study and multi-head latent attention."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from TokenSim.config.cache_config import CacheConfig
from TokenSim.config.parallel_config import ParallelConfig
from TokenSim.hardware import HardwareContext
from TokenSim.operator_data.workload import generation_attention_work

REPO_ROOT = Path(__file__).resolve().parents[1]
HF_CONFIGS = REPO_ROOT / "data" / "models" / "hf_configs"

# model_id -> bundled Hugging Face config it was transcribed from.
TRANSCRIBED = {
    "qwen3-4b": "qwen3-4b-config.json",
    "qwen3-32b": "qwen3-32b-config.json",
    "llama-3.1-405b": "llama-3.1-405b-config.json",
    "deepseek-v3.2": "deepseek-v3.2-685b-a37b-config.json",
    "glm-5.2": "glm-5.2-753b-config.json",
    "kimi-k2.7": "kimi-k2.7-code-1.1t-config.json",
    "minimax-m2.7": "minimax-m2.7-229b-config.json",
}


def hf_kv_bytes_per_token(config: dict) -> int:
    """KV-cache bytes per token (bf16) straight from a Hugging Face config."""
    text = config.get("text_config") or config
    layers = text["num_hidden_layers"]
    if text.get("kv_lora_rank"):
        return (text["kv_lora_rank"] + text["qk_rope_head_dim"]) * 2 * layers
    head_dim = text.get("head_dim") or text["hidden_size"] // text["num_attention_heads"]
    return 2 * text["num_key_value_heads"] * head_dim * 2 * layers


class TranscribedModelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ctx = HardwareContext.load(REPO_ROOT / "data")

    def test_kv_bytes_match_the_hugging_face_configs(self):
        for model_id, filename in TRANSCRIBED.items():
            with self.subTest(model=model_id):
                config = json.loads((HF_CONFIGS / filename).read_text())
                self.assertEqual(self.ctx.model(model_id).kv_cache_bytes_per_token(), hf_kv_bytes_per_token(config))

    def test_parameter_counts_match_published_sizes(self):
        # Published totals without MTP layers; 3% tolerance covers norms/biases.
        published = {
            "qwen3-4b": 4.02e9,
            "qwen3-32b": 32.8e9,
            "llama-3.1-405b": 405.9e9,
            "deepseek-v3.2": 671e9,
            "kimi-k2.7": 1.04e12,
            "minimax-m2.7": 229e9,
        }
        for model_id, total in published.items():
            with self.subTest(model=model_id):
                self.assertAlmostEqual(self.ctx.model(model_id).total_params() / total, 1.0, delta=0.03)

    def test_old_roofline_names_still_resolve(self):
        for alias in ("Qwen3-32B", "Llama-3.1-405B", "DeepSeek-V3.2-685B", "GLM-5.2-753B", "MiniMax-M2.7-229B"):
            self.assertIn(alias, self.ctx.models)


class MultiHeadLatentAttentionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ctx = HardwareContext.load(REPO_ROOT / "data")
        cls.model = cls.ctx.model("deepseek-v3.2")

    def test_latent_cache_is_replicated_across_tensor_parallel_ranks(self):
        # A single rank must hold all 671B weights: use a large-memory variant.
        device = self.ctx.device("b200_sxm", {"memory": {"capacity_bytes": 2048 * (1 << 30)}})
        per_layer = (512 + 64) * 2
        for tp in (1, 8):
            with self.subTest(tp=tp):
                cache = CacheConfig(
                    16,
                    device,
                    self.model,
                    parallel_config=ParallelConfig(tensor_parallel_size=tp),
                )
                self.assertEqual(cache.size_per_token, per_layer * self.model.num_layers)
                self.assertEqual(cache.size_per_token_unsharded, per_layer * self.model.num_layers)

    def test_gqa_cache_is_sharded_by_kv_heads(self):
        model = self.ctx.model("qwen3-32b")
        cache = CacheConfig(16, self.ctx.device("h100_sxm"), model, parallel_config=ParallelConfig(tensor_parallel_size=8))
        self.assertEqual(cache.size_per_token, 2 * 1 * 128 * 2 * 64)
        self.assertEqual(cache.size_per_token_unsharded, 8 * cache.size_per_token)

    def test_shared_latent_is_read_once_in_decode(self):
        args = (4, 4096, 16, 1, 576, "bf16", "bf16")
        separate = generation_attention_work(*args)
        shared = generation_attention_work(*args, kv_shared=True)
        self.assertEqual(shared.kv_bytes * 2, separate.kv_bytes)
        self.assertEqual(shared.flops, separate.flops)

    def test_attention_parameters_follow_the_mla_projections(self):
        m = self.model
        h, heads = m.hidden_size, m.num_attention_heads
        expected = (
            h * 1536 + 1536 * heads * 192  # q_a, q_b
            + h * (512 + 64)  # kv_a
            + 512 * heads * (128 + 128)  # kv_b
            + heads * 128 * h  # o_proj
        )
        self.assertEqual(m.attention_params_per_layer(), expected)


if __name__ == "__main__":
    unittest.main()
