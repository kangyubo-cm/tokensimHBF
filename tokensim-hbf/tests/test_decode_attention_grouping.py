"""Bucketed vs ragged pricing of decode attention."""

from __future__ import annotations

import unittest
from pathlib import Path

from TokenSim.config.parallel_config import ParallelConfig
from TokenSim.errors import ConfigurationError
from TokenSim.hardware import HardwareContext
from TokenSim.latency import build_latency_backend
from tests.test_architecture_boundaries import _LatencyRequest

REPO_ROOT = Path(__file__).resolve().parents[1]


class DecodeAttentionGroupingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        ctx = HardwareContext.load(REPO_ROOT / "data")
        cls.device = ctx.device("h100_sxm")
        cls.package = ctx.operator_package("h100_sxm", "vllm")
        cls.model = ctx.model("qwen3-32b")

    def _backend(self, grouping: str):
        return build_latency_backend(
            "operator_table",
            device=self.device,
            model=self.model,
            package=self.package,
            table_device=self.device,
            parallel_config=ParallelConfig(tensor_parallel_size=8),
            decode_attention_grouping=grouping,
        )

    @staticmethod
    def _decode(prefill_lens):
        return [_LatencyRequest(prefill_len=n, generation_idx=1, is_prefill=False) for n in prefill_lens]

    def test_uniform_contexts_price_the_same(self):
        # KV length 1024 (prompt + the token being decoded) is a bucket boundary.
        batch = self._decode([1023] * 16)
        self.assertEqual(
            self._backend("ragged").estimate_step_latency(batch),
            self._backend("bucketed").estimate_step_latency(batch),
        )

    def test_ragged_uses_the_exact_context(self):
        # Bucketed pricing rounds KV 1001 up to 1024; ragged prices 1001.
        batch = self._decode([1000] * 16)
        self.assertLess(
            self._backend("ragged").estimate_step_latency(batch),
            self._backend("bucketed").estimate_step_latency(batch),
        )

    def test_ragged_pays_the_kernel_fixed_cost_once(self):
        batch = self._decode([300 + 400 * i for i in range(16)])
        ragged = self._backend("ragged")
        bucketed = self._backend("bucketed")
        self.assertLess(ragged.estimate_step_latency(batch), bucketed.estimate_step_latency(batch))
        # Still at least the cost of the same batch at its shortest context.
        shortest = self._backend("ragged").estimate_step_latency(self._decode([300] * 16))
        self.assertGreater(ragged.estimate_step_latency(batch), shortest)
        self.assertEqual(ragged.describe()["decode_attention_grouping"], "ragged")

    def test_unknown_grouping_is_rejected(self):
        with self.assertRaises(ConfigurationError):
            self._backend("per_request")


if __name__ == "__main__":
    unittest.main()
