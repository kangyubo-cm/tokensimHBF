from collections import Counter
from types import SimpleNamespace
import unittest

from TokenSim.latency.operator_table import OperatorTableLatencyBackend


class AttentionDispatchTest(unittest.TestCase):
    def backend(self, mla=False):
        calls = []
        backend = SimpleNamespace(
            attention_dispatch_by_query_length=True, model=SimpleNamespace(is_mla=mla),
            mixed_decode_attention=True, decode_attention_grouping="ragged", ragged_profile=None,
            _bucket=lambda n: n,
            _attention_prefill=lambda b, q, kv, w: calls.append(("prefill", b, q, kv)) or 100.0,
            _attention_decode=lambda b, kv, w: calls.append(("decode", b, kv)) or 10.0,
            _attention_mixed_decode=lambda b, kv, q, w: calls.append(("mixed", b, kv, q)) or 20.0,
        )
        return backend, calls

    def test_single_token_prefill_uses_the_single_query_kernel(self):
        backend, calls = self.backend()
        latency = OperatorTableLatencyBackend._attention_core(
            backend, Counter({(1, 3910): 1}), Counter(), [], window=0,
        )
        self.assertEqual(latency, 10.0)
        self.assertEqual(calls, [("decode", 1, 3910)])

    def test_single_query_context_joins_decode_rows_of_a_mixed_batch(self):
        backend, calls = self.backend()
        OperatorTableLatencyBackend._attention_core(
            backend, Counter({(1, 300): 1, (16, 16): 1}), Counter({100: 1}), [100], window=0,
        )
        self.assertEqual(calls, [("prefill", 1, 16, 16), ("mixed", 2, 200, 16)])

    def test_mla_does_not_inherit_softmax_dispatch_without_evidence(self):
        backend, calls = self.backend(mla=True)
        OperatorTableLatencyBackend._attention_core(
            backend, Counter({(1, 3910): 1}), Counter(), [], window=0,
        )
        self.assertEqual(calls, [("prefill", 1, 1, 3910)])


if __name__ == "__main__":
    unittest.main()
