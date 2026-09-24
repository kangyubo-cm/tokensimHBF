import unittest
from types import SimpleNamespace

from TokenSim.latency.operator_table import OperatorTableLatencyBackend
from TokenSim.operator_data.workload import context_attention_work, prefix_attention_work, work_for_table


class PrefixAttentionTest(unittest.TestCase):
    def test_no_prefix_matches_square_work(self):
        a = context_attention_work(2, 128, 32, 8, 128, "bf16", "bf16")
        b = prefix_attention_work(2, 128, 0, 32, 8, 128, "bf16", "bf16")
        self.assertEqual((a.flops, a.activation_bytes, a.kv_bytes), (b.flops, b.activation_bytes, b.kv_bytes))

    def test_prefix_reads_do_not_write_old_keys_again(self):
        a = prefix_attention_work(1, 8, 1024, 32, 8, 128, "bf16", "bf16")
        self.assertEqual(a.kv_bytes, (1024 + 2 * 8) * 2 * 8 * 128 * 2)
        self.assertEqual(a.flops, 4 * 8 * (1024 + 4) * 32 * 128)

    def test_window_bounds_the_attended_keys(self):
        a = prefix_attention_work(1, 8, 1024, 32, 8, 128, "bf16", "bf16", 64)
        self.assertEqual(a.flops, 4 * 8 * 64 * 32 * 128)

    def test_measured_rectangle_does_not_scale_fixed_cost(self):
        calls = []
        backend = SimpleNamespace(model=SimpleNamespace(is_mla=False, activation_dtype="bf16", kv_cache_dtype="bf16", qk_head_dim=128),
            heads_local=32, kv_heads_local=8, package=SimpleNamespace(tables={"prefix_attention": [True]}),
            _query=lambda table, key: calls.append((table, key)) or SimpleNamespace(latency_us=15.0))
        result = OperatorTableLatencyBackend._attention_prefill(backend, 1, 8, 1024)
        self.assertEqual(result, 15.0)
        self.assertEqual(calls[0][0], "prefix_attention")
        self.assertEqual(calls[0][1]["cached_seq_len"], 1016)
        self.assertGreater(work_for_table(*calls[0]).kv_bytes, 0)


if __name__ == "__main__":
    unittest.main()
