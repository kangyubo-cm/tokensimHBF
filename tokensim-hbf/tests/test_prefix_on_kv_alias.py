"""Full-KV prefix blocks retain one finite near-cache identity across requests."""

from __future__ import annotations

import unittest
from pathlib import Path

import simpy

from TokenSim.config.cluster_config import ClusterConfig
from TokenSim.config.psla_config import PSLAConfig
from TokenSim.hardware import HardwareContext
from TokenSim.llm.llm_engine import LLMEngine
from TokenSim.llm.llm_request import Request, reset_g_time
from util.request import LLMSource


ROOT = Path(__file__).resolve().parents[1]


class PrefixOnKVAliasTest(unittest.TestCase):
    def test_a3_hbm_retains_shared_gqa_prefix_tile_without_copy(self):
        reset_g_time()
        env = simpy.Environment()
        context = HardwareContext.load(ROOT / "data")
        cluster = ClusterConfig.from_file(
            ROOT / "data/clusters/hbf_arch_v1/m8_a3_b200_tp8.json"
        )
        psla = PSLAConfig.from_file(
            ROOT / "data/psla/hbf_arch_v1/llama-3.1-405b-fp8.json"
        )
        engine = LLMEngine(
            env=env, block_size=16, batching="paged-attn",
            kv_transfer_config=cluster.effective_kv_transfer(),
            psla_config=psla, cluster_config=cluster, hardware=context,
            parallel_config=cluster.parallel_config,
            prefill_worker_pool_type="round_robin",
            decode_worker_pool_type="round_robin",
            max_parallem_sum=256, latency_backend_type="analytical",
            prefix_cache_enabled=True, dp_affinity_policy="stable_hash",
            memory_system_profile_path=str(
                ROOT / "data/memory_systems/hbf_arch_v1/a3_b200_h3_hbm_hbf_prefix_on_v1.json"
            ),
        )
        requests = [Request(index, 32, 1, block_size=16,
                            arrival_timestamp=10.0 * index,
                            session_root_id="same") for index in range(2)]
        for req in requests:
            req.hash_ids = ["same-a", "same-b"]
        env.process(LLMSource(env, engine, requests, qps=4,
                              distribution="uniform"))
        env.run(until=5.0)
        self.assertTrue(requests[0].is_done)
        memory = engine.workers[0].memory_system
        prefix_key = engine.workers[0].scheduler.block_manager.kv_cache_manager.context_keys(
            requests[0], 1
        )[0]
        shared = ("prefix_kv", prefix_key, 0)
        stack = memory.prefix_block_location[(prefix_key, 0)]
        self.assertIn(shared, memory.caches[stack].entries)
        before_hits = memory.stats["cache_hits"]
        before_hbf_read = memory.stats["h2f_read_bytes"]
        env.run()
        engine.raise_if_failed()
        self.assertTrue(requests[1].is_done)
        self.assertEqual(requests[1].cached_prefill_tokens, 16)
        self.assertGreater(memory.stats["cache_hits"], before_hits)
        self.assertLess(memory.stats["h2f_read_bytes"] - before_hbf_read,
                        100 * 1024 * 1024)
        self.assertEqual(sum(shared in cache.entries for cache in memory.caches), 1)


if __name__ == "__main__":
    unittest.main()
