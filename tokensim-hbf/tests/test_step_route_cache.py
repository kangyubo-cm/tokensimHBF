"""A step shares immutable deterministic routes without mixing token bins."""

from __future__ import annotations

import unittest
from pathlib import Path

import simpy

from TokenSim.config.cluster_config import ClusterConfig
from TokenSim.config.psla_config import PSLAConfig
from TokenSim.hardware import HardwareContext
from TokenSim.llm.llm_engine import LLMEngine
from TokenSim.llm.llm_request import Request
from TokenSim.moe.config import MoEModelConfig
from TokenSim.moe.routing import ExpertRouting, StepRouteHistogramCache


class StepRouteCacheTest(unittest.TestCase):
    @staticmethod
    def router(seed=0, experts=256):
        config = MoEModelConfig(
            is_moe_model=True, num_experts=experts, num_experts_per_tok=8,
            num_moe_layers=1, routing={"distribution": "uniform",
                                       "synthetic_mode": "token_layer_uniform", "seed": seed},
        )
        return ExpertRouting(config)

    def test_shared_result_is_immutable_and_keys_keep_bin_and_model_identity(self):
        first = self.router()
        peer = self.router()
        changed_seed = self.router(seed=1)
        changed_experts = self.router(experts=512)
        cache = StepRouteHistogramCache()
        for router in (first, peer, changed_seed, changed_experts):
            router.step_cache = cache
        whole = first.synthetic_histogram_range(17, 0, 33, 4)
        self.assertIs(whole, peer.synthetic_histogram_range(17, 0, 33, 4))
        self.assertEqual((cache.misses, cache.hits), (1, 1))
        with self.assertRaises(TypeError):
            whole[0] = 99
        self.assertIsNot(whole, peer.synthetic_histogram_range(17, 0, 32, 4))
        self.assertIsNot(whole, peer.synthetic_histogram_range(17, 32, 1, 4))
        self.assertIsNot(whole, peer.synthetic_histogram_range(17, 0, 33, 5))
        self.assertIsNot(whole, changed_seed.synthetic_histogram_range(17, 0, 33, 4))
        self.assertIsNot(whole, changed_experts.synthetic_histogram_range(17, 0, 33, 4))
        self.assertEqual(cache.misses, 6)
        merged = {}
        for start, count in ((0, 32), (32, 1)):
            for expert, routes in peer.synthetic_histogram_range(17, start, count, 4).items():
                merged[expert] = merged.get(expert, 0) + routes
        self.assertEqual(merged, dict(whole))
        cache.clear()
        self.assertEqual(len(cache._items), 0)

    def test_engine_unbinds_shared_cache_after_memory_failure(self):
        root = Path(__file__).resolve().parents[1]
        ctx = HardwareContext.load(root / "data")
        cluster = ClusterConfig.from_file(
            root / "data/clusters/hbf_arch_v1/m1_a2_b200_tp2_dp4.json"
        )
        psla = PSLAConfig.from_file(
            root / "data/psla/hbf_arch_v1/qwen3.5-35b-a3b-fp8.json"
        )
        engine = LLMEngine(
            env=simpy.Environment(), block_size=16, batching="paged-attn",
            kv_transfer_config=cluster.effective_kv_transfer(),
            psla_config=psla, cluster_config=cluster, hardware=ctx,
            parallel_config=cluster.parallel_config,
            prefill_worker_pool_type="round_robin", decode_worker_pool_type="round_robin",
            max_parallem_sum=256, latency_backend_type="analytical",
            prefix_cache_enabled=False, dp_affinity_policy="stable_hash",
            memory_system_profile_path=str(
                root / "data/memory_systems/hbf_arch_v1/a2_b200_hbf_sram_v1.json"
            ),
        )
        worker = engine.workers[0]
        peers = engine.memory_peers(worker)
        def fail(*args, **kwargs):
            raise RuntimeError("route-cache-cleanup-probe")
        peers[0].memory_system.process_step = fail
        request = Request(0, 1, 1, block_size=16)
        request.scheduled_tokens = 1
        with self.assertRaisesRegex(RuntimeError, "route-cache-cleanup-probe"):
            worker.dynamic_batch([request])
        self.assertIsNone(worker.latency_backend.expert_routing.step_cache)
        self.assertTrue(all(peer.memory_system.router.step_cache is None for peer in peers))


if __name__ == "__main__":
    unittest.main()
