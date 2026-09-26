"""Lazy fabric effects and periodic wave units reproduce the per-operation path."""

from __future__ import annotations

import math
import os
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
IGNORED = {"resource_wave_template_hits", "resource_wave_template_misses",
           "resource_wave_busy_fallbacks"}


class LazyFabricEquivalenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ctx = HardwareContext.load(ROOT / "data")

    def _run(self, model_id: str, cluster_name: str, profile_name: str, lazy: bool):
        previous = os.environ.get("TOKENSIM_LAZY_FABRIC")
        os.environ["TOKENSIM_LAZY_FABRIC"] = "1" if lazy else "0"
        try:
            reset_g_time()
            env = simpy.Environment()
            cluster = ClusterConfig.from_file(ROOT / "data" / "clusters" / "hbf_arch_v1" / cluster_name)
            psla = PSLAConfig.from_file(ROOT / "data" / "psla" / "hbf_arch_v1" / f"{model_id}.json")
            engine = LLMEngine(
                env=env, block_size=16, batching="paged-attn",
                kv_transfer_config=cluster.effective_kv_transfer(),
                psla_config=psla, cluster_config=cluster, hardware=self.ctx,
                parallel_config=cluster.parallel_config,
                prefill_worker_pool_type="round_robin", decode_worker_pool_type="round_robin",
                max_parallem_sum=256, latency_backend_type="analytical",
                prefix_cache_enabled=False, dp_affinity_policy="stable_hash",
                memory_system_profile_path=str(
                    ROOT / "data" / "memory_systems" / "hbf_arch_v1" / profile_name
                ),
            )
            events: list[dict] = []
            engine.set_campaign_event_sink(events.append)
            requests = [
                Request(index, prompt, output, block_size=16,
                        arrival_timestamp=0.004 * index, session_root_id="0")
                for index, (prompt, output) in enumerate(((600, 6), (40, 9), (2100, 3), (70, 5)))
            ]
            engine.validate_request_capacity(requests)
            env.process(LLMSource(env, engine, requests, qps=4, distribution="uniform"))
            env.run()
            engine.raise_if_failed()
            fabrics = [worker.memory_system.fabric for worker in engine.workers
                       if getattr(worker.memory_system, "fabric", None) is not None]
            return events, fabrics
        finally:
            if previous is None:
                os.environ.pop("TOKENSIM_LAZY_FABRIC", None)
            else:
                os.environ["TOKENSIM_LAZY_FABRIC"] = previous

    def _compare(self, left, right, path=""):
        if isinstance(left, dict):
            self.assertEqual(set(left) - IGNORED, set(right) - IGNORED, path)
            for key in left:
                if key not in IGNORED:
                    self._compare(left[key], right[key], f"{path}.{key}")
        elif isinstance(left, (list, tuple)):
            self.assertEqual(len(left), len(right), path)
            for index, (a, b) in enumerate(zip(left, right)):
                self._compare(a, b, f"{path}[{index}]")
        elif isinstance(left, float) or isinstance(right, float):
            self.assertTrue(math.isclose(left, right, rel_tol=1e-9, abs_tol=1e-12),
                            f"{path}: {left} != {right}")
        else:
            self.assertEqual(left, right, path)

    def test_lazy_matches_exact_across_memory_paths(self):
        for model_id, cluster_name, profile_name in (
            ("qwen3.5-35b-a3b-fp8", "m1_a2_b200_tp2_dp4.json", "a2_b200_hbf_sram_v1.json"),
            ("kimi-linear-48b-a3b-bf16", "m3_a3_b200_tp2_dp4.json", "a3_b200_h3_hbm_hbf_v1.json"),
            ("gdn2-1.3b-pure", "m4_a2_b200_dp8.json", "a2_b200_hbf_sram_v1.json"),
            ("deepseek-v4-flash-fp4", "m5_a1_b200_tp4_dp2.json", "a1_b200_hbm_cm7v_ssd_v1.json"),
            ("llama-3.1-405b-fp8", "m8_a3_b200_tp8.json", "a3_b200_h3_hbm_hbf_v1.json"),
        ):
            with self.subTest(model=model_id, cluster=cluster_name):
                exact, exact_fabrics = self._run(model_id, cluster_name, profile_name, False)
                lazy, lazy_fabrics = self._run(model_id, cluster_name, profile_name, True)
                self.assertFalse(any(fabric.lazy for fabric in exact_fabrics))
                self.assertTrue(lazy_fabrics and all(fabric.lazy for fabric in lazy_fabrics))
                self.assertEqual(len(exact), len(lazy))
                for index, (a, b) in enumerate(zip(exact, lazy)):
                    self._compare(a, b, f"event[{index}]:{a.get('event_type')}")


if __name__ == "__main__":
    unittest.main()
