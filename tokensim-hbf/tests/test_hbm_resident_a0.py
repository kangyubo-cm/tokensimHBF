"""A0 HBM capacity and shared-array events across dense and sparse models."""

from __future__ import annotations

import unittest
from pathlib import Path

import simpy

from TokenSim.config.cluster_config import ClusterConfig
from TokenSim.config.cache_config import CacheConfig
from TokenSim.config.parallel_config import ParallelConfig
from TokenSim.config.psla_config import PSLAConfig
from TokenSim.hardware import HardwareContext
from TokenSim.hardware.hbm_resident import HBMResidentProfile, HBMResidentMemorySystem
from TokenSim.errors import WorkspaceInfeasibleError
from TokenSim.latency import build_latency_backend
from TokenSim.llm.llm_engine import LLMEngine
from TokenSim.llm.llm_request import Request, reset_g_time
from util.request import LLMSource


ROOT = Path(__file__).resolve().parents[1]


class HBMResidentA0Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.context = HardwareContext.load(ROOT / "data")

    def test_profile_capacity_and_shared_array_source(self):
        profile = HBMResidentProfile.from_file(
            ROOT / "data/memory_systems/hbf_arch_v1/a0_b200_hbm_resident_v1.json"
        )
        device = self.context.device(profile.device_id)
        self.assertEqual(profile.capacity_bytes, 193273528320)
        self.assertEqual(profile.array_read_bytes_per_s,
                         profile.array_write_bytes_per_s)
        self.assertEqual(device.memory_bandwidth_bytes_per_s.value, 8e12)

    def test_all_eight_selected_models_fit_a_causal_a0_step(self):
        profile = HBMResidentProfile.from_file(
            ROOT / "data/memory_systems/hbf_arch_v1/a0_b200_hbm_resident_v1.json"
        )
        device = self.context.device(profile.device_id)
        selected = (
            ("qwen3.5-35b-a3b-fp8", 2),
            ("qwen3.5-397b-a17b-fp8", 8),
            ("kimi-linear-48b-a3b-bf16", 2),
            ("gdn2-1.3b-pure", 1),
            ("deepseek-v4-flash-fp4", 4),
            ("deepseek-v4.1-flash-fp4", 8),
            ("kimi-k2.7-code-int4", 8),
            ("llama-3.1-405b-fp8", 8),
        )
        for model_id, tp in selected:
            with self.subTest(model=model_id):
                model = self.context.model(model_id)
                parallel = ParallelConfig(tensor_parallel_size=tp,
                                          data_parallel_size=8 // tp)
                cache = CacheConfig(16, device, model,
                                    parallel_config=parallel,
                                    prefix_cache_enabled=False)
                system = HBMResidentMemorySystem(profile, model, device, cache)
                backend = build_latency_backend(
                    "analytical", device=device, model=model,
                    parallel_config=parallel,
                )
                req = Request(0, 1, 1, block_size=16)
                req.scheduled_tokens = 1
                baseline = backend.estimate_step_latency([req])
                result = system.process_step(
                    [req], 0.0, baseline, step_report=backend.last_step,
                )
                self.assertGreaterEqual(result["exposed_stall_s"], 0)
                self.assertLessEqual(
                    result["counter"]["counters"]["hbm_resident_bytes"],
                    system.capacity_bytes,
                )
                self.assertEqual(system.weight_bytes,
                                 round(cache.model_param_size))

    def test_hbm_resident_set_rejects_oversubscribed_long_context_batch(self):
        profile = HBMResidentProfile.from_file(
            ROOT / "data/memory_systems/hbf_arch_v1/a0_b200_hbm_resident_v1.json"
        )
        device = self.context.device(profile.device_id)
        model = self.context.model("llama-3.1-405b-fp8")
        cache = CacheConfig(
            16, device, model,
            parallel_config=ParallelConfig(tensor_parallel_size=8,
                                           data_parallel_size=1),
            prefix_cache_enabled=False,
        )
        system = HBMResidentMemorySystem(profile, model, device, cache)
        requests = [Request(index, 130001, 1, block_size=16)
                    for index in range(16)]
        for request in requests:
            request.num_computed_tokens = 130000
            request.scheduled_tokens = 1
        with self.assertRaises(WorkspaceInfeasibleError):
            system.process_step(requests, 0.0, 0.0,
                                step_report={"prefill_tokens": 16})

    def test_one_request_dense_and_ced_emit_all_tp_hbm_resources(self):
        profile_path = ROOT / "data/memory_systems/hbf_arch_v1/a0_b200_hbm_resident_v1.json"
        cluster = ClusterConfig.from_file(
            ROOT / "data/clusters/hbf_arch_v1/m8_a0_b200_tp8.json"
        )
        for model_id in ("llama-3.1-405b-fp8", "deepseek-v4.1-flash-fp4"):
            with self.subTest(model=model_id):
                reset_g_time()
                env = simpy.Environment()
                psla = PSLAConfig.from_file(
                    ROOT / "data/psla/hbf_arch_v1" / f"{model_id}.json"
                )
                engine = LLMEngine(
                    env=env, block_size=16, batching="paged-attn",
                    kv_transfer_config=cluster.effective_kv_transfer(),
                    psla_config=psla, cluster_config=cluster, hardware=self.context,
                    parallel_config=cluster.parallel_config,
                    prefill_worker_pool_type="round_robin",
                    decode_worker_pool_type="round_robin",
                    max_parallem_sum=256, latency_backend_type="analytical",
                    prefix_cache_enabled=False, dp_affinity_policy="stable_hash",
                    memory_system_profile_path=str(profile_path),
                )
                events = []
                engine.set_campaign_event_sink(events.append)
                req = Request(0, 1, 1, block_size=16, arrival_timestamp=0.0,
                              session_root_id="0")
                engine.validate_request_capacity([req])
                env.process(LLMSource(env, engine, [req], qps=4,
                                      distribution="uniform"))
                env.run()
                engine.raise_if_failed()
                self.assertTrue(req.is_done)
                resource_events = [event for event in events
                                   if event["event_type"] == "resource"]
                self.assertEqual({event["rank_id"] for event in resource_events},
                                 set(range(8)))
                kinds = {event["payload"]["resource_kind"]
                         for event in resource_events}
                self.assertIn("hbm_array", kinds)
                self.assertIn("hbm_capacity", kinds)
                self.assertNotIn("hbf_media_bus", kinds)
                self.assertTrue(all(event["payload"]["occupancy_bytes"]
                                    <= event["payload"]["capacity_bytes"]
                                    for event in resource_events
                                    if event["payload"]["resource_kind"] == "hbm_capacity"))
                if model_id.startswith("deepseek"):
                    self.assertIn("engram_table", {
                        event["payload"]["tensor_class"] for event in resource_events
                    })


if __name__ == "__main__":
    unittest.main()
