"""A0 HBM capacity and shared-array events across dense and sparse models."""

from __future__ import annotations

import unittest
import json
from pathlib import Path
from types import SimpleNamespace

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
from TokenSim.llm.llm_request import Request, RequestStatus, reset_g_time
from TokenSim.llm.llm_scheduler import LLMPagedAttnScheduler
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

    def test_final_rank_snapshot_exports_only_actual_a0_counters(self):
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
        req = Request(3, 1, 1, block_size=16)
        req.scheduled_tokens = 1
        system.process_step([req], 0.0, 0.0,
                            step_report={"prefill_tokens": 1, "kv_bytes": 0})
        system.release_request(req.id)
        snapshot = system.snapshot()
        json.dumps(snapshot)
        self.assertEqual(snapshot["hbm_active_request_state_bytes"], 0)
        self.assertEqual(snapshot["hbm_current_resident_bytes"], system.weight_bytes)
        self.assertEqual(snapshot["hbm_array_total_service_bytes"],
                         system.array.logical_bytes)
        self.assertNotIn("physical_page_read_bytes", snapshot)
        result = system.process_step(
            [Request(4, 1, 1, block_size=16)], 1.0, 0.0,
            step_report={"prefill_tokens": 1, "activation_bytes": 32},
        )
        self.assertTrue(all(row["busy_time_semantics"] == "per_resource"
                            for row in result["resource_events"]
                            if row["resource_kind"] == "hbm_array"))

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
            request.scheduled_tokens = 130000
        with self.assertRaises(WorkspaceInfeasibleError):
            for index, request in enumerate(requests):
                system.process_step([request], float(index), 0.0,
                                    step_report={"prefill_tokens": 130000})

    def test_structural_kv_writes_and_unknown_directions_are_separate(self):
        profile = HBMResidentProfile.from_file(
            ROOT / "data/memory_systems/hbf_arch_v1/a0_b200_hbm_resident_v1.json"
        )
        device = self.context.device(profile.device_id)
        for model_id, tp, expected in (
            ("llama-3.1-405b-fp8", 8,
             {"full_kv": 64512, "window_kv": 0,
              "compressed_main": 0, "compressed_index_key": 0}),
            ("deepseek-v4.1-flash-fp4", 8,
             {"full_kv": 0, "window_kv": 21120,
              "compressed_main": 288, "compressed_index_key": 68}),
            ("gdn2-1.3b-pure", 1,
             {"full_kv": 0, "window_kv": 0,
              "compressed_main": 0, "compressed_index_key": 0}),
        ):
            with self.subTest(model=model_id):
                model = self.context.model(model_id)
                parallel = ParallelConfig(tensor_parallel_size=tp,
                                          data_parallel_size=8 // tp)
                cache = CacheConfig(16, device, model,
                                    parallel_config=parallel,
                                    prefix_cache_enabled=False)
                system = HBMResidentMemorySystem(profile, model, device, cache)
                backend = build_latency_backend("analytical", device=device,
                                                model=model,
                                                parallel_config=parallel)
                req = Request(0, 1, 2, block_size=16)
                req.scheduled_tokens = 1
                baseline = backend.estimate_step_latency([req])
                result = system.process_step(
                    [req], 0.0, baseline, step_report=backend.last_step,
                )
                self.assertEqual(result["kv_structural_write_bytes"], expected)
                total_only = [row for row in result["resource_events"]
                              if row["status"] == "modeled_total_only"]
                self.assertTrue(all(row["logical_read_bytes"] is None
                                    and row["logical_write_bytes"] is None
                                    and row["direction_status"] == "not_modeled"
                                    for row in total_only))
                if model_id == "llama-3.1-405b-fp8":
                    full = [row for row in result["resource_events"]
                            if row["tensor_class"] == "kv_full"]
                    self.assertEqual(sum(row["logical_write_bytes"] for row in full),
                                     64512)
                if model_id.startswith("deepseek-v4.1"):
                    req.generation_idx = 1
                    req.num_computed_tokens = 1
                    req.scheduled_tokens = 1
                    baseline = backend.estimate_step_latency([req])
                    second = system.process_step(
                        [req], 1.0, baseline, step_report=backend.last_step,
                    )
                    self.assertEqual(second["kv_structural_write_bytes"], {
                        "full_kv": 0, "window_kv": 21120,
                        "compressed_main": 1152, "compressed_index_key": 272,
                    })

    def test_real_scheduler_preempts_recomputes_and_releases_a0_residency(self):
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
        tiny_allocator = SimpleNamespace(
            block_size=16, num_gpu_blocks=2, num_cpu_blocks=8,
            model="finite-a0-fixture", prefix_caching=False,
        )
        scheduler = LLMPagedAttnScheduler(
            id=0, cache_config=tiny_allocator, max_parallem_sum=10,
            max_occupy_ratio=1, on_preempt=lambda req: system.release_request(req.id),
        )
        requests = [Request(i, 16, 3, block_size=16) for i in range(2)]
        for req in requests:
            req.arrive(SimpleNamespace(now=float(req.id)))
        scheduler.add_requests(requests)

        def step(now):
            output = scheduler.schedule_output()
            if output.running:
                token_count = sum(req.step_tokens for req in output.running)
                prefill = sum(req.step_tokens for req in output.running if req.is_prefill)
                system.process_step(
                    output.running, now, 0.0,
                    step_report={"prefill_tokens": prefill,
                                 "decode_tokens": token_count - prefill,
                                 "kv_bytes": 0},
                )
                for req in output.running:
                    req.advance(SimpleNamespace(now=now), 0.01,
                                len(output.running))
                scheduler.update(output.running)
                for req in output.running:
                    if req.is_done:
                        system.release_request(req.id)
            return output

        first = step(1.0)
        self.assertEqual(len(first.running), 2)
        self.assertEqual(set(system.request_tokens), {0, 1})
        second = step(2.0)
        self.assertEqual([req.id for req in second.preempted], [1])
        self.assertEqual(requests[1].status, RequestStatus.WAITING)
        self.assertTrue(requests[1].needs_recompute)
        self.assertNotIn(1, system.request_tokens)
        for now in range(3, 12):
            if all(req.is_done for req in requests):
                break
            step(float(now))
        self.assertTrue(all(req.is_done for req in requests))
        self.assertGreater(requests[1].recomputation_count, 0)
        self.assertFalse(system.request_tokens)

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
