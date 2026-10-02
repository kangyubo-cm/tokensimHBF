"""M1/M2 finite HBF execution through TP ranks, active experts, state and KV."""

from __future__ import annotations

import unittest
from pathlib import Path

import simpy

from TokenSim.config.cluster_config import ClusterConfig
from TokenSim.config.psla_config import PSLAConfig
from TokenSim.hardware import HardwareContext
from TokenSim.hardware.campaign_memory import MemorySystemProfile
from TokenSim.hardware.hybrid_moe_memory import HybridMoeMemorySystem
from TokenSim.latency import build_latency_backend
from TokenSim.llm.llm_engine import LLMEngine
from TokenSim.llm.llm_request import Request, reset_g_time
from TokenSim.moe.placement import build_expert_placement
from TokenSim.config.parallel_config import ParallelConfig
from util.request import LLMSource


ROOT = Path(__file__).resolve().parents[1]


class HybridMoeMemoryPathTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ctx = HardwareContext.load(ROOT / "data")

    def test_one_token_kv_uses_valid_bytes_not_whole_megabyte(self):
        model = self.ctx.model("qwen3.5-35b-a3b-fp8")
        parallel = ParallelConfig(tensor_parallel_size=2, data_parallel_size=4)
        placement = build_expert_placement(model.moe, parallel, total_layers=model.num_layers)
        backend = build_latency_backend(
            "analytical", device=self.ctx.device("b200_h3_hbm_hbf_v1"),
            model=model, parallel_config=parallel, expert_placement=placement,
        )
        profile = MemorySystemProfile.from_file(
            ROOT / "data" / "memory_systems" / "hbf_arch_v1" / "a3_b200_h3_hbm_hbf_v1.json"
        )
        system = HybridMoeMemorySystem(profile, model, self.ctx.device(profile.device_id),
                                       tensor_parallel_size=2, tp_rank=0)
        ledger = system.residency_ledger(rank_id=0)
        self.assertEqual(sum(row["rank_stored_bytes"] for row in ledger["rows"]
                             if row.get("logical_parameters") is not None),
                         17_877_263_616)
        self.assertEqual(sum(row["rank_bytes_per_token"] for row in ledger["rows"]
                             if row["tensor_class"] == "kv_cache"), 10_240)
        req = Request(0, 1, 2, block_size=16)
        req.scheduled_tokens = 1
        base = backend.estimate_step_latency([req])
        system.process_step([req], 0.0, base,
                            lm_head_latency_s=backend.last_step["components_us"]["lm_head"] * 1e-6,
                            expert_ids_by_layer=backend.moe_expert_ids_by_layer,
                            layer_phase_budget_us=backend.last_step["layer_phase_budget_us"],
                            step_overhead_budget_us=backend.last_step["step_overhead_budget_us"])
        kv_entries = [entry for cache in system.caches for entry in cache.entries.values()
                      if entry.key[0] == "kv_cache"]
        self.assertEqual(len(kv_entries), 10)
        self.assertEqual(sum(entry.bytes for entry in kv_entries), 10_240)
        self.assertEqual(system.stats["logical_kv_write_bytes"], 10_240)
        self.assertEqual(system.stats["logical_state_write_bytes"], 30 * (1 << 20))

    def test_a2_expert_wave_is_consumed_before_eviction(self):
        model = self.ctx.model("qwen3.5-35b-a3b-fp8")
        parallel = ParallelConfig(tensor_parallel_size=2, data_parallel_size=4)
        backend = build_latency_backend(
            "analytical", device=self.ctx.device("b200_hbf_sram_v1"), model=model,
            parallel_config=parallel,
            expert_placement=build_expert_placement(model.moe, parallel,
                                                    total_layers=model.num_layers),
        )
        profile = MemorySystemProfile.from_file(
            ROOT / "data" / "memory_systems" / "hbf_arch_v1" / "a2_b200_hbf_sram_v1.json"
        )
        system = HybridMoeMemorySystem(profile, model, self.ctx.device(profile.device_id),
                                       tensor_parallel_size=2, tp_rank=0)
        # Call order is observable only on the unit-by-unit reference path;
        # test_periodic_units proves the aggregated path is equivalent.
        system._periodic_enabled = False
        original_fetch = system._fetch_weight_wave
        original_consume = system._consume_phase
        original_touch = system._touch_linear_state
        pending: list[tuple[int, tuple, int]] = []
        expert_waves = 0

        def fetch_wave(tiles, ready_s, *, tensor_class="weights"):
            nonlocal expert_waves
            if tensor_class == "expert_weights":
                self.assertFalse(pending, "previous expert wave was not consumed")
                pending.extend(tiles)
                expert_waves += 1
            return original_fetch(tiles, ready_s, tensor_class=tensor_class)

        def consume_phase(cursor, budget_s, tensor_class, **kwargs):
            if tensor_class == "expert_weights" and pending:
                self.assertTrue(all(key in system.caches[stack].entries
                                    for stack, key, _ in pending),
                                "expert was evicted before its compute phase")
                pending.clear()
            return original_consume(cursor, budget_s, tensor_class, **kwargs)

        def touch_state(req, layer, cursor):
            if layer == 0:
                self.assertFalse(any(key[0] == "expert_weights"
                                     for cache in system.caches for key in cache.entries),
                                 "first mixer ran after expert prefetch")
            return original_touch(req, layer, cursor)

        system._fetch_weight_wave = fetch_wave
        system._consume_phase = consume_phase
        system._touch_linear_state = touch_state
        req = Request(0, 32, 1, block_size=16)
        req.scheduled_tokens = 32
        baseline = backend.estimate_step_latency([req])
        result = system.process_step(
            [req], 0.0, baseline,
            lm_head_latency_s=backend.last_step["lm_head_budget_us"] * 1e-6,
            expert_ids_by_layer=backend.moe_expert_ids_by_layer,
            layer_phase_budget_us=backend.last_step["layer_phase_budget_us"],
            step_overhead_budget_us=backend.last_step["step_overhead_budget_us"],
        )
        self.assertFalse(pending)
        self.assertGreater(expert_waves, model.num_layers)
        self.assertGreater(result["moe_expert_union_per_layer"]["0"], profile.stacks)
        self.assertTrue(all(cache.occupancy_bytes <= cache.capacity_bytes
                            for cache in system.caches))

    def test_a2_long_prefill_tiles_then_decode(self):
        model = self.ctx.model("qwen3.5-35b-a3b-fp8")
        parallel = ParallelConfig(tensor_parallel_size=2, data_parallel_size=4)
        backend = build_latency_backend(
            "analytical", device=self.ctx.device("b200_hbf_sram_v1"), model=model,
            parallel_config=parallel,
            expert_placement=build_expert_placement(model.moe, parallel,
                                                    total_layers=model.num_layers),
        )
        profile = MemorySystemProfile.from_file(
            ROOT / "data" / "memory_systems" / "hbf_arch_v1" / "a2_b200_hbf_sram_v1.json"
        )
        system = HybridMoeMemorySystem(profile, model, self.ctx.device(profile.device_id),
                                       tensor_parallel_size=2, tp_rank=0)
        original_consume = system._consume_phase
        kv_primary_io = {"read": 0, "write": 0}

        def consume_phase(cursor, budget_s, tensor_class, **kwargs):
            if tensor_class == "kv_cache":
                kv_primary_io["read"] += kwargs.get("read_bytes", 0)
                kv_primary_io["write"] += kwargs.get("write_bytes", 0)
            return original_consume(cursor, budget_s, tensor_class, **kwargs)

        system._consume_phase = consume_phase
        req = Request(0, 2049, 2, block_size=16)
        req.scheduled_tokens = 2049
        baseline = backend.estimate_step_latency([req])
        prefill_end = baseline
        prefill = system.process_step(
            [req], 0.0, baseline,
            lm_head_latency_s=backend.last_step["lm_head_budget_us"] * 1e-6,
            expert_ids_by_layer=backend.moe_expert_ids_by_layer,
            layer_phase_budget_us=backend.last_step["layer_phase_budget_us"],
            step_overhead_budget_us=backend.last_step["step_overhead_budget_us"],
        )
        self.assertEqual(prefill["internal_token_tiles"], 2)
        self.assertLessEqual(prefill["workspace_peak_bytes_per_stack"],
                             profile.controller_sram_bytes_per_stack)
        full_layers = sum(mixer == "full_attention" for mixer in model.layer_mixers)
        self.assertEqual((kv_primary_io["read"], kv_primary_io["write"]),
                         (2048 * full_layers * system.kv_bytes_per_token_layer,
                          2049 * full_layers * system.kv_bytes_per_token_layer))
        kv_primary_io = {"read": 0, "write": 0}
        req.generation_idx = 1
        req.num_computed_tokens = 2049
        req.scheduled_tokens = 1
        baseline = backend.estimate_step_latency([req])
        # The decode step starts when the prefill step has finished.
        decode = system.process_step(
            [req], prefill_end + prefill["exposed_stall_s"], baseline,
            lm_head_latency_s=backend.last_step["lm_head_budget_us"] * 1e-6,
            expert_ids_by_layer=backend.moe_expert_ids_by_layer,
            layer_phase_budget_us=backend.last_step["layer_phase_budget_us"],
            step_overhead_budget_us=backend.last_step["step_overhead_budget_us"],
        )
        self.assertEqual(decode["internal_token_tiles"], 1)
        self.assertGreater(system.stats["logical_kv_read_bytes"], 0)
        self.assertEqual((kv_primary_io["read"], kv_primary_io["write"]),
                         (2049 * full_layers * system.kv_bytes_per_token_layer,
                          full_layers * system.kv_bytes_per_token_layer))

    def test_a2_full_kv_streams_beyond_one_stack_capacity(self):
        model = self.ctx.model("qwen3.5-35b-a3b-fp8")
        profile = MemorySystemProfile.from_file(
            ROOT / "data" / "memory_systems" / "hbf_arch_v1" / "a2_b200_hbf_sram_v1.json"
        )
        system = HybridMoeMemorySystem(profile, model, self.ctx.device(profile.device_id),
                                       tensor_parallel_size=2, tp_rank=0)
        layer = 3
        self.assertEqual(model.layer_mixers[layer], "full_attention")
        req = Request(0, 32768, 2, block_size=16)
        history_tokens = 32768
        old_tiles = history_tokens // system.kv_tile_tokens
        stack = (req.id + layer) % profile.stacks
        expected_read = history_tokens * system.kv_bytes_per_token_layer
        expected_write = system.kv_bytes_per_token_layer
        self.assertGreater(expected_read, system.caches[stack].capacity_bytes)
        for tile in range(old_tiles):
            system.kv_valid_tokens[("kv_cache", req.id, layer, tile)] = system.kv_tile_tokens

        original_fetch = system._fetch
        original_consume = system._consume_phase
        pending: list[tuple] = []
        charged = {"read": 0, "write": 0, "budget_s": 0.0, "old_tiles": 0}

        def fetch_tile(stack_id, key, bytes_, ready_s, *, zero_fill=False):
            if key[0] == "kv_cache" and not zero_fill:
                self.assertFalse(pending, "earlier KV tile was not consumed before next fetch")
                pending.append((stack_id, key))
            return original_fetch(stack_id, key, bytes_, ready_s, zero_fill=zero_fill)

        def consume_tile(cursor, budget_s, tensor_class, **kwargs):
            if tensor_class == "kv_cache":
                read = kwargs.get("read_bytes", 0)
                write = kwargs.get("write_bytes", 0)
                if read:
                    self.assertEqual(len(pending), 1)
                    stack_id, key = pending.pop()
                    self.assertIn(key, system.caches[stack_id].entries)
                    charged["old_tiles"] += 1
                else:
                    self.assertEqual(write, expected_write)
                    self.assertIn(("kv_cache", req.id, layer, old_tiles),
                                  system.caches[stack].entries)
                charged["read"] += read
                charged["write"] += write
                charged["budget_s"] += budget_s
            return original_consume(cursor, budget_s, tensor_class, **kwargs)

        system._fetch = fetch_tile
        system._consume_phase = consume_tile
        core_budget_s = 0.002
        _, logical_read, logical_write = system._touch_attention_kv(
            req, layer, history_tokens, 1, 0.0, core_budget_s
        )
        self.assertFalse(pending)
        self.assertEqual(charged["old_tiles"], old_tiles)
        self.assertEqual((logical_read, charged["read"], system.stats["logical_kv_read_bytes"]),
                         (expected_read,) * 3)
        self.assertEqual((logical_write, charged["write"], system.stats["logical_kv_write_bytes"]),
                         (expected_write,) * 3)
        self.assertAlmostEqual(charged["budget_s"], core_budget_s, places=12)
        self.assertTrue(all(cache.occupancy_bytes <= cache.capacity_bytes
                            for cache in system.caches))

    def _run_engine(self, model_id: str, cluster_name: str, profile_name: str,
                    prompt: int, output: int) -> tuple[LLMEngine, Request, list[dict]]:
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
        req = Request(0, prompt, output, block_size=16, arrival_timestamp=0.0,
                      session_root_id="0")
        engine.validate_request_capacity([req])
        env.process(LLMSource(env, engine, [req], qps=4, distribution="uniform"))
        env.run()
        engine.raise_if_failed()
        return engine, req, events

    def test_m1_a2_runs_both_tp_ranks(self):
        engine, req, events = self._run_engine(
            "qwen3.5-35b-a3b-fp8", "m1_a2_b200_tp2_dp4.json",
            "a2_b200_hbf_sram_v1.json", 16, 2,
        )
        self.assertTrue(req.is_done)
        self.assertEqual({e["rank_id"] for e in events if e["event_type"] == "resource"}, {0, 1})
        active = [worker for worker in engine.workers if worker.memory_system.stats["steps"]]
        self.assertEqual([worker.global_rank for worker in active], [0, 1])
        self.assertGreater(engine.workers[0].parallel_communicator.stats.latency_total, 0)
        self.assertTrue(all(worker.memory_system.stats["logical_expert_weight_read_bytes"] > 0
                            for worker in active))
        self.assertTrue(all(worker.memory_system.stats["logical_kv_write_bytes"] > 0
                            for worker in active))
        self.assertTrue(all(not worker.memory_system.initialized_states
                            and not worker.memory_system.kv_keys_by_request
                            for worker in active))
        self.assertIsNone(engine.workers[0].latency_backend.expert_routing.step_cache)
        self.assertTrue(all(worker.memory_system.router.step_cache is None
                            for worker in active))
        self.assertTrue(any(e["payload"]["tensor_class"] == "kv_cache"
                            and e["payload"]["logical_write_bytes"] > 0
                            for e in events if e["event_type"] == "resource"))
        self.assertTrue(any(e["payload"]["tensor_class"] == "expert_weights"
                            and e["payload"]["physical_read_bytes"] > 0
                            for e in events if e["event_type"] == "resource"))
        capabilities = {event["payload"]["component"] for event in events
                        if event["event_type"] == "capability"}
        self.assertIn("hybrid_gdn_moe_kv", capabilities)
        self.assertIn("mixed_fp8_weight_components", capabilities)
        self.assertIn("scale_tile_colocation", capabilities)

    def test_m2_a3_runs_all_eight_tp_ranks(self):
        engine, req, events = self._run_engine(
            "qwen3.5-397b-a17b-fp8", "m2_a3_b200_tp8.json",
            "a3_b200_h3_hbm_hbf_v1.json", 1, 1,
        )
        self.assertTrue(req.is_done)
        self.assertEqual({e["rank_id"] for e in events if e["event_type"] == "resource"},
                         set(range(8)))
        self.assertEqual(sum(worker.memory_system.stats["steps"] > 0 for worker in engine.workers), 8)
        self.assertGreater(engine.workers[0].parallel_communicator.stats.latency_total, 0)
        self.assertEqual(sum(e["payload"]["produced_output_tokens"]
                             for e in events if e["event_type"] == "step"
                             and e["payload"]["output_count_authoritative"]), 1)

    def test_remaining_m1_a3_and_m2_a2_architecture_pairs(self):
        for model_id, cluster_name, profile_name, ranks in (
            ("qwen3.5-35b-a3b-fp8", "m1_a3_b200_tp2_dp4.json",
             "a3_b200_h3_hbm_hbf_v1.json", {0, 1}),
            ("qwen3.5-397b-a17b-fp8", "m2_a2_b200_tp8.json",
             "a2_b200_hbf_sram_v1.json", set(range(8))),
        ):
            with self.subTest(model=model_id, cluster=cluster_name):
                engine, req, events = self._run_engine(model_id, cluster_name,
                                                       profile_name, 1, 1)
                self.assertTrue(req.is_done)
                self.assertEqual({e["rank_id"] for e in events
                                  if e["event_type"] == "resource"}, ranks)
                self.assertEqual(sum(worker.memory_system.stats["steps"] > 0
                                     for worker in engine.workers), len(ranks))


if __name__ == "__main__":
    unittest.main()
