"""A2 finite-SRAM path: placement, workspace, state spill and step integration."""

from __future__ import annotations

import unittest
from dataclasses import replace
from pathlib import Path

import simpy

from TokenSim.config.config import ClusterConfig
from TokenSim.config.psla_config import PSLAConfig
from TokenSim.comm.collectives import CollectiveModel, CollectiveQuery
from TokenSim.errors import ConfigurationError, WorkspaceInfeasibleError
from TokenSim.hardware import HardwareContext
from TokenSim.hardware.campaign_memory import HbfSramMemorySystem, MemorySystemProfile
from TokenSim.llm.llm_engine import LLMEngine
from TokenSim.llm.llm_request import Request, reset_g_time
from util.request import LLMSource


ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT / "data" / "memory_systems" / "hbf_arch_v1" / "a2_b200_hbf_sram_v1.json"
CLUSTER = ROOT / "data" / "clusters" / "hbf_arch_v1" / "m4_a2_b200_dp8.json"
A3_PROFILE = ROOT / "data" / "memory_systems" / "hbf_arch_v1" / "a3_b200_h3_hbm_hbf_v1.json"
A3_CLUSTER = ROOT / "data" / "clusters" / "hbf_arch_v1" / "m4_a3_b200_dp8.json"


class CampaignMemoryPathTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ctx = HardwareContext.load(ROOT / "data")
        cls.profile = MemorySystemProfile.from_file(PROFILE)
        cls.model = cls.ctx.model("gdn2-1.3b-pure")
        cls.device = cls.ctx.device("b200_hbf_sram_v1")

    def test_profile_matches_finite_device_and_rejects_hidden_workspace(self):
        self.assertEqual(self.profile.controller_sram_bytes_per_stack * 8,
                         self.device.memory_capacity_bytes.value)
        self.assertEqual(self.device.tier_for("weights"), "hbf")
        system = HbfSramMemorySystem(self.profile, self.model, self.device)
        self.assertEqual(system.activation_workspace_bytes_per_token, 38_656)
        ledger = system.residency_ledger(rank_id=0)
        self.assertEqual(ledger["schema_version"], "hbf-residency-v1")
        self.assertEqual(sum(r["rank_stored_bytes"] for r in ledger["rows"]
                             if r["tensor"] in {c.name for c in self.model.weight_components}),
                         2_900_267_136)
        self.assertEqual(sum(r["rank_stored_bytes"] for r in ledger["rows"]
                             if r["tensor_class"] == "linear_state"), 18 << 20)
        self.assertEqual(sum(r["rank_stored_bytes"] for r in ledger["rows"]
                             if r["tensor_class"] == "convolution_state"), 663_552)
        self.assertLess(system._max_token_tile(), 8192)
        self.assertGreater(system._max_token_tile(), 1)
        with self.assertRaises(WorkspaceInfeasibleError):
            replace(self.profile, staging_reserved_bytes_per_stack=40 << 20).validate()
        with self.assertRaisesRegex(ConfigurationError, "TP=PP=1"):
            HbfSramMemorySystem(self.profile, self.model, self.device,
                                tensor_parallel_size=2)

    def test_common_fabric_keeps_ring_cost_without_double_startup(self):
        topology = self.ctx.topologies.get("common_fabric_v1")
        link = self.ctx.links.get("common_fabric_v1")
        self.assertEqual(link.bandwidth_per_direction_bytes_per_s, 450e9)
        self.assertEqual(link.collective_efficiency, 0.90)
        self.assertEqual(self.device.analytical["collective_launch_us"], 0.0)
        collective = CollectiveModel(topology, self.ctx.links, launch_us=0.0,
                                     fallback="analytical_only")
        estimate = collective.estimate(CollectiveQuery(
            "all_reduce", 1 << 20, topology.group_layout(list(range(8))),
            dtype="bf16", algorithm="ring",
        ))
        self.assertEqual(estimate.launch_us, 0.0)
        self.assertEqual(estimate.levels[0].algorithm, "ring")
        self.assertEqual(estimate.levels[0].steps, 14)
        self.assertGreater(estimate.latency_us, 14.0)

    def test_h3_hbm_cache_warms_and_controller_sram_stays_finite(self):
        profile = MemorySystemProfile.from_file(A3_PROFILE)
        device = self.ctx.device("b200_h3_hbm_hbf_v1")
        system = HbfSramMemorySystem(profile, self.model, device)
        request = Request(9, 32, 2, block_size=16)
        first = system.process_step([request], 0.0, 0.001)
        self.assertGreater(first["physical_page_read_bytes"], 0)
        self.assertTrue(any(r["resource_kind"] == "hbm_cache" and r["occupancy_bytes"] > 0
                            for r in first["resource_events"]))
        self.assertTrue(any(r["resource_kind"] == "sram"
                            and r["occupancy_bytes"] == 8 * profile.staging_reserved_bytes_per_stack
                            for r in first["resource_events"]))
        request.num_computed_tokens = 32
        request.generation_idx = 1
        second = system.process_step([request], 0.1, 0.001)
        self.assertLess(second["physical_page_read_bytes"], first["physical_page_read_bytes"])
        self.assertEqual(second["physical_page_write_bytes"], 0)
        self.assertEqual(system.snapshot()["near_cache_tier"], "hbm")
        self.assertTrue(all(cache.occupancy_bytes + system._current_workspace_bytes_per_stack
                            <= profile.hbm_cache_bytes_per_stack for cache in system.caches))

    def test_eight_hbf_stacks_feed_one_weight_wave_concurrently(self):
        wave = HbfSramMemorySystem(self.profile, self.model, self.device)
        serial = HbfSramMemorySystem(self.profile, self.model, self.device)
        tiles = wave.weight_tiles[0][:8]
        self.assertEqual({stack for stack, _, _ in tiles}, set(range(8)))
        concurrent_finish = wave._fetch_weight_wave(tiles, 0.0)
        serial_cursor = 0.0
        for stack, key, size in tiles:
            serial_cursor = serial._fetch(stack, key, size, serial_cursor)
        self.assertLess(concurrent_finish, serial_cursor)
        self.assertEqual(wave.stats["physical_page_read_bytes"],
                         serial.stats["physical_page_read_bytes"])

    def test_idle_template_matches_detailed_three_step_path(self):
        fast = HbfSramMemorySystem(self.profile, self.model, self.device)
        slow = HbfSramMemorySystem(self.profile, self.model, self.device)
        # Idle templates are the per-operation path; lazy effects are checked
        # separately in test_lazy_fabric_matches_per_operation_path.
        for system in (fast, slow):
            system.fabric.disable_lazy()
            system._periodic_enabled = False
        slow.fabric.enable_idle_templates = False

        def simulate(system):
            req = Request(44, 32, 4, block_size=16)
            now = 0.0
            rows = []
            for step in range(3):
                if step:
                    req.generation_idx = step
                    req.num_computed_tokens = 31 + step
                row = system.process_step([req], now, 0.001)
                rows.append(row)
                now += 0.001 + row["exposed_stall_s"]
            return rows, system.snapshot()

        fast_rows, fast_snapshot = simulate(fast)
        slow_rows, slow_snapshot = simulate(slow)
        for a, b in zip(fast_rows, slow_rows):
            self.assertAlmostEqual(a["exposed_stall_s"], b["exposed_stall_s"], places=11)
            self.assertEqual(a["physical_page_read_bytes"], b["physical_page_read_bytes"])
            self.assertEqual(a["physical_page_write_bytes"], b["physical_page_write_bytes"])
            self.assertEqual(a["cache_occupancy_bytes_per_stack"],
                             b["cache_occupancy_bytes_per_stack"])
        for key in ("physical_page_read_bytes", "physical_page_write_bytes",
                    "logical_state_write_bytes", "logical_conv_state_write_bytes"):
            self.assertEqual(fast_snapshot[key], slow_snapshot[key])
        self.assertGreater(fast.fabric.template_hit_count, 0)
        self.assertEqual(slow.fabric.template_hit_count, 0)

    def test_large_prefill_uses_whole_model_token_tile_pipeline(self):
        system = HbfSramMemorySystem(self.profile, self.model, self.device)
        limit = system._max_token_tile()
        request = Request(55, limit + 1, 1, block_size=16)
        result = system.process_step([request], 0.0, 0.001)
        self.assertEqual(result["internal_token_tiles"], 2)
        self.assertEqual(system.stats["logical_embedding_read_bytes"],
                         (limit + 1) * system.embedding_row_bytes)
        self.assertTrue(all(value <= 40 << 20 for value in
                            system.snapshot()["near_occupancy_peak_bytes_per_stack"]))
        self.assertFalse(any(
            row["resource_kind"] == "hbf_planes" and row["tensor_class"] == "activation_workspace"
            for row in result["resource_events"]
        ))
        self.assertGreater(result["physical_page_read_bytes"], 0)

    def test_short_step_charges_remote_weights_and_dirty_state(self):
        system = HbfSramMemorySystem(self.profile, self.model, self.device)
        shared_a = Request(101, 16, 1, block_size=16, hash_ids=["same-prefix-block"])
        shared_b = Request(202, 16, 1, block_size=16, hash_ids=["same-prefix-block"])
        self.assertEqual(system._synthetic_embedding_row(shared_a, 0),
                         system._synthetic_embedding_row(shared_b, 0))
        request = Request(7, 32, 2, block_size=16)
        first = system.process_step([request], 0.0, 0.001)
        self.assertGreater(first["physical_page_read_bytes"], 0)
        self.assertGreater(first["physical_page_write_bytes"], 0)
        self.assertTrue(any(r["tensor_class"] == "convolution_state"
                            and r["physical_write_bytes"] > 0
                            for r in first["resource_events"]))
        self.assertEqual(
            sum(r["physical_read_bytes"] for r in first["resource_events"]
                if r["resource_kind"] == "hbf_media_bus"),
            first["physical_page_read_bytes"],
        )
        self.assertEqual(
            sum(r["physical_write_bytes"] for r in first["resource_events"]
                if r["resource_kind"] == "hbf_media_bus"),
            first["physical_page_write_bytes"],
        )
        self.assertTrue(all(r["measurement_semantics"] == "delta_per_step"
                            for r in first["resource_events"]))
        self.assertEqual(first["counter"]["measurement_semantics"], "cumulative_snapshot")
        self.assertGreater(first["exposed_stall_s"], 0)
        self.assertEqual(first["embedding_page_status"], "deterministic_synthetic_hash_rows")
        for occupied in first["cache_occupancy_bytes_per_stack"]:
            self.assertLessEqual(occupied + first["workspace_peak_bytes_per_stack"], 40 << 20)
        self.assertGreater(system.snapshot()["logical_state_write_bytes"], 0)
        self.assertTrue(all(peak <= 40 << 20 for peak in
                            system.snapshot()["near_occupancy_peak_bytes_per_stack"]))
        system.release_request(request.id)
        self.assertFalse(system.initialized_states)

    def test_engine_step_uses_finite_path_and_exports_provenance(self):
        reset_g_time()
        env = simpy.Environment()
        cluster = ClusterConfig.from_file(CLUSTER)
        psla = PSLAConfig.from_file(ROOT / "data" / "psla" / "hbf_arch_v1" / "gdn2-1.3b-pure.json")
        engine = LLMEngine(
            env=env, block_size=16, batching="paged-attn",
            kv_transfer_config=cluster.effective_kv_transfer(),
            psla_config=psla, cluster_config=cluster, hardware=self.ctx,
            parallel_config=cluster.parallel_config,
            prefill_worker_pool_type="round_robin", decode_worker_pool_type="round_robin",
            max_parallem_sum=256, latency_backend_type="analytical", prefix_cache_enabled=False,
            memory_system_profile_path=str(PROFILE),
        )
        events: list[dict] = []
        engine.set_campaign_event_sink(events.append)
        request = Request(0, 32, 2, block_size=16, arrival_timestamp=0.0)
        engine.validate_request_capacity([request])
        env.process(LLMSource(env, engine, [request], qps=4, distribution="uniform"))
        env.run()
        engine.raise_if_failed()
        self.assertTrue(request.is_done)
        steps = [e["payload"] for e in events if e["event_type"] == "step"]
        self.assertTrue(steps)
        kinds = {e["event_type"] for e in events}
        self.assertTrue({"operator", "resource", "counter", "capability"} <= kinds)
        resources = [e["payload"] for e in events if e["event_type"] == "resource"]
        operators = [e["payload"] for e in events if e["event_type"] == "operator"]
        self.assertTrue(all(o["status"] == "modeled" and o["source_status"] == "analytical"
                            and o["source_id"] and o["evidence_grade"]
                            and o["state_read_bytes"] >= 0 and o["state_write_bytes"] >= 0
                            for o in operators))
        self.assertTrue(any("physical_page_read_bytes" in e["payload"]["counters"]
                            for e in events if e["event_type"] == "counter"))
        self.assertTrue(any(r["resource_kind"] == "hbf_planes" and r["physical_read_bytes"] > 0
                            for r in resources))
        self.assertTrue(any(r["tensor_class"] == "linear_state" and r["physical_write_bytes"] > 0
                            for r in resources))
        self.assertTrue(any(r["resource_kind"] == "sram" and r["occupancy_bytes"] <= 8 * (40 << 20)
                            and r["maximum_stack_occupancy_bytes"] <= 40 << 20
                            for r in resources))
        self.assertTrue(any(r["resource_kind"] == "critical_path" and r["exposed_stall_s"] > 0
                            for r in resources))
        self.assertTrue(any(e["payload"]["component"] == "embedding_real_token_ids"
                            and e["payload"]["status"] == "not_modeled"
                            for e in events if e["event_type"] == "capability"))
        self.assertTrue(all("campaign_memory" in row for row in steps))
        self.assertTrue(all(row.get("kv_bytes", 0) == 0 for row in steps))
        active = [worker for worker in engine.workers if worker.memory_system.stats["steps"]]
        self.assertEqual(len(active), 1)
        self.assertGreater(active[0].memory_system.snapshot()["dirty_writebacks"], 0)
        self.assertFalse(active[0].step_log)


    def test_dirty_eviction_keeps_weight_reads_in_the_requested_class(self):
        from TokenSim.hardware.memory_fabric import FiniteLRUCache
        for read_class in ("weights", "expert_weights"):
            with self.subTest(read_class=read_class):
                system = HbfSramMemorySystem(self.profile, self.model, self.device)
                tile = system.weight_tiles[0][0]
                stack, _, size = tile
                system.caches[stack] = FiniteLRUCache(size)
                system.caches[stack].insert(("convolution_state", 99, 0), 4096, dirty=True)
                finish = system._fetch_weight_wave((tile,), 0.0, tensor_class=read_class)
                resources = list(system._step_resources.values())
                reads = [row for row in resources if row["logical_read_bytes"] > 0]
                writes = [row for row in resources if row["logical_write_bytes"] > 0]
                self.assertTrue(reads and writes)
                self.assertEqual({row["tensor_class"] for row in reads}, {read_class})
                self.assertEqual({row["tensor_class"] for row in writes}, {"convolution_state"})
                self.assertEqual(system.stats["h2f_read_bytes"], size)
                self.assertEqual(system.stats["h2f_write_bytes"], 4096)
                self.assertEqual(system.stats["dirty_writebacks"], 1)
                self.assertGreater(finish, 0)


if __name__ == "__main__":
    unittest.main()
