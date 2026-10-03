"""A1 SSD controllers, PCIe/HBM staging and finite rank resources."""

from __future__ import annotations

import unittest
from dataclasses import replace
from pathlib import Path

import simpy

from TokenSim.config.cluster_config import ClusterConfig
from TokenSim.config.parallel_config import ParallelConfig
from TokenSim.config.psla_config import PSLAConfig
from TokenSim.hardware import HardwareContext
from TokenSim.hardware.campaign_memory import HbfSramMemorySystem, MemorySystemProfile
from TokenSim.hardware.hybrid_moe_memory import HybridMoeMemorySystem
from TokenSim.hardware.sparse_moe_memory import SparseMoeMemorySystem
from TokenSim.hardware.ced_engram_memory import CEDEngramMemorySystem
from TokenSim.hardware.mla_moe_memory import MLAMoeMemorySystem
from TokenSim.hardware.dense_attention_memory import DenseAttentionMemorySystem
from TokenSim.hardware.ssd_media import SSDMedia
from TokenSim.hardware.memory_fabric import MemoryFabric
from TokenSim.latency import build_latency_backend
from TokenSim.llm.llm_engine import LLMEngine
from TokenSim.llm.llm_request import Request, reset_g_time
from util.request import LLMSource


ROOT = Path(__file__).resolve().parents[1]


class SSDA1MemoryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.context = HardwareContext.load(ROOT / "data")
        cls.profile = MemorySystemProfile.from_file(
            ROOT / "data/memory_systems/hbf_arch_v1/a1_b200_hbm_cm7v_ssd_v1.json"
        )

    def test_four_drive_media_and_pcie_hbm_limits_are_distinct(self):
        profile = self.profile
        device = self.context.device(profile.device_id)
        self.assertEqual(profile.mode, "hbm_ssd")
        self.assertEqual(profile.stacks, 4)
        self.assertEqual(profile.media_capacity_bytes_per_stack, 3200000000000)
        self.assertEqual(device.tier_capacity("ssd"), 12800000000000)
        self.assertEqual(device.tier_bandwidth("ssd"), 56000000000)
        self.assertEqual(profile.gpu_shared_entry_bytes_per_s, 56713846154)
        self.assertEqual(profile.primary_shared_bus_bytes_per_s, 8000000000000)
        self.assertFalse(profile.share_primary_entry)
        self.assertEqual(profile.hbm_cache_bytes_per_stack * 4, 193273528320)
        self.assertEqual(profile.ssd_small_io_curve[0]["grade"], "D")

    def test_small_io_latency_and_mixed_controller_arbitration(self):
        p = self.profile
        drive = SSDMedia(
            "fixture-drive", p.page_bytes, p.planes_per_stack,
            p.media_read_bytes_per_s_per_stack,
            p.media_write_bytes_per_s_per_stack,
            p.read_page_latency_s, p.write_page_latency_s,
            read_iops=p.ssd_read_iops_per_stack,
            write_iops=p.ssd_write_iops_per_stack,
            mixed_iops=p.ssd_mixed_iops_per_stack,
            io_coalesce_bytes=p.ssd_io_coalesce_bytes,
        )
        media = drive.reserve_plane(0.0, 4096, "read")
        self.assertGreaterEqual(media.end_s, 80e-6)
        read = drive.reserve_bus(media.end_s, 4096, "read")
        self.assertGreaterEqual(read.busy_s, 1 / 2700000)
        drive.reserve_bus(read.end_s - 1e-9, 4096, "write")
        mixed_read = drive.reserve_bus(read.end_s, 4096, "read")
        self.assertGreaterEqual(mixed_read.busy_s + 1e-15, 1 / 1049000)
        # A same-direction read must remain mixed while the opposite write
        # is still pending; last_direction alone would lose that state.
        another_read = drive.reserve_bus(read.end_s + 1e-9, 4096, "read")
        self.assertGreaterEqual(another_read.busy_s + 1e-15, 1 / 1049000)

    def test_scatter_pages_are_nvme_commands_not_contiguous_128k_chunks(self):
        p = self.profile

        def transfer(mode):
            drive = SSDMedia(
                "fixture-drive", p.page_bytes, p.planes_per_stack,
                p.media_read_bytes_per_s_per_stack,
                p.media_write_bytes_per_s_per_stack,
                p.read_page_latency_s, p.write_page_latency_s,
                read_iops=p.ssd_read_iops_per_stack,
                write_iops=p.ssd_write_iops_per_stack,
                mixed_iops=p.ssd_mixed_iops_per_stack,
                io_coalesce_bytes=p.ssd_io_coalesce_bytes,
            )
            fabric = MemoryFabric(
                media=[drive],
                link_read_bytes_per_s=p.h2f_read_bytes_per_s_per_stack,
                link_write_bytes_per_s=p.h2f_write_bytes_per_s_per_stack,
                link_latency_s=p.h2f_latency_s,
                shared_entry_bytes_per_s=p.gpu_shared_entry_bytes_per_s,
                primary_bus_bytes_per_s=p.primary_shared_bus_bytes_per_s,
                share_primary_entry=False,
                pipeline_chunk_bytes=p.pipeline_chunk_bytes,
                staging_slots_per_stack=p.staging_slots_per_stack,
                staging_buffer_bytes_per_slot=p.staging_buffer_bytes_per_slot,
            )
            item = (0, "read", 262144, 0.0, None, 1048576)
            if mode == "scatter_pages":
                item = (*item, mode)
            result = fabric.transfer_many([item], aggregate=True)[0]
            return result, sum(drive.plane_busy_s)

        contiguous, contiguous_slots = transfer("contiguous")
        scattered, scattered_slots = transfer("scatter_pages")
        self.assertEqual(contiguous.logical_bytes, scattered.logical_bytes)
        self.assertEqual(contiguous.physical_media_bytes,
                         scattered.physical_media_bytes)
        self.assertGreater(scattered.completion_s, contiguous.completion_s)
        self.assertEqual(round(scattered_slots / contiguous_slots), 32)

    def test_sparse_selected_random_pages_keep_scatter_command_geometry(self):
        p = self.profile
        model = self.context.model("deepseek-v4-flash-fp4")
        device = self.context.device(p.device_id)

        def selected(groups, start):
            system = SparseMoeMemorySystem(p, model, device,
                                           tensor_parallel_size=4, tp_rank=0)
            commands = []
            for medium in system.fabric.media:
                original = medium.io_commands

                def observe(logical, physical, mode, *, previous=original):
                    commands.append((mode, physical, previous(logical, physical, mode)))
                    return previous(logical, physical, mode)

                medium.io_commands = observe
            system._selected_compressed(
                0, 2, groups, 1, 0.0, 0.0,
                query_start=start, ratio=4,
            )
            return system, commands

        random_system, random_commands = selected(1000, 3999)
        self.assertTrue(random_commands)
        self.assertTrue(all(mode == "scatter_pages" and operations == physical // 4096
                            for mode, physical, operations in random_commands))
        self.assertGreater(random_system.stats["physical_page_read_bytes"],
                           random_system.stats["h2f_read_bytes"])
        full_system, full_commands = selected(500, 1999)
        self.assertTrue(all(mode == "contiguous"
                            and operations == (physical + 131071) // 131072
                            for mode, physical, operations in full_commands))
        self.assertEqual(full_system.stats["h2f_read_bytes"], 500 * 1024)

    def test_all_eight_selected_models_have_a_cold_a1_path(self):
        profile = self.profile
        device = self.context.device(profile.device_id)
        selected = (
            ("qwen3.5-35b-a3b-fp8", 2, HybridMoeMemorySystem),
            ("qwen3.5-397b-a17b-fp8", 8, HybridMoeMemorySystem),
            ("kimi-linear-48b-a3b-bf16", 2, HybridMoeMemorySystem),
            ("gdn2-1.3b-pure", 1, HbfSramMemorySystem),
            ("deepseek-v4-flash-fp4", 4, SparseMoeMemorySystem),
            ("deepseek-v4.1-flash-fp4", 8, CEDEngramMemorySystem),
            ("kimi-k2.7-code-int4", 8, MLAMoeMemorySystem),
            ("llama-3.1-405b-fp8", 8, DenseAttentionMemorySystem),
        )
        for model_id, tp, memory_class in selected:
            with self.subTest(model=model_id):
                model = self.context.model(model_id)
                kwargs = ({"tensor_parallel_size": tp, "tp_rank": 0}
                          if memory_class is not HbfSramMemorySystem
                          else {"tensor_parallel_size": 1,
                                "pipeline_parallel_size": 1})
                system = memory_class(profile, model, device, **kwargs)
                parallel = ParallelConfig(tensor_parallel_size=tp,
                                          data_parallel_size=8 // tp)
                backend = build_latency_backend(
                    "analytical", device=replace(device, placement={}),
                    model=model, parallel_config=parallel,
                )
                if isinstance(system, HybridMoeMemorySystem):
                    backend.internal_token_tile_limit = system._max_token_tile()
                if isinstance(system, SparseMoeMemorySystem):
                    backend.score_stack_count = profile.stacks
                req = Request(0, 1, 1, block_size=16)
                req.scheduled_tokens = 1
                baseline = backend.estimate_step_latency([req])
                if isinstance(system, HybridMoeMemorySystem):
                    extra = ({"score_comm_schedule": backend.score_comm_schedule}
                             if isinstance(system, SparseMoeMemorySystem) else {})
                    result = system.process_step(
                        [req], 0.0, baseline,
                        lm_head_latency_s=backend.last_step["components_us"]["lm_head"] * 1e-6,
                        expert_ids_by_layer=backend.moe_expert_ids_by_layer,
                        layer_phase_budget_us=backend.last_step["layer_phase_budget_us"],
                        step_overhead_budget_us=backend.last_step["step_overhead_budget_us"],
                        **extra,
                    )
                else:
                    result = system.process_step(
                        [req], 0.0, baseline,
                        lm_head_latency_s=backend.last_step["components_us"]["lm_head"] * 1e-6,
                    )
                self.assertGreater(result["physical_page_read_bytes"], 0)
                self.assertEqual(result["backing_tier"], "ssd")
                kinds = {row["resource_kind"] for row in result["resource_events"]}
                self.assertTrue({"ssd_media_bus", "pcie5_x16_upstream",
                                 "hbm_cache"} <= kinds)
                self.assertNotIn("hbf_media_bus", kinds)

    def test_dirty_kv_eviction_pays_ssd_write_and_pcie(self):
        profile = self.profile
        device = self.context.device(profile.device_id)
        model = self.context.model("llama-3.1-405b-fp8")
        system = DenseAttentionMemorySystem(profile, model, device,
                                            tensor_parallel_size=8, tp_rank=0)
        cache = system.caches[0]
        cache.shrink(16 * 1024 * 1024)
        for tile in range(32):
            cache.insert(("kv_cache", 0, 0, tile), 512 * 1024, dirty=True)
        system._step_resources = {}
        system._fetch_weight_wave(((0, ("weight", "pressure"), 8 * 1024 * 1024),),
                                  0.0, tensor_class="weights")
        self.assertGreater(system.stats["physical_page_write_bytes"], 0)
        self.assertGreater(system.stats["h2f_write_bytes"], 0)
        self.assertLessEqual(cache.occupancy_bytes, cache.capacity_bytes)
        kinds = {row["resource_kind"] for row in system._step_resources.values()}
        self.assertIn("ssd_media_bus", kinds)
        self.assertIn("pcie5_write", kinds)

    def test_m8_and_m6_residency_ledgers_name_ssd_hbm_and_sparse_owners(self):
        profile = self.profile
        device = self.context.device(profile.device_id)
        dense = DenseAttentionMemorySystem(
            profile, self.context.model("llama-3.1-405b-fp8"), device,
            tensor_parallel_size=8, tp_rank=0,
        ).residency_ledger(0)
        self.assertEqual(dense["near_cache_tier"], "hbm")
        self.assertTrue(all(row["backing_tier"] == "ssd" and row["cache_tier"] == "hbm_cache"
                            for row in dense["rows"] if row["tensor_class"] == "kv_cache"))
        self.assertEqual(len([row for row in dense["rows"]
                              if row["tensor_class"] == "quant_scale_workspace"
                              and row["cache_tier"] == "hbm_workspace"]), 4)
        sparse = CEDEngramMemorySystem(
            profile, self.context.model("deepseek-v4.1-flash-fp4"), device,
            tensor_parallel_size=8, tp_rank=0,
        ).residency_ledger(0)
        rows = sparse["rows"]
        self.assertEqual(len([row for row in rows
                              if row["tensor_class"] == "local_window_kv"]), 40)
        self.assertEqual([row["layer"] for row in rows
                          if row["tensor_class"] == "compressed_kv"],
                         [2, 8, 14, 20])
        self.assertEqual([row["layer"] for row in rows
                          if row["tensor_class"] == "indexer_cache"],
                         [2, 8, 14, 20])
        self.assertTrue(all(row["backing_tier"] == "ssd" for row in rows
                            if row["tensor_class"] in {"local_window_kv",
                                                      "compressed_kv", "indexer_cache"}))
        self.assertEqual(len([row for row in rows
                              if row["tensor_class"] == "candidate_topk_id_workspace"]), 1)

    def test_m8_one_request_has_ssd_pcie_and_hbm_resource_events(self):
        reset_g_time()
        env = simpy.Environment()
        cluster = ClusterConfig.from_file(
            ROOT / "data/clusters/hbf_arch_v1/m8_a1_b200_tp8.json"
        )
        psla = PSLAConfig.from_file(
            ROOT / "data/psla/hbf_arch_v1/llama-3.1-405b-fp8.json"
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
            memory_system_profile_path=str(
                ROOT / "data/memory_systems/hbf_arch_v1/a1_b200_hbm_cm7v_ssd_v1.json"
            ),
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
        resources = [event for event in events if event["event_type"] == "resource"]
        self.assertEqual({event["rank_id"] for event in resources}, set(range(8)))
        kinds = {event["payload"]["resource_kind"] for event in resources}
        self.assertTrue({"ssd_controller_ops", "ssd_media_bus",
                         "pcie5_x16_upstream", "hbm_array", "hbm_cache"} <= kinds)
        self.assertNotIn("hbf_media_bus", kinds)
        self.assertNotIn("sram", kinds)
        self.assertTrue(all(event["payload"]["occupancy_bytes"]
                            <= self.profile.hbm_cache_bytes_per_stack * 4
                            for event in resources
                            if event["payload"]["resource_kind"] == "hbm_cache"))


if __name__ == "__main__":
    unittest.main()
