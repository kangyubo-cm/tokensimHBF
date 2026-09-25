"""Paired prefix-on/off requests restore the right state families."""

from __future__ import annotations

import unittest
import json
import math
import tempfile
from pathlib import Path

import simpy

from TokenSim.block.block_manager import BlockManager
from TokenSim.config.cluster_config import ClusterConfig
from TokenSim.config.psla_config import PSLAConfig
from TokenSim.hardware import HardwareContext
from TokenSim.llm.llm_engine import LLMEngine
from TokenSim.llm.llm_request import Request, reset_g_time
from util.request import LLMSource


ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT / "data/memory_systems/hbf_arch_v1"


class PrefixOnStatePathsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.context = HardwareContext.load(ROOT / "data")

    def _run(self, model_id, cluster_name, profile_name, *, enabled,
             capture_events=None, before_run=None):
        reset_g_time()
        env = simpy.Environment()
        cluster = ClusterConfig.from_file(
            ROOT / "data/clusters/hbf_arch_v1" / cluster_name
        )
        psla = PSLAConfig.from_file(
            ROOT / "data/psla/hbf_arch_v1" / f"{model_id}.json"
        )
        profile_path = Path(profile_name)
        if not profile_path.is_absolute():
            profile_path = DIR / profile_path
        engine = LLMEngine(
            env=env, block_size=16, batching="paged-attn",
            kv_transfer_config=cluster.effective_kv_transfer(),
            psla_config=psla, cluster_config=cluster, hardware=self.context,
            parallel_config=cluster.parallel_config,
            prefill_worker_pool_type="round_robin",
            decode_worker_pool_type="round_robin",
            max_parallem_sum=256, latency_backend_type="analytical",
            prefix_cache_enabled=enabled, dp_affinity_policy="stable_hash",
            memory_system_profile_path=str(profile_path),
        )
        if capture_events is not None:
            engine.set_campaign_event_sink(capture_events.append)
        requests = [
            Request(index, 32, 1, block_size=16,
                    arrival_timestamp=10.0 * index,
                    session_root_id="same") for index in range(2)
        ]
        for req in requests:
            req.hash_ids = ["shared-a", "shared-b"]
        if before_run is not None:
            before_run(engine, requests)
        env.process(LLMSource(env, engine, requests, qps=4,
                              distribution="uniform"))
        env.run()
        engine.raise_if_failed()
        self.assertTrue(all(req.is_done for req in requests))
        return requests, engine

    def test_a2_linear_kda_sparse_and_engram_snapshots(self):
        for model_id, cluster_name in (
            ("qwen3.5-35b-a3b-fp8", "m1_a2_b200_tp2_dp4.json"),
            ("qwen3.5-397b-a17b-fp8", "m2_a2_b200_tp8.json"),
            ("gdn2-1.3b-pure", "m4_a2_b200_dp8.json"),
            ("kimi-linear-48b-a3b-bf16", "m3_a2_b200_tp2_dp4.json"),
            ("deepseek-v4-flash-fp4", "m5_a2_b200_tp4_dp2.json"),
            ("deepseek-v4.1-flash-fp4", "m6_a2_b200_tp8.json"),
        ):
            with self.subTest(model=model_id):
                requests, engine = self._run(
                    model_id, cluster_name,
                    "a2_b200_hbf_sram_prefix_on_v1.json", enabled=True,
                )
                self.assertEqual(requests[1].cached_prefill_tokens, 16)
                writers = [worker.memory_system for worker in engine.workers
                           if worker.memory_system.stats["prefix_snapshot_write_bytes"]]
                self.assertTrue(writers)
                self.assertTrue(all(memory.stats["prefix_snapshot_restores"] == 1
                                    for memory in writers))
                self.assertTrue(all(memory.prefix_store.used_bytes
                                    <= memory.prefix_store.capacity_bytes
                                    for memory in writers))

    def test_m7_full_mla_uses_kv_blocks_without_nonkv_snapshots(self):
        requests, engine = self._run(
            "kimi-k2.7-code-int4", "m7_a2_b200_tp8.json",
            "a2_b200_hbf_sram_prefix_on_v1.json", enabled=True,
        )
        self.assertEqual(requests[1].cached_prefill_tokens, 16)
        self.assertTrue(all(worker.memory_system.stats["prefix_snapshot_write_bytes"] == 0
                            for worker in engine.workers))
        self.assertTrue(all(worker.memory_system.prefix_block_location
                            for worker in engine.workers))

    def test_restored_state_reads_backing_in_the_causal_step(self):
        events = []
        requests, engine = self._run(
            "gdn2-1.3b-pure", "m4_a2_b200_dp8.json",
            "a2_b200_hbf_sram_prefix_on_v1.json", enabled=True,
            capture_events=events,
        )
        self.assertEqual(requests[1].cached_prefill_tokens, 16)
        self.assertGreater(sum(worker.memory_system.stats["prefix_snapshot_read_bytes"]
                               for worker in engine.workers), 0)
        restore_resources = [event["payload"] for event in events
                             if event["event_type"] == "resource"
                             and event["payload"].get("tensor_class")
                             == "prefix_state_snapshot"
                             and event["payload"].get("logical_read_bytes", 0) > 0]
        self.assertTrue(restore_resources)
        self.assertGreater(sum(row["logical_read_bytes"] for row in restore_resources), 0)
        self.assertTrue(any(event["payload"].get("campaign_memory", {}).get(
            "exposed_stall_s", 0) > 0 for event in events
            if event["event_type"] == "step"))

    def test_cross_request_sparse_history_keeps_the_source_stack(self):
        placement = {}
        events = []

        def before_run(engine, requests):
            worker = engine.workers[0]
            manager = worker.scheduler.block_manager.kv_cache_manager
            memory = worker.memory_system
            roots = [manager.context_keys(req, 1)[0] for req in requests]
            self.assertEqual(roots[0], roots[1])
            for req, root in zip(requests, roots):
                memory.bind_prefix_request(req, root)
            layer = memory.sparse.actual_kv_source_layers[0]
            self.assertNotEqual(
                (requests[0].id + layer) % memory.profile.stacks,
                (requests[1].id + layer) % memory.profile.stacks,
            )
            owner = memory._state_stack(requests[0].id, layer)
            self.assertEqual(owner, memory._state_stack(requests[1].id, layer))
            placement.update(layer=layer, owner=owner)

        requests, engine = self._run(
            "deepseek-v4.1-flash-fp4", "m6_a2_b200_tp8.json",
            "a2_b200_hbf_sram_prefix_on_v1.json", enabled=True,
            capture_events=events, before_run=before_run,
        )
        self.assertEqual(requests[1].cached_prefill_tokens, 16)
        memory = engine.workers[0].memory_system
        manager = engine.workers[0].scheduler.block_manager.kv_cache_manager
        first, second = manager.context_keys(requests[0], 2)
        layer, owner = placement["layer"], placement["owner"]
        ratio = memory.sparse.compress_ratios[layer]
        self.assertEqual(memory.prefix_history_delta[(first, "compressed_kv", layer)],
                         (owner, 0, 16 // ratio))
        self.assertEqual(memory.prefix_history_delta[(second, "compressed_kv", layer)],
                         (owner, 16 // ratio, 32 // ratio))
        for key in (first, second):
            self.assertEqual(memory.prefix_snapshot_owner[(key, layer)], owner)
            self.assertEqual(memory.prefix_snapshot_piece_locations[
                (key, "compressed_kv", layer)][0], owner)
            self.assertEqual(memory.prefix_snapshot_piece_locations[
                (key, "window_kv", layer)][0], owner)
        self.assertTrue(any(
            event["event_type"] == "resource"
            and event["payload"].get("tensor_class") == "prefix_state_snapshot"
            and event["payload"].get("logical_read_bytes", 0) > 0
            for event in events
        ))

    def test_active_prefix_history_survives_quota_eviction_on_all_backings(self):
        for cluster_name, profile_name in (
            ("m6_a0_b200_tp8.json", "a0_b200_hbm_resident_prefix_on_v1.json"),
            ("m6_a1_b200_tp8.json", "a1_b200_hbm_cm7v_ssd_prefix_on_v1.json"),
            ("m6_a2_b200_tp8.json", "a2_b200_hbf_sram_prefix_on_v1.json"),
            ("m6_a3_b200_tp8.json", "a3_b200_h3_hbm_hbf_prefix_on_v1.json"),
        ):
            with self.subTest(architecture=profile_name[:2]):
                env = simpy.Environment()
                cluster = ClusterConfig.from_file(
                    ROOT / "data/clusters/hbf_arch_v1" / cluster_name
                )
                psla = PSLAConfig.from_file(
                    ROOT / "data/psla/hbf_arch_v1/deepseek-v4.1-flash-fp4.json"
                )
                engine = LLMEngine(
                    env=env, block_size=16, batching="paged-attn",
                    kv_transfer_config=cluster.effective_kv_transfer(),
                    psla_config=psla, cluster_config=cluster, hardware=self.context,
                    parallel_config=cluster.parallel_config,
                    prefill_worker_pool_type="round_robin",
                    decode_worker_pool_type="round_robin",
                    max_parallem_sum=256, latency_backend_type="analytical",
                    prefix_cache_enabled=True, dp_affinity_policy="stable_hash",
                    memory_system_profile_path=str(DIR / profile_name),
                )
                worker = engine.workers[0]
                memory = worker.memory_system
                manager = worker.scheduler.block_manager.kv_cache_manager
                requests = [Request(index + 1000, 32, 1, block_size=16,
                                    arrival_timestamp=0.0,
                                    session_root_id="shared")
                            for index in range(4)]
                for req in requests[:3]:
                    req.hash_ids = ["p16", "p32"]
                requests[3].hash_ids = ["c16", "c32"]
                source, active_b, active_d, contender = requests
                first, second = manager.context_keys(source, 2)
                cold = manager.context_keys(contender, 1)[0]
                if hasattr(memory, "bind_prefix_request"):
                    for req in requests:
                        memory.bind_prefix_request(req, manager.context_keys(req, 1)[0])
                ready_s, _ = memory.publish_prefix_step(
                    [(first, 16, 0, source.id),
                     (second, 32, 16, source.id)], 0.0,
                )
                self.assertTrue(memory.prefix_store.has(first))
                self.assertTrue(memory.prefix_store.has(second))
                memory.prefix_store.capacity_bytes = memory.prefix_store.used_bytes
                for req in (active_b, active_d):
                    ready_s, _ = memory.restore_prefix(
                        req, second, 32, keys=(first, second), ready_s=ready_s,
                    )
                    if req is active_b and hasattr(memory, "prefix_snapshot_piece_locations"):
                        layer = memory.sparse.actual_kv_source_layers[0]
                        location = memory.prefix_snapshot_piece_locations[
                            (second, "window_kv", layer)
                        ]
                        stack, offset, size, _, _ = location
                        page = memory.profile.page_bytes
                        self.assertEqual(offset % page, 0)
                        before_pages = memory.stats["physical_page_read_bytes"]
                        ready_s = memory._fetch(
                            stack, ("window_kv", req.id, layer), size, ready_s,
                        )
                        self.assertEqual(
                            memory.stats["physical_page_read_bytes"] - before_pages,
                            math.ceil(size / page) * page,
                        )
                self.assertEqual(memory.prefix_store.pins[first], 2)
                self.assertFalse(memory.drop_prefix_snapshot(first))
                for _ in range(2):
                    blocked_s, events = memory.publish_prefix_step(
                        [(cold, 16, 0, contender.id)], ready_s,
                    )
                    self.assertEqual(blocked_s, ready_s)
                    self.assertEqual(events, [])
                    self.assertTrue(memory.prefix_store.has(first))
                    self.assertFalse(memory.prefix_store.has(cold))
                    if hasattr(memory, "history_entries"):
                        layer = memory.sparse.actual_kv_source_layers[0]
                        self.assertEqual(memory.history_entries[
                            ("compressed_kv", active_d.id, layer)],
                            32 // memory.sparse.compress_ratios[layer])
                        self.assertIn((first, "compressed_kv", layer),
                                      memory.prefix_history_delta)
                    memory.release_request(active_b.id if _ == 0 else active_d.id)
                    self.assertEqual(memory.prefix_store.pins.get(first, 0), 1 - _)
                ready_s, events = memory.publish_prefix_step(
                    [(cold, 16, 0, contender.id)], ready_s,
                )
                self.assertTrue(memory.prefix_store.has(cold))
                self.assertFalse(memory.prefix_store.has(first))
                self.assertGreater(len(events), 0)
                if hasattr(memory, "prefix_snapshot_piece_locations"):
                    page = memory.profile.page_bytes
                    self.assertGreater(memory.stats["prefix_snapshot_padding_write_bytes"], 0)
                    self.assertTrue(all(
                        location[1] % page == 0
                        for (key, _, _), location
                        in memory.prefix_snapshot_piece_locations.items()
                        if key == cold
                    ))
                    self.assertGreater(
                        memory.prefix_store.entries[cold].quota_bytes,
                        memory.prefix_store.entries[cold].stored_bytes,
                    )

    def test_same_request_plan_off_on_matches_outputs_and_changes_work(self):
        for model_id, cluster_name, off, on in (
            ("deepseek-v4.1-flash-fp4", "m6_a2_b200_tp8.json",
             "a2_b200_hbf_sram_v1.json",
             "a2_b200_hbf_sram_prefix_on_v1.json"),
            ("llama-3.1-405b-fp8", "m8_a0_b200_tp8.json",
             "a0_b200_hbm_resident_v1.json",
             "a0_b200_hbm_resident_prefix_on_v1.json"),
        ):
            with self.subTest(model=model_id):
                off_requests, _ = self._run(model_id, cluster_name, off,
                                            enabled=False)
                on_requests, on_engine = self._run(model_id, cluster_name, on,
                                                   enabled=True)
                self.assertEqual([req.generation_idx for req in off_requests],
                                 [req.generation_idx for req in on_requests])
                self.assertEqual(off_requests[1].cached_prefill_tokens, 0)
                self.assertEqual(on_requests[1].cached_prefill_tokens, 16)
                if model_id.startswith("deepseek"):
                    self.assertGreater(on_engine.workers[0].memory_system.stats
                                       ["prefix_snapshot_write_bytes"], 0)
                else:
                    self.assertEqual(on_engine.workers[0].memory_system.stats
                                     ["prefix_snapshot_write_bytes"], 0)
                    self.assertGreater(
                        on_engine.workers[0].memory_system.snapshot()
                        ["hbm_cached_or_active_full_kv_bytes"], 0,
                    )

    def test_m6_state_restores_on_a0_a1_a3(self):
        for arch, cluster, profile in (
            ("a0", "m6_a0_b200_tp8.json",
             "a0_b200_hbm_resident_prefix_on_v1.json"),
            ("a1", "m6_a1_b200_tp8.json",
             "a1_b200_hbm_cm7v_ssd_prefix_on_v1.json"),
            ("a3", "m6_a3_b200_tp8.json",
             "a3_b200_h3_hbm_hbf_prefix_on_v1.json"),
        ):
            with self.subTest(architecture=arch):
                requests, engine = self._run("deepseek-v4.1-flash-fp4",
                                             cluster, profile, enabled=True)
                self.assertEqual(requests[1].cached_prefill_tokens, 16)
                self.assertEqual(sum(worker.memory_system.stats
                                     ["prefix_snapshot_restores"]
                                     for worker in engine.workers), 8)

    def test_real_preempt_recompute_restores_gdn2_snapshot(self):
        reset_g_time()
        env = simpy.Environment()
        cluster = ClusterConfig.from_file(
            ROOT / "data/clusters/hbf_arch_v1/m4_a2_b200_dp8.json"
        )
        psla = PSLAConfig.from_file(
            ROOT / "data/psla/hbf_arch_v1/gdn2-1.3b-pure.json"
        )
        engine = LLMEngine(
            env=env, block_size=16, batching="paged-attn",
            kv_transfer_config=cluster.effective_kv_transfer(),
            psla_config=psla, cluster_config=cluster, hardware=self.context,
            parallel_config=cluster.parallel_config,
            prefill_worker_pool_type="round_robin",
            decode_worker_pool_type="round_robin",
            max_parallem_sum=256, latency_backend_type="analytical",
            prefix_cache_enabled=True, kv_allocation_mode="scheduled",
            max_num_batched_tokens=32, dp_affinity_policy="stable_hash",
            memory_system_profile_path=str(
                DIR / "a2_b200_hbf_sram_prefix_on_v1.json"
            ),
        )
        # Constrain the real paged allocator to three virtual prefix blocks:
        # one permanent null block plus two causal request blocks. Snapshot
        # data still has its own finite HBF quota and is not counted as 1 B.
        for worker in engine.workers:
            manager = BlockManager(
                16, 3, 8, model=worker.cache_config.model, watermark=0,
                request_state_blocks=lambda req: 0, prefix_caching=True,
                cache_policy="vllm", zero_token_kv=False,
            )
            worker.scheduler.block_manager = manager
            kv = manager.kv_cache_manager
            kv.snapshot_available = (
                lambda key, owner=worker: all(
                    peer.memory_system.has_prefix_snapshot(key)
                    for peer in engine.memory_peers(owner)
                )
            )
            kv.snapshot_evicted = (
                lambda key, owner=worker: [
                    peer.memory_system.drop_prefix_snapshot(key)
                    for peer in engine.memory_peers(owner)
                ]
            )
        requests = [Request(index, 16, 3, block_size=16,
                            arrival_timestamp=0.0, session_root_id="same")
                    for index in range(2)]
        for req in requests:
            req.hash_ids = ["same-block"]
        env.process(LLMSource(env, engine, requests, qps=4,
                              distribution="uniform"))
        env.run()
        engine.raise_if_failed()
        self.assertTrue(all(req.is_done for req in requests))
        self.assertEqual(requests[1].recomputation_count, 1)
        self.assertEqual(requests[1].recomputed_tokens_total, 1)
        self.assertEqual(sum(worker.preempted_cnt for worker in engine.workers), 1)
        self.assertEqual(sum(worker.memory_system.stats["prefix_snapshot_restores"]
                             for worker in engine.workers), 1)

    def test_snapshot_quota_miss_recomputes_instead_of_claiming_kv_hit(self):
        source = json.loads((DIR / "a2_b200_hbf_sram_prefix_on_v1.json").read_text())
        source["prefix_snapshot_capacity_bytes_per_rank"] = 1
        with tempfile.TemporaryDirectory() as temporary:
            profile = Path(temporary) / "tiny-snapshot-a2.json"
            profile.write_text(json.dumps(source))
            for model_id, cluster_name in (
                ("gdn2-1.3b-pure", "m4_a2_b200_dp8.json"),
                ("qwen3.5-35b-a3b-fp8", "m1_a2_b200_tp2_dp4.json"),
            ):
                with self.subTest(model=model_id):
                    requests, engine = self._run(
                        model_id, cluster_name, profile, enabled=True,
                    )
                    self.assertEqual(requests[1].cached_prefill_tokens, 0)
                    self.assertTrue(all(worker.memory_system.prefix_store.used_bytes == 0
                                        for worker in engine.workers))
                    self.assertTrue(all(worker.memory_system.stats[
                        "prefix_snapshot_write_bytes"] == 0
                        for worker in engine.workers))
                    if model_id.startswith("qwen"):
                        self.assertTrue(all(not worker.memory_system.prefix_block_location
                                            for worker in engine.workers))


if __name__ == "__main__":
    unittest.main()
