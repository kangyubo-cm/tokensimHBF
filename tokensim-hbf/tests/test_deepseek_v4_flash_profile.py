"""M5 source-exact bytes and explicit unsupported sparse execution gate."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import simpy

from TokenSim.config.cache_config import CacheConfig
from TokenSim.config.cluster_config import ClusterConfig
from TokenSim.config.parallel_config import ParallelConfig
from TokenSim.config.psla_config import PSLAConfig
from TokenSim.errors import ConfigurationError
from TokenSim.hardware import HardwareContext
from TokenSim.hardware.campaign_memory import MemorySystemProfile
from TokenSim.hardware.device import dtype_bytes
from TokenSim.hardware.sparse_moe_memory import SparseMoeMemorySystem
from TokenSim.latency import build_latency_backend
from TokenSim.operator_data.workload import activation_bytes_for
from TokenSim.llm.llm_engine import LLMEngine
from TokenSim.llm.llm_request import Request, reset_g_time
from TokenSim.moe.routing import ExpertRouting
from util.request import LLMSource


ROOT = Path(__file__).resolve().parents[1]


class DeepSeekV4FlashProfileTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ctx = HardwareContext.load(ROOT / "data")

    def test_pinned_checkpoint_precision_and_mtp_exclusion(self):
        model = self.ctx.model("deepseek-v4-flash-fp4")
        sparse = model.sparse_attention
        self.assertEqual((model.num_layers, model.sliding_window), (43, 128))
        self.assertEqual(len(sparse.compress_ratios), 43)
        self.assertEqual((sparse.compress_ratios.count(0),
                          sparse.compress_ratios.count(4),
                          sparse.compress_ratios.count(128)), (2, 21, 20))
        self.assertEqual(len(sparse.indexer_layers), 21)
        self.assertEqual(sparse.hash_router_layers, 3)
        self.assertEqual(sum(c.global_stored_bytes for c in model.weight_components),
                         156015698140)
        self.assertEqual(sum(c.scale_bytes for c in model.weight_components), 8657400960)
        components = {component.name: component for component in model.weight_components}
        self.assertEqual(components["routed_experts_fp4"].parameters, 277025390592)
        self.assertEqual(components["routed_experts_fp4"].scale_bytes, 8657043456)
        self.assertEqual(components["hash_route_table_i64"].global_stored_bytes, 18616320)
        self.assertEqual(components["routed_experts_fp4"].dtype, "nvfp4")
        self.assertEqual(model.module_dtype("routed_expert"), "nvfp4_a8")
        self.assertEqual(dtype_bytes("nvfp4_a8"), 0.5)
        self.assertEqual(activation_bytes_for("nvfp4_a8"), 1.0)
        device = self.ctx.device("b200_hbf_sram_v1")
        self.assertEqual(device.peak_compute_for("nvfp4_a8").value,
                         device.peak_compute_for("fp8").value)
        self.assertGreater(
            components["compressor_r4_weights_bf16"].global_stored_bytes / 21,
            components["compressor_r128_weights_bf16"].global_stored_bytes / 20,
        )
        self.assertEqual(model.kv_cache_tensors, 1)
        self.assertEqual(model.kv_cache_head_dim, 512)
        self.assertEqual(model.moe.num_moe_layers, 43)
        summary = model.to_dict()
        self.assertEqual(summary["sparse_compressed_history_bytes_per_token_approx"], 6880)
        self.assertEqual(summary["sparse_compressor_state_bytes_per_request"], 12206080)

    def test_moe_work_accounting_has_all_43_layers(self):
        model = self.ctx.model("deepseek-v4-flash-fp4")
        parallel = ParallelConfig(tensor_parallel_size=4, data_parallel_size=2)
        backend = build_latency_backend(
            "analytical", device=self.ctx.device("b200_hbf_sram_v1"),
            model=model, parallel_config=parallel,
        )
        actual_moe_flops = []
        original = backend._moe_layers_stratified

        def observe(requests):
            before = backend._step_work["flops"]
            result = original(requests)
            actual_moe_flops.append(backend._step_work["flops"] - before)
            return result

        backend._moe_layers_stratified = observe
        req = Request(0, 16, 1, block_size=16)
        req.scheduled_tokens = 16
        backend.estimate_step_latency([req])
        expected = (43 * 16 * model.moe.num_experts_per_tok * 2
                    * model.hidden_size * (model.moe_intermediate_size // 4) * 3)
        self.assertEqual(actual_moe_flops, [expected])

    def test_partial_decode_pools_only_on_group_boundary(self):
        model = self.ctx.model("deepseek-v4-flash-fp4")
        parallel = ParallelConfig(tensor_parallel_size=4, data_parallel_size=2)
        backend = build_latency_backend(
            "analytical", device=self.ctx.device("b200_hbf_sram_v1"),
            model=model, parallel_config=parallel,
        )

        def phase(start):
            req = Request(0, start, 2, block_size=16)
            req.generation_idx = 1
            req.num_computed_tokens = start
            req.scheduled_tokens = 1
            backend.estimate_step_latency([req])
            return backend.last_step["layer_phase_budget_us"]

        partial128 = phase(126)
        boundary128 = phase(127)
        self.assertGreater(partial128[3]["compressor_projection_us"], 0)
        self.assertEqual(partial128[3]["compressor_pool_us"], 0)
        self.assertGreater(boundary128[3]["compressor_pool_us"], 0)
        partial4 = phase(2)
        boundary4 = phase(3)
        self.assertEqual(partial4[2]["compressor_pool_us"], 0)
        self.assertEqual(partial4[2]["indexer_pool_us"], 0)
        self.assertGreater(boundary4[2]["compressor_pool_us"], 0)
        self.assertGreater(boundary4[2]["indexer_pool_us"], 0)

    def test_tp_communication_uses_fp32_rows_and_bf16_index_scores(self):
        class Collectives:
            def __init__(self):
                self.calls = []
                self.shards = 0

            def record_tp_shard(self):
                self.shards += 1

            def estimate_tp_collective(self, bytes_, operation="all_reduce", count=1):
                self.calls.append((bytes_, operation, count))
                return count * (1e-6 + bytes_ / 450e9)

        model = self.ctx.model("deepseek-v4-flash-fp4")
        comm = Collectives()
        backend = build_latency_backend(
            "analytical", device=self.ctx.device("b200_hbf_sram_v1"),
            model=model,
            parallel_config=ParallelConfig(tensor_parallel_size=4, data_parallel_size=2),
            communicator=comm,
        )
        req = Request(0, 1024, 2, block_size=16)
        req.generation_idx = 1
        req.num_computed_tokens = 1024
        req.scheduled_tokens = 1
        backend.estimate_step_latency([req])
        self.assertEqual(comm.shards, 1)
        self.assertEqual(len(comm.calls), 22)
        self.assertEqual(comm.calls[-1], (4096 * 4, "all_reduce", 86))
        self.assertTrue(all(call == (256 * 2, "all_reduce", 1)
                            for call in comm.calls[:-1]))
        self.assertEqual(backend.last_step["comm_bytes"],
                         4096 * 4 * 86 + 256 * 2 * 21)
        self.assertEqual(backend.last_step["indexer_score_collective_dtype"], "bf16")
        self.assertEqual(backend.last_step["row_parallel_collective_dtype"], "fp32")
        self.assertTrue(all(backend.last_step["layer_phase_budget_us"][layer]["indexer_comm_us"] > 0
                            for layer in model.sparse_attention.indexer_layers))
        comm.calls.clear()
        prefill = Request(1, 129, 1, block_size=16)
        prefill.scheduled_tokens = 129
        backend.estimate_step_latency([prefill])
        self.assertTrue(all(call == (129 * (129 // 4) * 2, "all_reduce", 1)
                            for call in comm.calls[:-1]))

    def test_mixed_boundary_budgets_follow_groups_and_score_shapes(self):
        model = self.ctx.model("deepseek-v4-flash-fp4")
        device = self.ctx.device("b200_hbf_sram_v1")
        parallel = ParallelConfig(tensor_parallel_size=4, data_parallel_size=2)
        backend = build_latency_backend("analytical", device=device, model=model,
                                        parallel_config=parallel)
        requests = [Request(0, 126, 2, block_size=16),
                    Request(1, 127, 2, block_size=16)]
        for req in requests:
            req.generation_idx = 1
            req.num_computed_tokens = req.prefill_len
            req.scheduled_tokens = 1
        baseline = backend.estimate_step_latency(requests)
        profile = MemorySystemProfile.from_file(
            ROOT / "data/memory_systems/hbf_arch_v1/a2_b200_hbf_sram_v1.json"
        )
        system = SparseMoeMemorySystem(profile, model, device,
                                       tensor_parallel_size=4, tp_rank=0)
        captured = {}

        def capture(req_id, layer, start, count, cursor, phase_s, *, is_prefill,
                    score_comm_schedule=None):
            if layer in {2, 3}:
                captured[(layer, req_id)] = phase_s
            return cursor

        system._sparse_mixer = capture
        system.process_step(
            requests, 0.0, baseline,
            lm_head_latency_s=backend.last_step["lm_head_budget_us"] * 1e-6,
            layer_phase_budget_us=backend.last_step["layer_phase_budget_us"],
            step_overhead_budget_us=backend.last_step["step_overhead_budget_us"],
        )
        for layer in (2, 3):
            self.assertEqual(captured[(layer, 0)]["compressor_pool_us"], 0)
            self.assertAlmostEqual(captured[(layer, 1)]["compressor_pool_us"],
                                   backend.last_step["layer_phase_budget_us"][layer]["compressor_pool_us"] * 1e-6,
                                   places=12)
        self.assertAlmostEqual(
            captured[(2, 0)]["indexer_score_us"] / captured[(2, 1)]["indexer_score_us"],
            31 / 32, places=10,
        )
        self.assertAlmostEqual(
            captured[(2, 0)]["mixer_window_us"] / captured[(2, 1)]["mixer_window_us"],
            127 / 128, places=10,
        )

    def test_long_context_backend_collectives_match_bounded_score_subtiles(self):
        class Collectives:
            def __init__(self):
                self.calls = []

            def record_tp_shard(self):
                pass

            def estimate_tp_collective(self, bytes_, operation="all_reduce", count=1):
                self.calls.append((bytes_, count))
                return count * (1e-6 + bytes_ / 450e9)

        model = self.ctx.model("deepseek-v4-flash-fp4")
        comm = Collectives()
        backend = build_latency_backend(
            "analytical", device=self.ctx.device("b200_hbf_sram_v1"),
            model=model,
            parallel_config=ParallelConfig(tensor_parallel_size=4, data_parallel_size=2),
            communicator=comm,
        )
        backend.internal_token_tile_limit = 1077
        backend.score_stack_count = 8
        req = Request(0, 131072, 1, block_size=16)
        req.num_computed_tokens = 130572
        req.scheduled_tokens = 500
        backend.estimate_step_latency([req])
        self.assertEqual(backend.last_step["indexer_score_query_subtiles"], 21 * 3)
        self.assertEqual(len(backend.score_comm_schedule), 21 * 3)
        expected = [(244 * 32768 * 2, 1), (244 * 32768 * 2, 1),
                    (12 * 32768 * 2, 1)]
        self.assertEqual(comm.calls[:3], expected)
        self.assertEqual(comm.calls[-1], (500 * 4096 * 4, 86))
        self.assertEqual(backend.last_step["layer_phase_budget_us"][2]["indexer_score_cells_total"],
                         500 * 32768)
        total_comm_s = sum(backend.score_comm_schedule.values())
        self.assertAlmostEqual(total_comm_s * 1e6,
                               sum(row["indexer_comm_us"]
                                   for row in backend.last_step["layer_phase_budget_us"]),
                               places=8)

    def test_tp4_rank_ledger_and_dynamic_sparse_state(self):
        model = self.ctx.model("deepseek-v4-flash-fp4")
        sparse = model.sparse_attention
        self.assertEqual(sparse.compressor_state_bytes(), 12206080)
        self.assertEqual(sparse.approximate_history_bytes_per_token("bf16"), 6880)
        self.assertEqual(sparse.compressed_history_bytes(1024, "bf16"), 7045120)
        for arch in ("a2", "a3"):
            with self.subTest(arch=arch):
                bundle = json.loads((ROOT / "data/memory_systems/hbf_arch_v1"
                                     / f"m5_{arch}_tensor_residency.json").read_text())
                self.assertEqual(bundle["status"], "local_fixture_passed_manager_review_pending")
                self.assertEqual(len(bundle["ranks"]), 8)
                self.assertTrue(all(rank["weight_bytes"] == 40662817564
                                    and rank["compressor_state_bytes_per_request"] == 12206080
                                    for rank in bundle["ranks"]))
                self.assertTrue(all(rank["indexer_score_workspace_reserved_bytes_per_stack"]
                                    == 2 << 20 for rank in bundle["ranks"]))
                self.assertTrue(all(sum(row.get("rank_reserved_bytes_per_stack", 0)
                                        for row in rank["rows"]
                                        if row["tensor_class"] == "indexer_score_workspace")
                                    == 8 * (2 << 20) for rank in bundle["ranks"]))
        device = self.ctx.device("b200_hbf_sram_v1")
        parallel = ParallelConfig(tensor_parallel_size=4, data_parallel_size=2)
        cache = CacheConfig(16, device, model, parallel_config=parallel)
        self.assertFalse(cache.prefix_caching)
        request = type("Req", (), {"prefill_len": 1024, "decode_len": 0})()
        reserved = 43 * (128 + 16) * 512 * 2 + 12206080 + 7045120
        self.assertEqual(cache.request_state_blocks(request), reserved // 16)
        with self.assertRaisesRegex(ConfigurationError, "snapshot"):
            CacheConfig(16, device, model, parallel_config=parallel,
                        prefix_cache_enabled=True)
        with self.assertRaisesRegex(ConfigurationError, "not interchangeable"):
            build_latency_backend("operator_table", device=device, model=model,
                                  parallel_config=parallel)

    def test_source_specific_analytical_phase_budget(self):
        model = self.ctx.model("deepseek-v4-flash-fp4")
        device = self.ctx.device("b200_hbf_sram_v1")
        parallel = ParallelConfig(tensor_parallel_size=4, data_parallel_size=2)
        backend = build_latency_backend("analytical", device=device, model=model,
                                        parallel_config=parallel)
        req = Request(7, 8, 2, block_size=16)
        req.hash_ids = ["stable-prefix"]
        req.scheduled_tokens = 8
        latency = backend.estimate_step_latency([req])
        self.assertGreater(latency, 0)
        self.assertGreater(backend.last_step["components_us"]["conversion"], 0)
        self.assertGreater(backend.last_step["scale_bytes"], 0)
        rows = backend.last_step["layer_phase_budget_us"]
        self.assertEqual(len(rows), 43)
        self.assertEqual(rows[0]["compressor_projection_us"], 0)
        self.assertEqual(rows[0]["indexer_projection_us"], 0)
        self.assertGreater(rows[2]["compressor_projection_us"], 0)
        self.assertGreater(rows[2]["indexer_projection_us"], 0)
        self.assertGreater(rows[3]["compressor_projection_us"], 0)
        self.assertEqual(rows[3]["indexer_projection_us"], 0)
        phase_sum = sum(sum(value for key, value in row.items() if key.endswith("_us"))
                        for row in rows)
        phase_sum += (backend.last_step["lm_head_budget_us"]
                      + backend.last_step["step_overhead_budget_us"])
        self.assertAlmostEqual(phase_sum * 1e-6, latency, places=10)
        self.assertAlmostEqual(
            sum(backend.last_step["components_us"].values()) * 1e-6,
            latency, places=10,
        )

    def test_sparse_attention_counts_only_causally_completed_groups(self):
        model = self.ctx.model("deepseek-v4-flash-fp4")
        backend = build_latency_backend(
            "analytical", device=self.ctx.device("b200_hbf_sram_v1"), model=model,
            parallel_config=ParallelConfig(tensor_parallel_size=4, data_parallel_size=2),
        )
        req = Request(0, 129, 1, block_size=16)
        req.scheduled_tokens = 129
        for ratio, indexer in ((4, True), (128, False)):
            with self.subTest(ratio=ratio):
                flops, read_bytes, index_flops = backend._context_work(
                    [req], ratio, indexer=indexer
                )
                positions = sum(
                    min(128, token) +
                    (min(512, token // ratio) if indexer else token // ratio)
                    for token in range(1, 130)
                )
                self.assertEqual(flops, 4 * positions * 16 * 512)
                self.assertEqual(read_bytes, positions * 512 * 2)
                self.assertEqual(index_flops,
                                 2 * 129 * (129 // ratio) * 16 * 128
                                 if indexer else 0)

    def test_early_hash_route_reuses_block_identity_then_uniform_route(self):
        model = self.ctx.model("deepseek-v4-flash-fp4")
        routing = ExpertRouting(model.moe)
        first = Request(1, 16, 1, block_size=16)
        second = Request(2, 16, 1, block_size=16)
        first.hash_ids = ["same-prefix"]
        second.hash_ids = ["same-prefix"]
        for layer in range(3):
            self.assertEqual(routing.synthetic_histogram_for_range(first, 0, 16, layer),
                             routing.synthetic_histogram_for_range(second, 0, 16, layer))
            whole = routing.synthetic_histogram_for_range(first, 0, 16, layer)
            split = routing.synthetic_histogram_for_range(first, 0, 8, layer)
            for expert, count in routing.synthetic_histogram_for_range(first, 8, 8, layer).items():
                split[expert] = split.get(expert, 0) + count
            self.assertEqual(whole, split)
        self.assertNotEqual(routing.synthetic_histogram_for_range(first, 0, 16, 3),
                            routing.synthetic_histogram_for_range(second, 0, 16, 3))

    def test_a2_a3_small_engine_fixture_has_sparse_resource_events(self):
        for arch in ("a2", "a3"):
            with self.subTest(arch=arch):
                reset_g_time()
                env = simpy.Environment()
                cluster = ClusterConfig.from_file(
                    ROOT / "data/clusters/hbf_arch_v1" / f"m5_{arch}_b200_tp4_dp2.json"
                )
                psla = PSLAConfig.from_file(
                    ROOT / "data/psla/hbf_arch_v1/deepseek-v4-flash-fp4.json"
                )
                memory = ("a2_b200_hbf_sram_v1.json" if arch == "a2"
                          else "a3_b200_h3_hbm_hbf_v1.json")
                engine = LLMEngine(
                    env=env, block_size=16, batching="paged-attn",
                    kv_transfer_config=cluster.effective_kv_transfer(),
                    psla_config=psla, cluster_config=cluster, hardware=self.ctx,
                    parallel_config=cluster.parallel_config,
                    prefill_worker_pool_type="round_robin", decode_worker_pool_type="round_robin",
                    max_parallem_sum=256, latency_backend_type="analytical",
                    prefix_cache_enabled=False, dp_affinity_policy="stable_hash",
                    memory_system_profile_path=str(ROOT / "data/memory_systems/hbf_arch_v1" / memory),
                )
                events = []
                engine.set_campaign_event_sink(events.append)
                req = Request(0, 1, 1, block_size=16, arrival_timestamp=0.0,
                              session_root_id="0")
                engine.validate_request_capacity([req])
                env.process(LLMSource(env, engine, [req], qps=4, distribution="uniform"))
                env.run()
                engine.raise_if_failed()
                self.assertTrue(req.is_done)
                self.assertEqual({event["rank_id"] for event in events
                                  if event["event_type"] == "resource"}, {0, 1, 2, 3})
                capabilities = {event["payload"]["component"] for event in events
                                if event["event_type"] == "capability"}
                self.assertIn("compressed_sparse_moe_kv", capabilities)
                self.assertIn("synthetic_sparse_selection", capabilities)

    def test_sparse_model_without_finite_memory_path_is_explicitly_rejected(self):
        cluster = ClusterConfig.from_file(
            ROOT / "data/clusters/hbf_arch_v1/m5_a2_b200_tp4_dp2.json"
        )
        psla = PSLAConfig.from_file(
            ROOT / "data/psla/hbf_arch_v1/deepseek-v4-flash-fp4.json"
        )
        with self.assertRaisesRegex(ConfigurationError, "A0/A1"):
            LLMEngine(
                env=simpy.Environment(), block_size=16, batching="paged-attn",
                kv_transfer_config=cluster.effective_kv_transfer(),
                psla_config=psla, cluster_config=cluster, hardware=self.ctx,
                parallel_config=cluster.parallel_config,
                prefill_worker_pool_type="round_robin", decode_worker_pool_type="round_robin",
                max_parallem_sum=256, latency_backend_type="analytical",
                prefix_cache_enabled=False, dp_affinity_policy="stable_hash",
            )

    def test_a2_engine_prefill_and_decode_cross_compression_boundaries(self):
        reset_g_time()
        env = simpy.Environment()
        cluster = ClusterConfig.from_file(
            ROOT / "data/clusters/hbf_arch_v1/m5_a2_b200_tp4_dp2.json"
        )
        psla = PSLAConfig.from_file(
            ROOT / "data/psla/hbf_arch_v1/deepseek-v4-flash-fp4.json"
        )
        engine = LLMEngine(
            env=env, block_size=16, batching="paged-attn",
            kv_transfer_config=cluster.effective_kv_transfer(),
            psla_config=psla, cluster_config=cluster, hardware=self.ctx,
            parallel_config=cluster.parallel_config,
            prefill_worker_pool_type="round_robin", decode_worker_pool_type="round_robin",
            max_parallem_sum=256, latency_backend_type="analytical",
            prefix_cache_enabled=False, dp_affinity_policy="stable_hash",
            memory_system_profile_path=str(
                ROOT / "data/memory_systems/hbf_arch_v1/a2_b200_hbf_sram_v1.json"
            ),
        )
        events = []
        engine.set_campaign_event_sink(events.append)
        req = Request(0, 129, 2, block_size=16, arrival_timestamp=0.0,
                      session_root_id="0")
        req.hash_ids = [f"prefix-{i}" for i in range(9)]
        engine.validate_request_capacity([req])
        env.process(LLMSource(env, engine, [req], qps=4, distribution="uniform"))
        env.run()
        engine.raise_if_failed()
        self.assertTrue(req.is_done)
        last = engine.workers[0].latency_backend.last_step
        self.assertEqual(last["indexer_score_query_subtiles"],
                         last["campaign_memory"]["indexer_score_subtiles_executed"])
        resources = {event["payload"]["tensor_class"] for event in events
                     if event["event_type"] == "resource"}
        self.assertTrue(any(event["payload"].get("scale_bytes", 0) > 0
                            for event in events if event["event_type"] == "operator"))
        for event in events:
            if event["event_type"] != "operator" or event["payload"]["kind"] != "compressed_sparse_moe":
                continue
            payload = event["payload"]
            self.assertAlmostEqual(
                payload["bytes"],
                payload["weight_bytes"] + payload["kv_bytes"]
                + payload["state_read_bytes"] + payload["state_write_bytes"]
                + payload["activation_bytes"] + payload["scale_bytes"],
                places=6,
            )
        self.assertTrue({"compressed_kv", "indexer_cache", "compressor_state",
                         "hash_table", "expert_weights"}.issubset(resources))
        self.assertEqual({event["rank_id"] for event in events
                          if event["event_type"] == "resource"}, {0, 1, 2, 3})


if __name__ == "__main__":
    unittest.main()
