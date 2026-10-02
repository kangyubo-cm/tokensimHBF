"""Pinned M3 KDA/MLA BF16 profile, TP residency and finite HBF execution."""

from __future__ import annotations

import json
import unittest
from dataclasses import replace
from pathlib import Path

import simpy

from TokenSim.config.cluster_config import ClusterConfig
from TokenSim.config.parallel_config import ParallelConfig
from TokenSim.config.psla_config import PSLAConfig
from TokenSim.hardware import HardwareContext
from TokenSim.hardware.campaign_memory import MemorySystemProfile
from TokenSim.hardware.hybrid_moe_memory import HybridMoeMemorySystem
from TokenSim.latency import build_latency_backend
from TokenSim.llm.llm_engine import LLMEngine
from TokenSim.llm.llm_request import Request, reset_g_time
from TokenSim.moe.placement import build_expert_placement
from util.request import LLMSource


ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = "kimi-linear-48b-a3b-bf16"


class KimiLinearBF16ProfileTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ctx = HardwareContext.load(ROOT / "data")

    def _backend(self, architecture: str):
        model = self.ctx.model(MODEL_ID)
        parallel = ParallelConfig(tensor_parallel_size=2, data_parallel_size=4)
        device_id = "b200_hbf_sram_v1" if architecture == "a2" else "b200_h3_hbm_hbf_v1"
        backend = build_latency_backend(
            "analytical", device=self.ctx.device(device_id), model=model,
            parallel_config=parallel,
            expert_placement=build_expert_placement(model.moe, parallel,
                                                    total_layers=model.num_layers),
        )
        return model, backend

    def test_exact_headers_and_tp_residency(self):
        model, _ = self._backend("a2")
        self.assertEqual((model.num_layers, model.layer_mixers.count("linear_attention"),
                          model.layer_mixers.count("full_attention")), (27, 20, 7))
        self.assertEqual(model.layer_ffns.count("moe"), 26)
        self.assertEqual(model.layer_ffns[0], "dense")
        self.assertEqual(sum(c.global_stored_bytes for c in model.weight_components), 98245528576)
        self.assertEqual(sum(c.global_stored_bytes for c in model.weight_components
                             if c.dtype == "fp32"), 330240)
        for arch in ("a2", "a3"):
            with self.subTest(arch=arch):
                bundle = json.loads((ROOT / "data/memory_systems/hbf_arch_v1"
                                     / f"m3_{arch}_tensor_residency.json").read_text())
                self.assertEqual(len(bundle["ranks"]), 8)
                for rank in bundle["ranks"]:
                    rows = rank["rows"]
                    self.assertEqual(sum(row["rank_stored_bytes"] for row in rows
                                         if row.get("logical_parameters") is not None), 49159325440)
                    self.assertEqual(sum(row["rank_bytes_per_token"] for row in rows
                                         if row["tensor_class"] == "kv_cache"), 8064)
                    self.assertEqual(sum(row["rank_stored_bytes_per_request"] for row in rows
                                         if row["tensor_class"] == "linear_state"), 20 * (1 << 20))
                    self.assertEqual(sum(row["rank_stored_bytes_per_request"] for row in rows
                                         if row["tensor_class"] == "convolution_state"), 737280)

    def test_layer_phase_budget_and_kda_mla_state(self):
        model, backend = self._backend("a2")
        self.assertFalse(model.shared_expert_output_gate)
        profile = MemorySystemProfile.from_file(
            ROOT / "data/memory_systems/hbf_arch_v1/a2_b200_hbf_sram_v1.json"
        )
        system = HybridMoeMemorySystem(profile, model, self.ctx.device(profile.device_id),
                                       tensor_parallel_size=2, tp_rank=0)
        self.assertEqual(system.kv_bytes_per_token_layer, 1152)
        self.assertEqual(system.expert_base_bytes, 7077888)
        self.assertEqual(system.expert_extra_bytes, 0)
        self.assertEqual(system.expert_layer_ordinals[1], 0)
        self.assertEqual(system.expert_layer_ordinals[26], 25)
        self.assertNotIn(0, system.expert_layer_ordinals)
        self.assertIn("dense_ffn", system.fixed_weight_groups[0])
        self.assertTrue(any(key[0] == "dense_ffn_bf16"
                            for _, tiles in system.fixed_weight_groups[0]["dense_ffn"]
                            for _, key, _ in tiles))
        self.assertIn("mixer_post", system.fixed_weight_groups[0])
        self.assertIn("mixer_post", system.fixed_weight_groups[3])
        req = Request(0, 32, 2, block_size=16)
        req.scheduled_tokens = 32
        baseline = backend.estimate_step_latency([req])
        with_gate = replace(model, shared_expert_output_gate=True)
        parallel = ParallelConfig(tensor_parallel_size=2, data_parallel_size=4)
        with_gate_backend = build_latency_backend(
            "analytical", device=self.ctx.device("b200_hbf_sram_v1"), model=with_gate,
            parallel_config=parallel,
            expert_placement=build_expert_placement(with_gate.moe, parallel,
                                                    total_layers=with_gate.num_layers),
        )
        with_gate_latency = with_gate_backend.estimate_step_latency([req])
        gate_delta_us = (with_gate_backend.last_step["components_us"]["shared_expert"]
                         - backend.last_step["components_us"]["shared_expert"])
        self.assertGreater(gate_delta_us, 0)
        self.assertAlmostEqual((with_gate_latency - baseline) * 1e6, gate_delta_us, places=7)
        phase = backend.last_step["layer_phase_budget_us"]
        self.assertEqual(len(phase), 27)
        self.assertGreater(phase[0]["ffn_dense_us"], 0)
        self.assertEqual(phase[0]["ffn_expert_us"], 0)
        self.assertTrue(all(item["ffn_expert_us"] > 0 for item in phase[1:]))
        self.assertNotEqual(phase[0]["mixer_core_us"], phase[3]["mixer_core_us"])
        prefill = system.process_step(
            [req], 0.0, baseline,
            lm_head_latency_s=backend.last_step["lm_head_budget_us"] * 1e-6,
            expert_ids_by_layer=backend.moe_expert_ids_by_layer,
            layer_phase_budget_us=phase,
            step_overhead_budget_us=backend.last_step["step_overhead_budget_us"],
        )
        self.assertEqual(len(prefill["moe_expert_union_per_layer"]), 26)
        self.assertEqual(system.stats["logical_kv_write_bytes"], 32 * 8064)
        self.assertEqual(system.stats["logical_state_write_bytes"], 20 * (1 << 20))
        prefill_baseline = baseline
        req.generation_idx = 1
        req.num_computed_tokens = 32
        req.scheduled_tokens = 1
        baseline = backend.estimate_step_latency([req])
        system.process_step(
            [req], prefill_baseline + prefill["exposed_stall_s"], baseline,
            lm_head_latency_s=backend.last_step["lm_head_budget_us"] * 1e-6,
            expert_ids_by_layer=backend.moe_expert_ids_by_layer,
            layer_phase_budget_us=backend.last_step["layer_phase_budget_us"],
            step_overhead_budget_us=backend.last_step["step_overhead_budget_us"],
        )
        self.assertEqual(system.stats["logical_kv_read_bytes"], 32 * 8064)

    def test_a2_a3_engine_fixture_covers_all_tp_ranks(self):
        for arch in ("a2", "a3"):
            with self.subTest(arch=arch):
                reset_g_time()
                env = simpy.Environment()
                cluster = ClusterConfig.from_file(
                    ROOT / "data/clusters/hbf_arch_v1" / f"m3_{arch}_b200_tp2_dp4.json"
                )
                psla = PSLAConfig.from_file(ROOT / "data/psla/hbf_arch_v1"
                                            / f"{MODEL_ID}.json")
                profile_path = (ROOT / "data/memory_systems/hbf_arch_v1"
                                / ("a2_b200_hbf_sram_v1.json" if arch == "a2"
                                   else "a3_b200_h3_hbm_hbf_v1.json"))
                engine = LLMEngine(
                    env=env, block_size=16, batching="paged-attn",
                    kv_transfer_config=cluster.effective_kv_transfer(),
                    psla_config=psla, cluster_config=cluster, hardware=self.ctx,
                    parallel_config=cluster.parallel_config,
                    prefill_worker_pool_type="round_robin", decode_worker_pool_type="round_robin",
                    max_parallem_sum=256, latency_backend_type="analytical",
                    prefix_cache_enabled=False, dp_affinity_policy="stable_hash",
                    memory_system_profile_path=str(profile_path),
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
                                  if event["event_type"] == "resource"}, {0, 1})
                self.assertGreater(engine.workers[0].parallel_communicator.stats.latency_total, 0)
                capabilities = {event["payload"]["component"] for event in events
                                if event["event_type"] == "capability"}
                operator_kinds = {event["payload"]["kind"] for event in events
                                  if event["event_type"] == "operator"}
                self.assertIn("hybrid_kda_mla_moe_kv", capabilities)
                self.assertIn("module_weight_components", capabilities)
                self.assertNotIn("mixed_fp8_weight_components", capabilities)
                self.assertNotIn("scale_tile_colocation", capabilities)
                self.assertIn("hybrid_kda_mla_moe", operator_kinds)

    def test_a2_prefill_exceeding_one_activation_tile(self):
        model, backend = self._backend("a2")
        profile = MemorySystemProfile.from_file(
            ROOT / "data/memory_systems/hbf_arch_v1/a2_b200_hbf_sram_v1.json"
        )
        system = HybridMoeMemorySystem(profile, model, self.ctx.device(profile.device_id),
                                       tensor_parallel_size=2, tp_rank=0)
        prompt = system._max_token_tile() + 1
        req = Request(4, prompt, 2, block_size=16)
        req.scheduled_tokens = prompt
        baseline = backend.estimate_step_latency([req])
        result = system.process_step(
            [req], 0.0, baseline,
            lm_head_latency_s=backend.last_step["lm_head_budget_us"] * 1e-6,
            expert_ids_by_layer=backend.moe_expert_ids_by_layer,
            layer_phase_budget_us=backend.last_step["layer_phase_budget_us"],
            step_overhead_budget_us=backend.last_step["step_overhead_budget_us"],
        )
        self.assertEqual(result["internal_token_tiles"], 2)
        self.assertEqual(system.stats["logical_kv_write_bytes"], prompt * 8064)
        self.assertLessEqual(result["workspace_peak_bytes_per_stack"],
                             profile.controller_sram_bytes_per_stack)


if __name__ == "__main__":
    unittest.main()
