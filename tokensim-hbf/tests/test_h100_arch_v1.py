"""H100 study capacity, paired geometry and nonnative low-bit execution."""

from __future__ import annotations

import json
import math
import unittest
from pathlib import Path

import simpy

from TokenSim.config.cache_config import CacheConfig
from TokenSim.config.cluster_config import ClusterConfig
from TokenSim.config.parallel_config import ParallelConfig
from TokenSim.config.psla_config import PSLAConfig
from TokenSim.hardware import HardwareContext
from TokenSim.hardware.campaign_memory import HbfSramMemorySystem, MemorySystemProfile
from TokenSim.hardware.ced_engram_memory import CEDEngramMemorySystem
from TokenSim.hardware.dense_attention_memory import DenseAttentionMemorySystem
from TokenSim.hardware.hbm_resident import HBMResidentMemorySystem, HBMResidentProfile
from TokenSim.hardware.hybrid_moe_memory import HybridMoeMemorySystem
from TokenSim.hardware.mla_moe_memory import MLAMoeMemorySystem
from TokenSim.hardware.sparse_moe_memory import SparseMoeMemorySystem
from TokenSim.latency import build_latency_backend
from TokenSim.llm.llm_engine import LLMEngine
from TokenSim.llm.llm_request import Request, reset_g_time
from TokenSim.operator_data.workload import activation_bytes_for
from util.request import LLMSource


ROOT = Path(__file__).resolve().parents[1]
PROFILES = ROOT / "data/memory_systems/hbf_arch_v1"
CLUSTERS = ROOT / "data/clusters/hbf_arch_v1"
MODELS = (
    (1, "qwen3.5-35b-a3b-fp8", 2, 4),
    (2, "qwen3.5-397b-a17b-fp8", 8, 1),
    (3, "kimi-linear-48b-a3b-bf16", 2, 4),
    (4, "gdn2-1.3b-pure", 1, 8),
    (5, "deepseek-v4-flash-fp4", 4, 2),
    (6, "deepseek-v4.1-flash-fp4", 8, 1),
    (7, "kimi-k2.7-code-int4", 8, 1),
    (8, "llama-3.1-405b-fp8", 8, 1),
)
H100_PROFILE = {
    0: "a0_h100_hbm_resident_v1.json",
    1: "a1_h100_hbm_cm7v_ssd_v1.json",
    2: "a2_h100_hbf_sram_v1.json",
    3: "a3_h100_h3_hbm_hbf_v1.json",
}
B200_PROFILE = {
    0: "a0_b200_hbm_resident_v1.json",
    1: "a1_b200_hbm_cm7v_ssd_v1.json",
    2: "a2_b200_hbf_sram_v1.json",
    3: "a3_b200_h3_hbm_hbf_v1.json",
}


class H100ArchV1Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.context = HardwareContext.load(ROOT / "data")

    def _profile(self, arch: int):
        path = PROFILES / H100_PROFILE[arch]
        return (HBMResidentProfile.from_file(path) if arch == 0
                else MemorySystemProfile.from_file(path))

    def test_four_architectures_preserve_media_and_share_one_h100_entry(self):
        native = self.context.device("h100_sxm")
        devices = [self.context.device(self._profile(arch).device_id)
                   for arch in range(4)]
        self.assertEqual([int(device.memory_capacity_bytes.value) for device in devices],
                         [80 << 30, 80 << 30, 8 * (40 << 20), 8 * (24 << 30)])
        self.assertTrue(all(device.memory_bandwidth_bytes_per_s.value == 3.35e12
                            for device in devices))
        self.assertTrue(all("nvfp4" not in device.peak_compute
                            and device.peak_compute_for("fp8").value
                            == native.peak_compute_for("fp8").value
                            for device in devices))
        self.assertTrue(all(device.analytical[
            "w4a16_dequant_workspace_bytes_per_stack"] == 2 << 20
            for device in devices))
        for arch in (1, 2, 3):
            new = self._profile(arch)
            old = MemorySystemProfile.from_file(PROFILES / B200_PROFILE[arch])
            self.assertEqual(new.media_capacity_bytes_per_stack,
                             old.media_capacity_bytes_per_stack)
            self.assertEqual(new.media_read_bytes_per_s_per_stack,
                             old.media_read_bytes_per_s_per_stack)
            self.assertEqual(new.media_write_bytes_per_s_per_stack,
                             old.media_write_bytes_per_s_per_stack)
            self.assertEqual(new.h2f_read_bytes_per_s_per_stack,
                             old.h2f_read_bytes_per_s_per_stack)
            self.assertEqual(new.h2f_write_bytes_per_s_per_stack,
                             old.h2f_write_bytes_per_s_per_stack)
            self.assertEqual(new.page_bytes, old.page_bytes)
            self.assertEqual(new.stacks, old.stacks)
            self.assertEqual(new.primary_shared_bus_bytes_per_s, 3.35e12)
            if arch != 1:
                self.assertEqual(new.gpu_shared_entry_bytes_per_s, 3.35e12)
            else:
                self.assertEqual(new.gpu_shared_entry_bytes_per_s,
                                 old.gpu_shared_entry_bytes_per_s)
                self.assertEqual(new.ssd_read_iops_per_stack,
                                 old.ssd_read_iops_per_stack)
                self.assertEqual(new.ssd_small_io_curve,
                                 old.ssd_small_io_curve)
                self.assertEqual(new.hbm_cache_bytes_per_stack * 4, 80 << 30)
                self.assertEqual(new.hbm_runtime_reserved_bytes_per_stack,
                                 old.hbm_runtime_reserved_bytes_per_stack)
        self.assertEqual(self._profile(0).array_read_bytes_per_s, 3.35e12)
        self.assertEqual(self._profile(3).hbm_array_read_bytes_per_s, 3.35e12)
        self.assertEqual(self._profile(3).hbm_array_write_bytes_per_s, 3.35e12)

    def test_all_32_clusters_keep_model_parallelism_and_common_fabric(self):
        files = tuple(CLUSTERS.glob("m*_a*_h100_*.json"))
        self.assertEqual(len(files), 32)
        for model_number, _, tp, dp in MODELS:
            for arch in range(4):
                with self.subTest(model=model_number, arch=arch):
                    candidates = tuple(CLUSTERS.glob(
                        f"m{model_number}_a{arch}_h100_*.json"
                    ))
                    self.assertEqual(len(candidates), 1)
                    new = json.loads(candidates[0].read_text())
                    old = json.loads((CLUSTERS / candidates[0].name.replace(
                        "_h100_", "_b200_"
                    )).read_text())
                    expected = json.loads(json.dumps(old))
                    for group in expected["worker_groups"]:
                        group["hardware"] = self._profile(arch).device_id
                    self.assertEqual(new, expected)
                    config = ClusterConfig.from_file(candidates[0])
                    self.assertEqual(config.parallel_config.tensor_parallel_size, tp)
                    self.assertEqual(config.parallel_config.data_parallel_size, dp)
                    self.assertEqual(config.parallel_config.pipeline_parallel_size, 1)
                    self.assertEqual(new["topology"], "common_fabric_v1")
                    self.assertEqual(new["num_workers"], 8)

    def test_existing_b200_a1_near_capacity_uses_its_unchanged_default(self):
        profile = MemorySystemProfile.from_file(PROFILES / B200_PROFILE[1])
        device = self.context.device(profile.device_id)
        model = self.context.model("llama-3.1-405b-fp8")
        memory = DenseAttentionMemorySystem(
            profile, model, device, tensor_parallel_size=8, tp_rank=0,
        )
        self.assertEqual(profile.hbm_runtime_reserved_bytes_per_stack, 0)
        self.assertEqual(memory.near_bytes_per_stack,
                         profile.hbm_cache_bytes_per_stack)

    def test_fp4_storage_uses_h100_w4a16_and_b200_keeps_w4a8(self):
        self.assertEqual(activation_bytes_for("nvfp4_wo"), 2)
        for model_id, tp in (("deepseek-v4-flash-fp4", 4),
                             ("deepseek-v4.1-flash-fp4", 8)):
            with self.subTest(model=model_id):
                model = self.context.model(model_id)
                self.assertEqual(model.module_dtype("routed_expert"), "nvfp4_a8")
                self.assertTrue(any(part.dtype == "nvfp4" and part.scale_bytes > 0
                                    for part in model.weight_components
                                    if part.access_pattern == "routed_expert"))
                parallel = ParallelConfig(tensor_parallel_size=tp,
                                          data_parallel_size=8 // tp)
                req = Request(0, 16, 1, block_size=16)
                req.scheduled_tokens = 16
                h100 = build_latency_backend(
                    "analytical", device=self.context.device("h100_hbf_sram_v1"),
                    model=model, parallel_config=parallel,
                )
                b200 = build_latency_backend(
                    "analytical", device=self.context.device("b200_hbf_sram_v1"),
                    model=model, parallel_config=parallel,
                )
                h100.estimate_step_latency([req])
                b200.estimate_step_latency([req])
                self.assertEqual(h100.last_step["routed_expert_execution_dtype"],
                                 "nvfp4_wo")
                self.assertEqual(b200.last_step["routed_expert_execution_dtype"],
                                 "nvfp4_a8")
                self.assertGreater(h100.last_step["fp4_w4a16_dequant_us"], 0)
                if model_id == "deepseek-v4.1-flash-fp4":
                    self.assertGreater(h100.last_step["indexer_fp4_unpack_us"], 0)
                    self.assertGreater(h100.last_step["indexer_fp4_unpack_vectors"], 0)
                    self.assertLess(
                        h100.last_step["indexer_fp4_unpack_vectors"],
                        sum(row.get("indexer_score_cells_total", 0)
                            for row in h100.last_step["layer_phase_budget_us"]),
                    )
                    self.assertIn("not_additive", h100.last_step[
                        "indexer_fp4_unpack_accounting"])
                else:
                    self.assertEqual(h100.last_step["indexer_fp4_unpack_us"], 0)
                self.assertEqual(b200.last_step["fp4_w4a16_dequant_us"], 0)
                self.assertEqual(b200.last_step["indexer_fp4_unpack_us"], 0)
                self.assertGreater(h100.last_step["scale_bytes"], 0)
                self.assertEqual(self.context.device("h100_hbf_sram_v1")
                                 .peak_compute_for("nvfp4_wo").value,
                                 self.context.device("h100_hbf_sram_v1")
                                 .peak_compute_for("bf16").value)

    def test_w4a16_reconsumes_experts_across_internal_token_bins(self):
        model = self.context.model("deepseek-v4-flash-fp4")
        parallel = ParallelConfig(tensor_parallel_size=4, data_parallel_size=2)
        request = Request(0, 16, 1, block_size=16)
        request.scheduled_tokens = 16
        for arch in (2, 3):
            with self.subTest(architecture=arch):
                profile = self._profile(arch)
                device = self.context.device(profile.device_id)
                single = build_latency_backend(
                    "analytical", device=device, model=model,
                    parallel_config=parallel,
                )
                single.internal_token_tile_limit = 16
                single.score_stack_count = profile.stacks
                single.estimate_step_latency([request])
                split = build_latency_backend(
                    "analytical", device=device, model=model,
                    parallel_config=parallel,
                )
                split.internal_token_tile_limit = 8
                split.score_stack_count = profile.stacks
                baseline = split.estimate_step_latency([request])
                self.assertGreater(split.last_step["fp4_w4a16_dequant_us"],
                                   single.last_step["fp4_w4a16_dequant_us"])
                self.assertEqual(len(split.last_step["layer_phase_budget_us"][0][
                    "ffn_expert_dequant_us_by_bin"]), 2)
                packed_per = split._w4a16_packed_per_expert
                scale_per = split._w4a16_scale_per_expert
                fragment_per = math.ceil(packed_per * 4 / (2 << 20))
                active_total = 0
                repeated = False
                for layer in split._step_moe_union:
                    first = set(split.expert_routing.synthetic_histogram_for_range(
                        request, 0, 8, layer,
                    ))
                    second = set(split.expert_routing.synthetic_histogram_for_range(
                        request, 8, 8, layer,
                    ))
                    repeated |= bool(first & second)
                    active_total += len(first) + len(second)
                    row = split.last_step["layer_phase_budget_us"][layer]
                    self.assertEqual(row["ffn_expert_dequant_active_by_bin"],
                                     (len(first), len(second)))
                self.assertTrue(repeated)
                self.assertAlmostEqual(
                    split.last_step["fp4_w4a16_packed_consumed_bytes"],
                    active_total * packed_per, places=4,
                )
                self.assertAlmostEqual(
                    split.last_step["fp4_w4a16_scale_consumed_bytes"],
                    active_total * scale_per, places=4,
                )
                self.assertAlmostEqual(
                    split.last_step["fp4_w4a16_unpack_flops"],
                    active_total * packed_per * 4, places=4,
                )
                self.assertEqual(
                    split.last_step["fp4_w4a16_fragment_consumptions"],
                    active_total * fragment_per,
                )
                self.assertAlmostEqual(
                    split.last_step["fp4_w4a16_dequant_us"],
                    sum(sum(row["ffn_expert_dequant_us_by_bin"])
                        for row in split.last_step["layer_phase_budget_us"]),
                    places=7,
                )
                memory = SparseMoeMemorySystem(
                    profile, model, device, tensor_parallel_size=4, tp_rank=0,
                )
                memory._max_token_tile = lambda: 8
                result = memory.process_step(
                    [request], 0.0, baseline,
                    lm_head_latency_s=split.last_step["lm_head_budget_us"] * 1e-6,
                    expert_ids_by_layer=split.moe_expert_ids_by_layer,
                    layer_phase_budget_us=split.last_step["layer_phase_budget_us"],
                    step_overhead_budget_us=split.last_step["step_overhead_budget_us"],
                    score_comm_schedule=split.score_comm_schedule,
                )
                self.assertEqual(result["w4a16_dequant_fragment_consumptions"],
                                 active_total * fragment_per)

    def test_m7_int4_reconsumes_repeated_experts_in_bounded_fragments(self):
        model = self.context.model("kimi-k2.7-code-int4")
        parallel = ParallelConfig(tensor_parallel_size=8, data_parallel_size=1)
        profile = self._profile(2)
        device = self.context.device(profile.device_id)
        request = Request(0, 16, 1, block_size=16)
        request.scheduled_tokens = 16
        single = build_latency_backend(
            "analytical", device=device, model=model, parallel_config=parallel,
        )
        single.internal_token_tile_limit = 16
        single.estimate_step_latency([request])
        split = build_latency_backend(
            "analytical", device=device, model=model, parallel_config=parallel,
        )
        split.internal_token_tile_limit = 8
        baseline = split.estimate_step_latency([request])
        self.assertEqual(split.last_step["int4_weight_only_dequant_granularity"],
                         "internal_token_bin_finite_fragment")
        self.assertGreater(split.last_step["int4_weight_only_dequant_us"],
                           single.last_step["int4_weight_only_dequant_us"])
        packed_per = split.expert_packed_bytes_per_instance
        scale_per = split.expert_scale_bytes_per_instance
        fragment_per = math.ceil(packed_per * 4 / (2 << 20))
        active_total = 0
        repeated = False
        for layer in split._step_moe_union:
            first = set(split.expert_routing.synthetic_histogram_range(
                request.id, 0, 8, layer,
            ))
            second = set(split.expert_routing.synthetic_histogram_range(
                request.id, 8, 8, layer,
            ))
            repeated |= bool(first & second)
            active_total += len(first) + len(second)
            row = split.last_step["layer_phase_budget_us"][layer]
            self.assertEqual(row["ffn_expert_dequant_active_by_bin"],
                             (len(first), len(second)))
        self.assertTrue(repeated)
        self.assertAlmostEqual(
            split.last_step["int4_w4a16_packed_consumed_bytes"],
            active_total * packed_per, places=4,
        )
        self.assertAlmostEqual(
            split.last_step["int4_w4a16_scale_consumed_bytes"],
            active_total * scale_per, places=4,
        )
        self.assertAlmostEqual(
            split.last_step["int4_w4a16_unpack_flops"],
            active_total * packed_per * 4, places=4,
        )
        self.assertEqual(split.last_step["int4_w4a16_fragment_consumptions"],
                         active_total * fragment_per)
        self.assertAlmostEqual(
            split.last_step["int4_weight_only_dequant_us"],
            sum(sum(row["ffn_expert_dequant_us_by_bin"])
                for row in split.last_step["layer_phase_budget_us"]),
            places=7,
        )
        memory = MLAMoeMemorySystem(
            profile, model, device, tensor_parallel_size=8, tp_rank=0,
        )
        memory._max_token_tile = lambda: 8
        result = memory.process_step(
            [request], 0.0, baseline,
            lm_head_latency_s=split.last_step["lm_head_budget_us"] * 1e-6,
            expert_ids_by_layer=split.moe_expert_ids_by_layer,
            layer_phase_budget_us=split.last_step["layer_phase_budget_us"],
            step_overhead_budget_us=split.last_step["step_overhead_budget_us"],
        )
        self.assertEqual(result["int4_w4a16_dequant_fragment_consumptions"],
                         active_total * fragment_per)

    def test_b200_m7_uses_the_same_finite_int4_bin_contract(self):
        model = self.context.model("kimi-k2.7-code-int4")
        parallel = ParallelConfig(tensor_parallel_size=8, data_parallel_size=1)
        profile = MemorySystemProfile.from_file(PROFILES / B200_PROFILE[2])
        device = self.context.device(profile.device_id)
        self.assertEqual(device.analytical[
            "w4a16_dequant_workspace_bytes_per_stack"], 2 << 20)
        req = Request(0, 16, 1, block_size=16)
        req.scheduled_tokens = 16
        one = build_latency_backend("analytical", device=device,
                                    model=model, parallel_config=parallel)
        one.internal_token_tile_limit = 16
        one.estimate_step_latency([req])
        split = build_latency_backend("analytical", device=device,
                                      model=model, parallel_config=parallel)
        split.internal_token_tile_limit = 8
        baseline = split.estimate_step_latency([req])
        self.assertGreater(split.last_step["int4_weight_only_dequant_us"],
                           one.last_step["int4_weight_only_dequant_us"])
        self.assertEqual(split.last_step["int4_weight_only_dequant_granularity"],
                         "internal_token_bin_finite_fragment")
        self.assertEqual(len(split.last_step["layer_phase_budget_us"][1][
            "ffn_expert_dequant_us_by_bin"]), 2)
        active_total = sum(sum(row["ffn_expert_dequant_active_by_bin"])
                           for row in split.last_step["layer_phase_budget_us"])
        fragment_per = math.ceil(
            split.expert_packed_bytes_per_instance * 4 / (2 << 20)
        )
        self.assertEqual(split.last_step["int4_w4a16_fragment_consumptions"],
                         active_total * fragment_per)
        memory = MLAMoeMemorySystem(profile, model, device,
                                    tensor_parallel_size=8, tp_rank=0)
        memory._max_token_tile = lambda: 8
        result = memory.process_step(
            [req], 0.0, baseline,
            lm_head_latency_s=split.last_step["lm_head_budget_us"] * 1e-6,
            expert_ids_by_layer=split.moe_expert_ids_by_layer,
            layer_phase_budget_us=split.last_step["layer_phase_budget_us"],
            step_overhead_budget_us=split.last_step["step_overhead_budget_us"],
        )
        self.assertEqual(result["int4_w4a16_dequant_fragment_consumptions"],
                         active_total * fragment_per)

    def test_b200_m7_workspace_is_explicit_on_all_four_architectures(self):
        model = self.context.model("kimi-k2.7-code-int4")
        parallel = ParallelConfig(tensor_parallel_size=8, data_parallel_size=1)
        for arch in range(4):
            with self.subTest(architecture=arch):
                path = PROFILES / B200_PROFILE[arch]
                profile = (HBMResidentProfile.from_file(path) if arch == 0
                           else MemorySystemProfile.from_file(path))
                device = self.context.device(profile.device_id)
                cache = CacheConfig(16, device, model,
                                    parallel_config=parallel,
                                    prefix_cache_enabled=False)
                if arch == 0:
                    system = HBMResidentMemorySystem(profile, model, device, cache)
                    self.assertEqual(system.dequant_workspace_bytes, 2 << 20)
                    self.assertGreater(system.capacity_bytes - system.weight_bytes
                                       - system.fixed_workspace_bytes, 0)
                else:
                    system = MLAMoeMemorySystem(
                        profile, model, device,
                        tensor_parallel_size=8, tp_rank=0,
                    )
                    self.assertEqual(system.dequant_workspace_bytes_per_stack,
                                     2 << 20)
                    self.assertGreater(system._max_token_tile(), 0)
                    ledger = system.residency_ledger(0)
                    self.assertEqual(sum(row["rank_reserved_bytes_per_stack"]
                                         for row in ledger["rows"]
                                         if row["tensor_class"]
                                         == "weight_only_dequant_workspace"),
                                     profile.stacks * (2 << 20))

    def test_moe_ledgers_include_the_reserved_dequant_fragment(self):
        profile = self._profile(2)
        device = self.context.device(profile.device_id)
        for model_id, tp, cls in (
            ("deepseek-v4-flash-fp4", 4, SparseMoeMemorySystem),
            ("deepseek-v4.1-flash-fp4", 8, CEDEngramMemorySystem),
            ("kimi-k2.7-code-int4", 8, MLAMoeMemorySystem),
        ):
            with self.subTest(model=model_id):
                system = cls(profile, self.context.model(model_id), device,
                             tensor_parallel_size=tp, tp_rank=0)
                ledger = system.residency_ledger(0)
                rows = [row for row in ledger["rows"]
                        if row["tensor_class"] == "weight_only_dequant_workspace"]
                self.assertEqual(len(rows), profile.stacks)
                self.assertTrue(all(row["rank_reserved_bytes_per_stack"] == 2 << 20
                                    for row in rows))
                self.assertEqual(ledger["w4a16_dequant_workspace_bytes_per_stack"],
                                 2 << 20)

    def test_all_model_architecture_rank_residencies_fit_the_declared_tiers(self):
        for _, model_id, tp, dp in MODELS:
            model = self.context.model(model_id)
            parallel = ParallelConfig(tensor_parallel_size=tp,
                                      data_parallel_size=dp)
            for arch in range(4):
                with self.subTest(model=model_id, arch=arch):
                    profile = self._profile(arch)
                    device = self.context.device(profile.device_id)
                    cache = CacheConfig(16, device, model,
                                        parallel_config=parallel,
                                        prefix_cache_enabled=False)
                    self.assertGreater(cache.num_gpu_blocks, 0)
                    if arch == 0:
                        memory = HBMResidentMemorySystem(profile, model, device, cache)
                        self.assertGreater(memory.capacity_bytes - memory.weight_bytes
                                           - memory.fixed_workspace_bytes, 0)
                        self.assertEqual(memory.dequant_workspace_bytes,
                                         2 << 20 if model_id in {
                                             "deepseek-v4-flash-fp4",
                                             "deepseek-v4.1-flash-fp4",
                                             "kimi-k2.7-code-int4",
                                         } else 0)
                        continue
                    memory_class = (
                        CEDEngramMemorySystem if model.sparse_attention is not None
                        and model.sparse_attention.kv_source_layers else
                        SparseMoeMemorySystem if model.sparse_attention is not None else
                        MLAMoeMemorySystem if model.is_mla and model.is_moe
                        and model.module_dtype("routed_expert") == "int4_wo" else
                        DenseAttentionMemorySystem if not model.is_moe
                        and all(mixer == "full_attention" for mixer in model.layer_mixers) else
                        HybridMoeMemorySystem if model.is_hybrid else HbfSramMemorySystem
                    )
                    options = ({"tensor_parallel_size": tp, "tp_rank": 0}
                               if memory_class is not HbfSramMemorySystem else
                               {"tensor_parallel_size": tp})
                    memory = memory_class(profile, model, device, **options)
                    self.assertGreater(memory._max_token_tile(), 0)
                    if arch == 1:
                        self.assertEqual(memory.near_bytes_per_stack * profile.stacks,
                                         80 << 30)
                    self.assertEqual(memory.dequant_workspace_bytes_per_stack,
                                     2 << 20 if model_id in {
                                         "deepseek-v4-flash-fp4",
                                         "deepseek-v4.1-flash-fp4",
                                         "kimi-k2.7-code-int4",
                                     } else 0)

    def test_one_small_request_on_each_h100_architecture(self):
        for model_number, arch, model_id in (
            (5, 2, "deepseek-v4-flash-fp4"),
            (6, 1, "deepseek-v4.1-flash-fp4"),
            (7, 0, "kimi-k2.7-code-int4"),
            (8, 3, "llama-3.1-405b-fp8"),
        ):
            with self.subTest(model=model_number, architecture=arch):
                reset_g_time()
                env = simpy.Environment()
                cluster_file = next(CLUSTERS.glob(
                    f"m{model_number}_a{arch}_h100_*.json"
                ))
                cluster = ClusterConfig.from_file(cluster_file)
                psla = PSLAConfig.from_file(
                    ROOT / "data/psla/hbf_arch_v1" / f"{model_id}.json"
                )
                engine = LLMEngine(
                    env=env, block_size=16, batching="paged-attn",
                    kv_transfer_config=cluster.effective_kv_transfer(),
                    psla_config=psla, cluster_config=cluster,
                    hardware=self.context,
                    parallel_config=cluster.parallel_config,
                    prefill_worker_pool_type="round_robin",
                    decode_worker_pool_type="round_robin",
                    max_parallem_sum=256, latency_backend_type="analytical",
                    prefix_cache_enabled=False,
                    dp_affinity_policy="stable_hash",
                    memory_system_profile_path=str(PROFILES / H100_PROFILE[arch]),
                )
                request = Request(0, 16, 2, block_size=16,
                                  arrival_timestamp=0.0)
                request.hash_ids = ["h100-smoke"]
                env.process(LLMSource(env, engine, [request], qps=4,
                                      distribution="uniform"))
                env.run()
                engine.raise_if_failed()
                self.assertTrue(request.is_done)
                self.assertEqual(request.generation_idx, 2)
                self.assertEqual(
                    sum(worker.memory_system.stats["steps"] > 0
                        for worker in engine.workers),
                    cluster.parallel_config.tensor_parallel_size,
                )
                if model_number in (5, 6):
                    step = engine.workers[0].latency_backend.last_step
                    self.assertEqual(step["routed_expert_execution_dtype"],
                                     "nvfp4_wo")
                    self.assertGreater(step["fp4_w4a16_dequant_us"], 0)
                if model_number == 7:
                    self.assertGreater(engine.workers[0].latency_backend.last_step[
                        "int4_weight_only_dequant_us"], 0)


if __name__ == "__main__":
    unittest.main()
