"""Pure GDN2 structure, exact loaded weights and zero historical KV."""

from __future__ import annotations

import unittest
from dataclasses import replace
from pathlib import Path

import simpy

from TokenSim.block.block_manager import BlockManager
from TokenSim.config.cache_config import CacheConfig
from TokenSim.config.config import ClusterConfig, WorkerGroupConfig
from TokenSim.config.layers import SLIDING
from TokenSim.config.psla_config import PSLAConfig
from TokenSim.errors import ConfigurationError
from TokenSim.hardware import HardwareContext
from TokenSim.hardware.device import SourcedValue
from TokenSim.llm.llm_engine import LLMEngine
from TokenSim.llm.llm_request import Request, reset_g_time
from TokenSim.llm.llm_scheduler import LLMPagedAttnScheduler
from TokenSim.operator_data.workload import linear_attention_work
from TokenSim.operator_data.analytical.gpu import GPURooflineModel
from tests.hardware_fixtures import test_device, test_hardware, test_model
from util.request import LLMSource


ROOT = Path(__file__).resolve().parents[1]


class GDN2PathTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ctx = HardwareContext.load(ROOT / "data")
        cls.model = cls.ctx.model("gdn2-1.3b-pure")

    def test_full_weight_and_state_ledger(self):
        model = self.model
        self.assertEqual(model.mixer_counts()["linear_attention"], 18)
        self.assertEqual(model.kv_cache_bytes_per_token(), 0)
        self.assertEqual(model.total_params(), 1_450_096_416)
        self.assertEqual(sum(c.parameters for c in model.weight_components[:2]), 1_302_638_112)
        self.assertEqual(model.linear_attention.num_v_heads, 16)
        self.assertEqual(model.linear_state_bytes_per_request(), 19_537_920)
        cache = CacheConfig(16, self.ctx.device("b200_sxm"), model, prefix_cache_enabled=False)
        self.assertEqual(cache.model_param_size_unsharded, 2_900_267_136)
        self.assertEqual(cache.size_per_token, 0)
        self.assertFalse(cache.prefix_caching)
        with self.assertRaisesRegex(ConfigurationError, "explicit TP partition mapping"):
            self.model.weight_components[2].rank_stored_bytes(2, 1)

    def test_state_has_distinct_tier_and_legacy_placement_stays_stable(self):
        base = self.ctx.device("b200_sxm")
        hbf = {"hbf": {"kind": "hbf", "capacity_bytes": 8 * (1 << 30),
                       "bandwidth_bytes_per_s": 1.0e12}}
        legacy = self.ctx.device("b200_sxm", {"memory_tiers": hbf,
                                               "placement": {"kv_cache": "hbf"}})
        self.assertEqual(legacy.tier_for("linear_state"), "hbf")
        self.assertNotIn("linear_state", legacy.to_dict()["placement"])
        separate = self.ctx.device("b200_sxm", {"memory_tiers": hbf,
                                                 "placement": {"kv_cache": "primary",
                                                               "linear_state": "hbf"}})
        self.assertEqual(separate.tier_for("kv_cache"), "primary")
        self.assertEqual(separate.tier_for("linear_state"), "hbf")
        self.assertEqual(separate.class_bandwidths()["linear_state"], 1.0e12)
        self.assertEqual(base.tier_for("linear_state"), "primary")

    def test_recurrent_traffic_is_not_kv_traffic(self):
        args = ("generation", 2, 1, "gdn2", 16, 128, 16, 128, 64, 6144, 4, "fp32", "bf16")
        gdn2 = linear_attention_work(*args)
        gdn = linear_attention_work(*args[:3], "gdn", *args[4:])
        self.assertEqual(gdn2.kv_bytes, 0)
        self.assertGreater(gdn2.state_bytes, 0)
        self.assertGreater(gdn2.flops, gdn.flops)
        self.assertGreater(gdn2.activation_bytes, gdn.activation_bytes)
        key = {
            "kind": "gdn2", "phase": "generation", "batch_size": 2,
            "num_k_heads": 16, "head_k_dim": 128,
            "num_v_heads": 16, "head_v_dim": 128,
            "chunk_size": 64, "conv_channels": 6144, "conv_kernel": 4,
            "state_dtype": "fp32", "act_dtype": "bf16",
        }
        analytical = GPURooflineModel()
        device = self.ctx.device("b200_sxm")
        decode = analytical.estimate("linear_attention", key, device)
        prefill = analytical.estimate("linear_attention", {
            **key, "phase": "context", "input_seq_len": 64,
        }, device)
        self.assertEqual(decode.details["core_compute_pipe"], "fp32")
        self.assertEqual(prefill.details["core_compute_pipe"], "bf16")

    def test_zero_kv_allocator_charges_state_without_physical_kv_blocks(self):
        manager = BlockManager(
            block_size=16, num_gpu_blocks=100, num_cpu_blocks=10,
            request_state_blocks=lambda _req: 10,
            prefix_caching=False, zero_token_kv=True,
        )
        req = Request(0, 64, 3, block_size=16)
        self.assertTrue(manager.can_allocate(req))
        manager.allocate(req)
        self.assertEqual(manager.get_gpu_status()[1], 10)
        self.assertEqual(manager.get_num_blocks(req), 0)
        self.assertEqual(req.num_physical_token_blocks, 0)
        manager.append_tokens(req, 64)
        manager.append_slot(req)
        self.assertEqual(manager.get_num_blocks(req), 0)
        manager.free(req)
        self.assertEqual(manager.get_gpu_status()[1], 0)

    def test_pure_sliding_window_keeps_kv_block_path(self):
        base = test_model("PureSWA", hidden_size=64, intermediate_size=128,
                          num_layers=2, num_attention_heads=4)
        sliding = replace(base, sliding_window=32, layer_types=(SLIDING, SLIDING))
        cache = CacheConfig(16, test_device("SWADevice", memory_gib=2), sliding)
        self.assertEqual(cache.size_per_token, 0)
        self.assertEqual(cache.sliding_layers_per_rank, 2)
        scheduler = LLMPagedAttnScheduler(0, cache, max_parallem_sum=4)
        self.assertFalse(scheduler.block_manager.zero_token_kv)
        self.assertTrue(scheduler.block_manager.kv_cache_manager.enabled)
        req = Request(0, 32, 2, block_size=16)
        self.assertTrue(scheduler.block_manager.can_allocate(req))
        scheduler.block_manager.allocate(req)
        self.assertGreater(scheduler.block_manager.get_num_blocks(req), 0)
        scheduler.block_manager.free(req)

    def test_short_end_to_end_step_keeps_kv_zero(self):
        reset_g_time()
        env = simpy.Environment()
        base_device = test_device("GDN2GPU", memory_gib=8)
        device = replace(base_device, peak_compute={
            **base_device.peak_compute,
            "fp32": SourcedValue(10e12, "test-fixture-fp32", "D"),
        })
        cluster = ClusterConfig(
            num_workers=1, networks={"net1": "ethernet-test"},
            worker_groups=[WorkerGroupConfig(role="hybrid", hardware="GDN2GPU", num_workers=1,
                                             network="net1")],
        )
        engine = LLMEngine(
            env=env, block_size=16, batching="paged-attn",
            kv_transfer_config=cluster.effective_kv_transfer(),
            psla_config=PSLAConfig.from_file(ROOT / "data" / "psla" / "hbf_arch_v1" / "gdn2-1.3b-pure.json"),
            cluster_config=cluster, hardware=test_hardware(device, models=[self.model]),
            prefill_worker_pool_type="round_robin", decode_worker_pool_type="round_robin",
            max_parallem_sum=4, latency_backend_type="analytical", prefix_cache_enabled=False,
        )
        events: list[dict] = []
        engine.set_campaign_event_sink(events.append)
        req = Request(0, 32, 2, block_size=16, arrival_timestamp=0.0)
        env.process(LLMSource(env, engine, [req], qps=1, distribution="uniform"))
        env.run()
        engine.raise_if_failed()
        self.assertTrue(req.is_done)
        steps = [e["payload"] for e in events if e["event_type"] == "step"]
        self.assertTrue(steps)
        self.assertTrue(all(step.get("kv_bytes", 0) == 0 for step in steps))
        self.assertTrue(any(step.get("state_bytes", 0) > 0 for step in steps))
        self.assertEqual(engine.workers[0].scheduler.block_manager.get_gpu_status()[1], 0)


if __name__ == "__main__":
    unittest.main()
