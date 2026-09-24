"""Campaign stream and dispatch contracts exercised through the real scheduler."""

from __future__ import annotations

import json
import unittest
from dataclasses import replace
from types import SimpleNamespace

import simpy

from TokenSim.config.cache_config import CacheConfig
from TokenSim.config.config import ClusterConfig, WorkerGroupConfig
from TokenSim.config.layers import LINEAR, LinearAttentionSpec
from TokenSim.config.psla_config import MetricData, PSLAConfig
from TokenSim.errors import ConfigurationError
from TokenSim.llm.llm_engine import LLMEngine
from TokenSim.llm.llm_request import Request, reset_g_time
from TokenSim.placement.policies import DataParallelWorkerPool, RoundRobinWorkerPool
from tests.hardware_fixtures import test_device, test_hardware, test_model
from util.request import LLMSource


class CampaignCoreHooksTest(unittest.TestCase):
    def test_events_stream_without_retaining_steps(self):
        reset_g_time()
        env = simpy.Environment()
        device = test_device("CampaignGPU", memory_gib=2)
        model = test_model("CampaignModel", hidden_size=64, intermediate_size=128, num_layers=2,
                           num_attention_heads=4)
        cluster = ClusterConfig(
            num_workers=1, networks={"net1": "ethernet-test"},
            worker_groups=[WorkerGroupConfig(role="hybrid", hardware="CampaignGPU", num_workers=1,
                                             network="net1")],
        )
        psla = PSLAConfig(
            name="campaign", model="CampaignModel", distribution="uniform",
            prefill_mean_len=32, prefill_range_len=0, decode_mean_len=2,
            decode_range_len=0, decode_len_distribution="uniform",
            first_token_latency=MetricData(0, 0, 0),
            decode_token_latency=MetricData(0, 0, 0), qps=1,
        )
        engine = LLMEngine(
            env=env, block_size=16, batching="paged-attn",
            kv_transfer_config=cluster.effective_kv_transfer(),
            psla_config=psla, cluster_config=cluster,
            hardware=test_hardware(device, models=[model]),
            prefill_worker_pool_type="round_robin", decode_worker_pool_type="round_robin",
            max_parallem_sum=4, latency_backend_type="analytical",
            prefix_cache_enabled=False,
        )
        events: list[dict] = []
        engine.set_campaign_event_sink(events.append)
        requests = [
            Request(0, 32, 1, block_size=16, arrival_timestamp=0.0),
            Request(1, 32, 3, block_size=16, arrival_timestamp=0.001),
        ]
        env.process(LLMSource(env, engine, requests, qps=1, distribution="uniform"))
        env.run()
        engine.raise_if_failed()

        self.assertTrue(all(req.is_done for req in requests))
        self.assertFalse(engine.workers[0].step_log)
        self.assertEqual([e["sequence"] for e in events], list(range(1, len(events) + 1)))
        self.assertEqual([e["event_type"] for e in events].count("request_arrival"), 2)
        self.assertEqual([e["event_type"] for e in events].count("request_final"), 2)
        self.assertGreater([e["event_type"] for e in events].count("step"), 0)
        finals = {e["payload"]["id"]: e["payload"] for e in events if e["event_type"] == "request_final"}
        self.assertEqual(finals[0]["produced_output_tokens"], 1)
        self.assertIsNone(finals[0]["tpot_s"])
        self.assertEqual(finals[1]["produced_output_tokens"], 3)
        self.assertGreater(finals[1]["completion_s"], finals[1]["first_token_s"])
        self.assertFalse(engine.workers[0].cache_config.prefix_caching)
        json.dumps(events)

    def test_stable_dp_affinity_uses_session_root(self):
        workers = [SimpleNamespace(id=i, dp_rank=i) for i in range(4)]
        pool = DataParallelWorkerPool(workers, RoundRobinWorkerPool, affinity_policy="stable_hash")
        a = Request(1, 16, 1, block_size=16, chat_id="turn-a", session_root_id="same-root")
        b = Request(2, 16, 1, block_size=16, chat_id="turn-b", session_root_id="same-root")
        self.assertEqual(pool.select_prefill_worker(a).dp_rank, pool.select_prefill_worker(b).dp_rank)
        self.assertEqual(a.dp_rank, b.dp_rank)
        fresh = DataParallelWorkerPool(workers, RoundRobinWorkerPool, affinity_policy="stable_hash")
        c = Request(3, 16, 1, block_size=16, session_root_id="same-root")
        self.assertEqual(fresh.select_prefill_worker(c).dp_rank, a.dp_rank)

    def test_explicit_prefix_on_rejects_linear_state_without_snapshots(self):
        base = test_model("GDN", hidden_size=64, intermediate_size=128, num_layers=2,
                          num_attention_heads=4)
        linear = replace(
            base, layer_types=(LINEAR, LINEAR),
            linear_attention=LinearAttentionSpec(kind="gdn", num_k_heads=2, head_k_dim=16,
                                                 num_v_heads=2, head_v_dim=16),
        )
        device = test_device("CacheGPU", memory_gib=2)
        self.assertFalse(CacheConfig(16, device, base, prefix_cache_enabled=False).prefix_caching)
        with self.assertRaisesRegex(ConfigurationError, "state snapshots"):
            CacheConfig(16, device, linear, prefix_cache_enabled=True)


if __name__ == "__main__":
    unittest.main()
