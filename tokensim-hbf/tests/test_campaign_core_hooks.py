"""Campaign stream and dispatch contracts exercised through the real scheduler."""

from __future__ import annotations

import argparse
import json
import math
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import simpy

from TokenSim.config.cache_config import CacheConfig
from TokenSim.config.config import ClusterConfig, WorkerGroupConfig
from TokenSim.config.layers import LINEAR, LinearAttentionSpec
from TokenSim.config.parallel_config import ParallelConfig
from TokenSim.config.psla_config import MetricData, PSLAConfig
from TokenSim.config.serving import ServingOverheads
from TokenSim.errors import ConfigurationError
from TokenSim.llm.llm_engine import LLMEngine
from TokenSim.llm.llm_request import Request, reset_g_time
from TokenSim.placement.policies import DataParallelWorkerPool, RoundRobinWorkerPool
from TokenSim.workload.loaders import load_workload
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
            num_workers=2, networks={"net1": "ethernet-test"},
            worker_groups=[WorkerGroupConfig(role="hybrid", hardware="CampaignGPU", num_workers=2,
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
            parallel_config=ParallelConfig(data_parallel_size=2),
            hardware=test_hardware(device, models=[model]),
            prefill_worker_pool_type="round_robin", decode_worker_pool_type="round_robin",
            max_parallem_sum=4, latency_backend_type="analytical",
            prefix_cache_enabled=False,
            dp_affinity_policy="stable_hash",
        )
        events: list[dict] = []
        engine.set_campaign_event_sink(events.append)
        engine.serving = ServingOverheads(output_delay_s=0.02,
                                          output_delay_per_running_s=0.001)
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "two_turns.jsonl"
            rows = [
                {"request_id": 0, "timestamp": 0.0, "source_timestamp": 0.0,
                 "input_length": 32, "output_length": 1, "chat_id": "turn-a",
                 "parent_chat_id": -1, "session_root_id": 0},
                {"request_id": 1, "timestamp": 0.001, "source_timestamp": 0.0005,
                 "input_length": 32, "output_length": 3, "chat_id": "turn-b",
                 "parent_chat_id": "turn-a", "session_root_id": 0},
            ]
            path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
            args = argparse.Namespace(
                workload_type="qwen_jsonl", dataset_path=str(path), request_count=2,
                dataset_skip_count=0, random_seed=0,
                trace_timestamp_scale=None, trace_target_qps=None,
            )
            requests = load_workload(args, psla).to_requests(block_size=16)
        env.process(LLMSource(env, engine, requests, qps=1, distribution="uniform"))
        env.run()
        engine.raise_if_failed()

        self.assertTrue(all(req.is_done for req in requests))
        self.assertTrue(all(not worker.step_log for worker in engine.workers))
        self.assertEqual([e["sequence"] for e in events], list(range(1, len(events) + 1)))
        self.assertEqual([e["event_type"] for e in events].count("request_arrival"), 2)
        self.assertEqual([e["event_type"] for e in events].count("request_final"), 2)
        self.assertGreater([e["event_type"] for e in events].count("step"), 0)
        step_rows = [e["payload"] for e in events if e["event_type"] == "step"]
        self.assertTrue(all(row["output_count_authoritative"] for row in step_rows))
        self.assertEqual(sum(row["produced_output_tokens"] for row in step_rows), 4)
        visible = [item["time_s"] for row in step_rows
                   for item in row["visible_output_time_counts"] for _ in range(item["count"])]
        self.assertEqual(len(visible), 4)
        finals = {e["payload"]["id"]: e["payload"] for e in events if e["event_type"] == "request_final"}
        self.assertEqual(finals[0]["produced_output_tokens"], 1)
        self.assertIsNone(finals[0]["tpot_s"])
        self.assertEqual(finals[1]["produced_output_tokens"], 3)
        self.assertEqual(finals[1]["source_arrival_s"], 0.0005)
        self.assertGreater(finals[1]["completion_s"], finals[1]["first_token_s"])
        for record in finals.values():
            self.assertTrue(any(math.isclose(at, record["first_token_s"], abs_tol=1e-12)
                                for at in visible))
            self.assertTrue(any(math.isclose(at, record["completion_s"], abs_tol=1e-12)
                                for at in visible))
        self.assertEqual(finals[0]["assigned_replica_id"], finals[1]["assigned_replica_id"])
        self.assertEqual([req.session_root_id for req in requests], ["0", "0"])
        arrivals = {e["payload"]["id"]: e["payload"] for e in events if e["event_type"] == "request_arrival"}
        self.assertEqual(arrivals[1]["arrival_s"], 0.001)
        self.assertEqual(arrivals[1]["source_arrival_s"], 0.0005)
        self.assertEqual(arrivals[1]["session_root_id"], "0")
        self.assertTrue(all(not worker.cache_config.prefix_caching for worker in engine.workers))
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
        zero_root_a = Request(4, 16, 1, block_size=16, chat_id="first", session_root_id=0)
        zero_root_b = Request(5, 16, 1, block_size=16, chat_id="second", session_root_id=0)
        self.assertEqual(pool.select_prefill_worker(zero_root_a).dp_rank,
                         pool.select_prefill_worker(zero_root_b).dp_rank)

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

    def test_effective_context_limit_checks_full_output(self):
        engine = object.__new__(LLMEngine)
        engine.effective_max_context_tokens = 32
        with self.assertRaisesRegex(ConfigurationError, "total_tokens=33"):
            engine.validate_request_capacity([Request(0, 16, 17, block_size=16)])

    def test_first_worker_failure_stops_future_arrivals(self):
        reset_g_time()
        env = simpy.Environment()
        device = test_device("FailFastGPU", memory_gib=2)
        model = test_model("FailFastModel", hidden_size=64, intermediate_size=128,
                           num_layers=2, num_attention_heads=4)
        cluster = ClusterConfig(
            num_workers=1, networks={"net1": "ethernet-test"},
            worker_groups=[WorkerGroupConfig(role="hybrid", hardware="FailFastGPU",
                                             num_workers=1, network="net1")],
        )
        psla = PSLAConfig(
            name="fail-fast", model="FailFastModel", distribution="uniform",
            prefill_mean_len=16, prefill_range_len=0, decode_mean_len=1,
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
        )
        def fail(_requests):
            raise ConfigurationError("first physical failure")
        engine.workers[0].dynamic_batch = fail
        requests = [Request(0, 16, 1, block_size=16, arrival_timestamp=0.0),
                    Request(1, 16, 1, block_size=16, arrival_timestamp=1.0)]
        env.process(LLMSource(env, engine, requests, qps=1, distribution="uniform"))
        with self.assertRaisesRegex(ConfigurationError, "first physical failure"):
            env.run()
        self.assertEqual(engine.failure[0], 0)
        self.assertIsInstance(engine.failure[1], ConfigurationError)
        self.assertIsNone(requests[1].arrival_at)


if __name__ == "__main__":
    unittest.main()
