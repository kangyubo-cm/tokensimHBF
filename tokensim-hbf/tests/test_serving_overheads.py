"""Serving-runtime overheads: admission delay, asynchronous-scheduling lag, output delay."""

from __future__ import annotations

import unittest

import simpy

from TokenSim.config.config import ClusterConfig, WorkerGroupConfig
from TokenSim.config.psla_config import MetricData, PSLAConfig
from TokenSim.config.serving import ServingOverheads
from TokenSim.errors import ConfigurationError
from TokenSim.llm.llm_engine import LLMEngine, Task
from TokenSim.llm.llm_request import Request, reset_g_time
from tests.hardware_fixtures import test_device, test_hardware, test_model
from util.request import LLMSource

BLOCK = 16


def _simulate(serving: ServingOverheads) -> list[Request]:
    reset_g_time()
    env = simpy.Environment()
    device = test_device("TestGPU", memory_gib=2.0)
    model = test_model("TestModel", hidden_size=64, intermediate_size=128, num_layers=2, num_attention_heads=4)
    cluster = ClusterConfig(
        num_workers=1,
        networks={"net1": "ethernet-test"},
        worker_groups=[WorkerGroupConfig(role="hybrid", hardware="TestGPU", num_workers=1, network="net1")],
    )
    psla = PSLAConfig(
        name="serving", model="TestModel", distribution="uniform", prefill_mean_len=64, prefill_range_len=0,
        decode_mean_len=8, decode_range_len=0, decode_len_distribution="uniform",
        first_token_latency=MetricData(0, 0, 0), decode_token_latency=MetricData(0, 0, 0), qps=1,
    )
    engine = LLMEngine(
        env=env, block_size=BLOCK, batching="paged-attn", kv_transfer_config=cluster.effective_kv_transfer(),
        psla_config=psla, cluster_config=cluster, hardware=test_hardware(device, models=[model]),
        prefill_worker_pool_type="round_robin", decode_worker_pool_type="round_robin", max_parallem_sum=64,
        max_occupy_ratio=1, latency_backend_type="analytical",
    )
    engine.serving = serving
    # The second request arrives while the first one is decoding.
    requests = [
        Request(0, 64, 40, block_size=BLOCK, arrival_timestamp=0.0),
        Request(1, 64, 8, block_size=BLOCK, arrival_timestamp=0.0005),
    ]
    env.process(LLMSource(env, engine, requests, qps=1, distribution="uniform"))

    def stop_when_done():
        while env.now < 60:
            if all(req.is_done for req in requests):
                engine.send_task(engine, Task.STOP)
                yield env.timeout(1e-6)
                return
            yield env.timeout(1e-5)
        raise AssertionError("requests did not finish")

    env.run(until=env.process(stop_when_done()))
    engine.raise_if_failed()
    return requests


def _tpot(req: Request) -> float:
    return req.decode_time_sum / (req.generation_idx - 1)


class ServingOverheadsTest(unittest.TestCase):
    def test_defaults_are_zero(self):
        self.assertEqual(set(ServingOverheads().to_dict().values()), {0, 0.0})
        with self.assertRaises(ConfigurationError):
            ServingOverheads(admission_lag_steps=-1)

    def test_output_delay_moves_ttft_and_e2e_not_tpot(self):
        base = _simulate(ServingOverheads())
        delayed = _simulate(ServingOverheads(output_delay_s=0.02))
        for a, b in zip(base, delayed):
            self.assertAlmostEqual(b.prefill_latency - a.prefill_latency, 0.02, places=9)
            self.assertAlmostEqual(b.total_time - a.total_time, 0.02, places=9)
            self.assertAlmostEqual(_tpot(b), _tpot(a), places=12)

    def test_admission_delay_shifts_the_first_token(self):
        base = _simulate(ServingOverheads())
        delayed = _simulate(ServingOverheads(admission_delay_s=0.01))
        self.assertGreaterEqual(delayed[0].prefill_latency, base[0].prefill_latency + 0.01 - 1e-12)

    def test_async_scheduling_lag_costs_a_busy_arrival_one_step(self):
        base = _simulate(ServingOverheads())
        lagged = _simulate(ServingOverheads(admission_lag_steps=1))
        # The first request arrives at an idle engine: no lag.
        self.assertAlmostEqual(lagged[0].prefill_latency, base[0].prefill_latency, places=12)
        # The second one arrives while the engine is busy and waits one more step.
        self.assertGreater(lagged[1].prefill_latency, base[1].prefill_latency)


class CudaGraphPaddingAndEnergyTest(unittest.TestCase):
    def setUp(self):
        from pathlib import Path

        from TokenSim.hardware import HardwareContext

        self.ctx = HardwareContext.load(Path(__file__).resolve().parents[1] / "data")
        self.model = self.ctx.model("qwen3-8b")

    def _backend(self, device, **kwargs):
        from TokenSim.latency import build_latency_backend

        return build_latency_backend("analytical", device=device, model=self.model, **kwargs)

    def test_padding_rounds_up_to_captured_sizes(self):
        from TokenSim.latency.operator_table import VLLM_CUDA_GRAPH_SIZES
        from tests.test_architecture_boundaries import _LatencyRequest

        device = self.ctx.device("rtx_a6000")
        padded = self._backend(device, cuda_graph_sizes=VLLM_CUDA_GRAPH_SIZES)
        plain = self._backend(device)
        self.assertEqual(padded._padded_tokens(25), 32)
        self.assertEqual(padded._padded_tokens(513), 513)
        self.assertEqual(plain._padded_tokens(25), 25)
        batch = [_LatencyRequest(prefill_len=512, generation_idx=3, is_prefill=False) for _ in range(25)]
        self.assertGreaterEqual(padded.estimate_step_latency(batch), plain.estimate_step_latency(batch))

    def test_power_model_interpolates_between_idle_and_active(self):
        from tests.test_architecture_boundaries import _LatencyRequest

        capped = self.ctx.device("rtx_a6000", {"power": {"tdp_w": 300, "idle_w": 100, "active_w": 290}})
        self.assertEqual(capped.step_power_w(0.01), 290)
        linear = self.ctx.device(
            "rtx_a6000", {"power": {"tdp_w": 300, "idle_w": 100, "active_w": 300, "saturation_utilization": 0.5}}
        )
        self.assertAlmostEqual(linear.step_power_w(0.25), 200.0)
        self.assertEqual(linear.step_power_w(0.9), 300.0)
        backend = self._backend(capped)
        latency = backend.estimate_step_latency([_LatencyRequest(prefill_len=256, generation_idx=0, is_prefill=True)])
        self.assertAlmostEqual(backend.last_step["energy_j"], 290 * latency)
        self.assertIsNone(self._backend(self.ctx.device("rtx_a6000")).stats.energy_joules or None)


if __name__ == "__main__":
    unittest.main()
