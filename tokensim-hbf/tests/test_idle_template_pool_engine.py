"""One engine shares HBF idle templates while SSD keeps its detailed path."""

from __future__ import annotations

import unittest
from pathlib import Path

import simpy

from TokenSim.config.cluster_config import ClusterConfig
from TokenSim.config.psla_config import PSLAConfig
from TokenSim.hardware import HardwareContext
from TokenSim.llm.llm_engine import LLMEngine
from TokenSim.llm.llm_request import Request


ROOT = Path(__file__).resolve().parents[1]


class IdleTemplatePoolEngineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.context = HardwareContext.load(ROOT / "data")

    def _engine(self, model_id: str, cluster_name: str, profile_name: str):
        cluster = ClusterConfig.from_file(
            ROOT / "data/clusters/hbf_arch_v1" / cluster_name
        )
        psla = PSLAConfig.from_file(
            ROOT / "data/psla/hbf_arch_v1" / f"{model_id}.json"
        )
        return LLMEngine(
            env=simpy.Environment(), block_size=16, batching="paged-attn",
            kv_transfer_config=cluster.effective_kv_transfer(),
            psla_config=psla, cluster_config=cluster,
            hardware=self.context, parallel_config=cluster.parallel_config,
            prefill_worker_pool_type="round_robin",
            decode_worker_pool_type="round_robin",
            max_parallem_sum=256, latency_backend_type="analytical",
            prefix_cache_enabled=False, dp_affinity_policy="stable_hash",
            memory_system_profile_path=str(
                ROOT / "data/memory_systems/hbf_arch_v1" / profile_name
            ),
        )

    def test_hbf_peers_share_one_bounded_pool_and_a1_ssd_stays_disabled(self):
        hbf = self._engine(
            "deepseek-v4.1-flash-fp4", "m6_a2_b200_tp8.json",
            "a2_b200_hbf_sram_v1.json",
        )
        pool = hbf.idle_wave_template_pool
        self.assertIsNotNone(pool)
        self.assertEqual(pool.max_bytes, 32 << 20)
        fabrics = [worker.memory_system.fabric for worker in hbf.workers]
        self.assertEqual(len(fabrics), 8)
        self.assertTrue(all(fabric._shared_idle_template_pool is pool
                            for fabric in fabrics))
        self.assertEqual(len({fabric._shared_idle_structure_id
                              for fabric in fabrics}), 1)
        self.assertEqual(pool.used_bytes, 0)

        ssd = self._engine(
            "llama-3.1-405b-fp8", "m8_a1_b200_tp8.json",
            "a1_b200_hbm_cm7v_ssd_v1.json",
        )
        self.assertIsNone(ssd.idle_wave_template_pool)
        self.assertTrue(all(
            not worker.memory_system.fabric.enable_idle_templates
            and worker.memory_system.fabric._shared_idle_template_pool is None
            for worker in ssd.workers
        ))

    def test_m6_cold_and_warm_rank_science_matches_local_templates(self):
        def make_engine(shared: bool):
            engine = self._engine(
                "deepseek-v4.1-flash-fp4", "m6_a2_b200_tp8.json",
                "a2_b200_hbf_sram_v1.json",
            )
            if not shared:
                for worker in engine.workers:
                    fabric = worker.memory_system.fabric
                    fabric._shared_idle_template_pool = None
                    fabric._shared_idle_structure_id = None
                engine.idle_wave_template_pool = None
            return engine

        def run(engine):
            worker = engine.workers[0]
            req = Request(0, 8, 2, block_size=16)
            now = 0.0
            rows = []
            for step in range(2):
                req.scheduled_tokens = 8 if step == 0 else 1
                if step:
                    req.num_computed_tokens = 8
                    req.generation_idx = 1
                engine.env._now = now
                latency = worker.dynamic_batch([req])
                now += latency
                peers = engine.memory_peers(worker)
                snapshots = []
                for peer in peers:
                    snapshot = peer.memory_system.snapshot()
                    for key in ("resource_wave_template_hits",
                                "resource_wave_template_misses",
                                "resource_wave_busy_fallbacks"):
                        snapshot.pop(key, None)
                    snapshots.append(snapshot)
                rows.append({
                    "latency": latency,
                    "resources": [peer._pending_resource_events for peer in peers],
                    "snapshots": snapshots,
                })
            return rows, sum(peer.memory_system.fabric.template_hit_count
                             for peer in engine.memory_peers(worker))

        def compare(left, right):
            self.assertIs(type(left), type(right))
            if isinstance(left, dict):
                self.assertEqual(set(left), set(right))
                for key in left:
                    compare(left[key], right[key])
            elif isinstance(left, list):
                self.assertEqual(len(left), len(right))
                for one, two in zip(left, right):
                    compare(one, two)
            elif isinstance(left, float):
                self.assertLessEqual(abs(left - right), 1e-12)
            else:
                self.assertEqual(left, right)

        local_rows, local_hits = run(make_engine(False))
        shared_rows, shared_hits = run(make_engine(True))
        compare(local_rows, shared_rows)
        self.assertGreater(shared_hits, local_hits)


if __name__ == "__main__":
    unittest.main()
