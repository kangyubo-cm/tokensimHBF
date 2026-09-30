"""H100 fixed-q4 off/on profiles and per-rank ledgers are pairable."""

from __future__ import annotations

import hashlib
import json
import sys
import unittest
from pathlib import Path

import simpy

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "tokensim-hbf"))

from TokenSim.config.cluster_config import ClusterConfig
from TokenSim.config.psla_config import PSLAConfig
from TokenSim.hardware import HardwareContext
from TokenSim.llm.llm_engine import LLMEngine
from TokenSim.llm.llm_request import Request, reset_g_time
from util.request import LLMSource

from research.hbf_campaign.generate_h100_pair_ledgers import (
    DATA, MODELS, OFF_DIR, ON_DIR, ON_PROFILE, OFF_PROFILE,
)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class H100PairAssetsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.context = HardwareContext.load(DATA)

    def test_h100_arch_catalog_and_s2_binding_paths_are_exact(self):
        catalog_file = REPO / "research/hbf_campaign/profiles/h100_architectures_v1.json"
        binding_file = REPO / "research/hbf_campaign/profiles/h100_core_pair_bindings_v1.json"
        catalog = json.loads(catalog_file.read_text())
        bindings = json.loads(binding_file.read_text())
        self.assertEqual(catalog["device_count"], 8)
        self.assertEqual(catalog["architectures"]["A0"]
                         ["hbm_capacity_bytes_per_gpu"], 80 << 30)
        self.assertEqual(catalog["architectures"]["A1"]
                         ["hbm_near_cache_extra_catalog_reserve_bytes"], 0)
        self.assertEqual(catalog["architectures"]["A2"]
                         ["shared_gpu_entry_Bps_per_direction"], 3_350_000_000_000)
        self.assertEqual(catalog["architectures"]["A3"]
                         ["hbm_array_shared_read_write_Bps_per_gpu"],
                         3_350_000_000_000)
        self.assertEqual((len(bindings["models"]), len(bindings["architectures"]),
                          len(bindings["pairs"])), (8, 4, 32))
        self.assertEqual(bindings["fixed_node_qps"], 4)
        self.assertEqual(bindings["architecture_catalog_sha256"], digest(catalog_file))
        self.assertEqual(bindings["fabric_profile_sha256"], digest(
            REPO / bindings["fabric_profile_file"
            ]))
        for model in bindings["models"].values():
            self.assertEqual(model["model_profile_sha256"], digest(
                REPO / model["model_profile_file"]
            ))
            self.assertEqual(model["psla_sha256"], digest(
                REPO / model["psla_file"]
            ))
        for arch in bindings["architectures"].values():
            for label in ("device", "prefix_off_memory_profile",
                          "prefix_on_memory_profile"):
                self.assertEqual(arch[f"{label}_sha256"], digest(
                    REPO / arch[f"{label}_file"]
                ))
        for pair in bindings["pairs"].values():
            for label in ("cluster", "prefix_off_ledger", "prefix_on_overlay"):
                self.assertEqual(pair[f"{label}_sha256"], digest(
                    REPO / pair[f"{label}_file"]
                ))

    def test_all_32_off_and_on_ledgers_conserve_source_and_rank_binding(self):
        audit = json.loads((REPO / "research/hbf_campaign/profiles/"
                            "h100_model_hardware_pair_audit.json").read_text())
        self.assertEqual(len(audit["rows"]), 32)
        self.assertEqual(len(tuple(OFF_DIR.glob("*.json"))), 32)
        self.assertEqual(len(tuple(ON_DIR.glob("*.json"))), 32)
        by_pair = {(row["model_id"], row["architecture_id"]): row
                   for row in audit["rows"]}
        for mid, model_id, tp, dp, _ in MODELS:
            for aid in OFF_PROFILE:
                with self.subTest(model=mid, architecture=aid):
                    row = by_pair[(mid, aid)]
                    off_path = REPO / row["off_ledger_file"]
                    on_path = REPO / row["on_overlay_file"]
                    off, on = json.loads(off_path.read_text()), json.loads(on_path.read_text())
                    self.assertEqual(row["off_ledger_sha256"], digest(off_path))
                    self.assertEqual(row["on_overlay_sha256"], digest(on_path))
                    self.assertEqual(on["base_off_ledger_sha256"], digest(off_path))
                    self.assertEqual((off["model_id"], on["model_id"]), (mid, mid))
                    self.assertEqual((off["tp"], off["dp"], on["tp"], on["dp"]),
                                     (tp, dp, tp, dp))
                    self.assertEqual(len(off["ranks"]), 8)
                    self.assertEqual(len(on["ranks"]), 8)
                    self.assertEqual(off["source_model_sha256"],
                                     on["model_profile_sha256"])
                    self.assertEqual(off["source_device_sha256"],
                                     on["device_profile_sha256"])
                    self.assertEqual(off["source_cluster_sha256"],
                                     on["cluster_profile_sha256"])
                    self.assertEqual(on["prefix_memory_profile_sha256"], digest(
                        REPO / on["prefix_memory_profile_file"
                        ]))
                    self.assertEqual(off["source_memory_profile_sha256"], digest(
                        REPO / off["source_memory_profile"
                        ]))
                    self.assertEqual((row["off_prefix_cache"], row["on_prefix_cache"]),
                                     (False, True))
                    if mid in {"M5", "M6"}:
                        self.assertEqual(row["routed_expert_source_module_dtype"],
                                         "nvfp4_a8")
                        self.assertEqual(row["routed_expert_execution_dtype"],
                                         "nvfp4_wo")
                        self.assertGreater(row["routed_expert_scale_bytes_global"], 0)
                    if mid == "M7":
                        self.assertEqual(row["routed_expert_execution_dtype"],
                                         "int4_wo")
                    if mid in {"M5", "M6", "M7"}:
                        self.assertTrue(all(rank["on_dequant_workspace_bytes"]
                                            == 2 << 20 for rank in on["ranks"]))
                    self.assertEqual(on["status"],
                                     "config_candidate_pending_H100_off_manifest_binding")
                    self.assertEqual(on["base_off_manifest_file_sha256s"], [])
                    self.assertTrue(all(rank["on_internal_token_tile_limit"] is None
                                        or rank["on_internal_token_tile_limit"] >= 1
                                        for rank in on["ranks"]))
                    for sample in on["snapshot_layout_samples"]:
                        self.assertGreaterEqual(sample["page_aligned_charge_bytes"],
                                                sample["stored_bytes"])
                        self.assertEqual(sample["page_padding_bytes"],
                                         sample["page_aligned_charge_bytes"]
                                         - sample["stored_bytes"])

    def test_h100_a0_quota_and_full_kv_only_m7_are_distinct(self):
        profile = json.loads((DATA / "memory_systems/hbf_arch_v1" /
                              ON_PROFILE["A0"]).read_text())
        self.assertEqual(profile["prefix_snapshot_capacity_bytes_per_rank"],
                         8 << 30)
        m6 = json.loads((ON_DIR / "m6_a0_h100_prefix_on_residency.json").read_text())
        m7 = json.loads((ON_DIR / "m7_a0_h100_prefix_on_residency.json").read_text())
        self.assertTrue(m6["non_kv_snapshot_required"])
        self.assertEqual(m6["effective_snapshot_quota_bytes_per_rank"], 8 << 30)
        self.assertFalse(m7["non_kv_snapshot_required"])
        self.assertEqual(m7["effective_snapshot_quota_bytes_per_rank"], 0)
        audit = json.loads((REPO / "research/hbf_campaign/profiles/"
                            "h100_model_hardware_pair_audit.json").read_text())
        row = next(row for row in audit["rows"]
                   if (row["model_id"], row["architecture_id"]) == ("M7", "A0"))
        self.assertEqual(row["a0_scheduled_allocator_max_total_tokens_per_request"],
                         78912)

    def test_short_h100_m6_a0_pair_reuses_only_with_prefix_on(self):
        cluster = ClusterConfig.from_file(
            DATA / "clusters/hbf_arch_v1/m6_a0_h100_tp8.json"
        )
        psla = PSLAConfig.from_file(
            DATA / "psla/hbf_arch_v1/deepseek-v4.1-flash-fp4.json"
        )
        for enabled, profile_name in ((False, OFF_PROFILE["A0"]),
                                      (True, ON_PROFILE["A0"])):
            with self.subTest(prefix_on=enabled):
                reset_g_time()
                env = simpy.Environment()
                engine = LLMEngine(
                    env=env, block_size=16, batching="paged-attn",
                    kv_transfer_config=cluster.effective_kv_transfer(),
                    psla_config=psla, cluster_config=cluster,
                    hardware=self.context, parallel_config=cluster.parallel_config,
                    prefill_worker_pool_type="round_robin",
                    decode_worker_pool_type="round_robin",
                    max_parallem_sum=256, latency_backend_type="analytical",
                    prefix_cache_enabled=enabled, dp_affinity_policy="stable_hash",
                    memory_system_profile_path=str(
                        DATA / "memory_systems/hbf_arch_v1" / profile_name
                    ),
                )
                requests = [Request(index, 32, 1, block_size=16,
                                    arrival_timestamp=10.0 * index,
                                    session_root_id="shared")
                            for index in range(2)]
                for req in requests:
                    req.hash_ids = ["same-a", "same-b"]
                env.process(LLMSource(env, engine, requests, qps=4,
                                      distribution="uniform"))
                env.run()
                engine.raise_if_failed()
                self.assertTrue(all(req.is_done for req in requests))
                self.assertEqual(requests[1].cached_prefill_tokens,
                                 16 if enabled else 0)
                self.assertEqual(sum(worker.memory_system.stats[
                    "prefix_snapshot_write_bytes"] for worker in engine.workers) > 0,
                    enabled)

    def test_short_h100_m6_on_restores_across_ssd_and_hbf(self):
        psla = PSLAConfig.from_file(
            DATA / "psla/hbf_arch_v1/deepseek-v4.1-flash-fp4.json"
        )
        for aid in ("A1", "A2", "A3"):
            with self.subTest(architecture=aid):
                cluster = ClusterConfig.from_file(
                    DATA / "clusters/hbf_arch_v1" /
                    f"m6_{aid.lower()}_h100_tp8.json"
                )
                reset_g_time()
                env = simpy.Environment()
                engine = LLMEngine(
                    env=env, block_size=16, batching="paged-attn",
                    kv_transfer_config=cluster.effective_kv_transfer(),
                    psla_config=psla, cluster_config=cluster,
                    hardware=self.context, parallel_config=cluster.parallel_config,
                    prefill_worker_pool_type="round_robin",
                    decode_worker_pool_type="round_robin",
                    max_parallem_sum=256, latency_backend_type="analytical",
                    prefix_cache_enabled=True, dp_affinity_policy="stable_hash",
                    memory_system_profile_path=str(
                        DATA / "memory_systems/hbf_arch_v1" / ON_PROFILE[aid]
                    ),
                )
                requests = [Request(index, 32, 1, block_size=16,
                                    arrival_timestamp=10.0 * index,
                                    session_root_id="shared")
                            for index in range(2)]
                for req in requests:
                    req.hash_ids = ["same-a", "same-b"]
                env.process(LLMSource(env, engine, requests, qps=4,
                                      distribution="uniform"))
                env.run()
                engine.raise_if_failed()
                self.assertTrue(all(req.is_done for req in requests))
                self.assertEqual(requests[1].cached_prefill_tokens, 16)
                self.assertGreater(sum(worker.memory_system.stats[
                    "prefix_snapshot_write_bytes"] for worker in engine.workers), 0)


if __name__ == "__main__":
    unittest.main()
