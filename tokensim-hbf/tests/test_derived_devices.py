"""Derived devices: catalog inheritance, inline overrides and table rescaling."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from TokenSim.config.cluster_config import ClusterConfig
from TokenSim.errors import ConfigurationError
from TokenSim.hardware import HardwareContext
from TokenSim.latency import build_latency_backend
from tests.test_architecture_boundaries import _LatencyRequest

REPO_ROOT = Path(__file__).resolve().parents[1]
GIB = 1 << 30


class DerivedDeviceCatalogTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ctx = HardwareContext.load(REPO_ROOT / "data")

    def test_yaml_base_device_inherits_everything_but_identity(self):
        base = self.ctx.device("h100_sxm")
        variant = self.ctx.device("h100_sxm_hbm3e_48g")
        self.assertEqual(variant.base_device_id, "h100_sxm")
        self.assertEqual(variant.memory_kind, "hbm3e")
        self.assertEqual(variant.memory_capacity_bytes.value, 48 * GIB)
        self.assertEqual(variant.memory_bandwidth_bytes_per_s.value, 1.5e12)
        self.assertEqual(variant.memory_bandwidth_bytes_per_s.source_id, "hbf-paper-assumption")
        self.assertEqual(variant.memory_reserved_bytes, base.memory_reserved_bytes)
        self.assertEqual(dict(variant.peak_compute), dict(base.peak_compute))
        self.assertEqual(dict(variant.analytical), dict(base.analytical))
        self.assertEqual(variant.interconnect_signature, base.interconnect_signature)
        self.assertEqual(variant.aliases, ())
        # The base keeps its aliases; "H100" still resolves to the real part.
        self.assertIs(self.ctx.device("H100"), base)

    def test_inline_overrides_are_stable_and_tagged_as_overrides(self):
        overrides = {"memory": {"bandwidth_bytes_per_s": 2.0e12}}
        first = self.ctx.device("h100_sxm", overrides)
        second = self.ctx.device("h100_sxm", json.loads(json.dumps(overrides)))
        self.assertIs(first, second)
        self.assertTrue(first.device_id.startswith("h100_sxm+"))
        self.assertEqual(first.memory_bandwidth_bytes_per_s.value, 2.0e12)
        self.assertEqual(first.memory_bandwidth_bytes_per_s.source_id, "override")
        self.assertEqual(first.memory_bandwidth_bytes_per_s.grade, "D")
        base = self.ctx.device("h100_sxm")
        self.assertEqual(first.memory_capacity_bytes, base.memory_capacity_bytes)
        self.assertEqual(first.to_dict()["derived_overrides"], overrides)

    def test_invalid_derivations_are_rejected(self):
        with self.assertRaises(ConfigurationError):
            self.ctx.device("h100_sxm", {"family": "groq_tsp"})
        with self.assertRaises(ConfigurationError):
            self.ctx.device("no_such_gpu", {"memory": {"capacity_bytes": GIB}})
        with self.assertRaises(ConfigurationError):
            self.ctx.device("h100_sxm", {"memory": {"capacity_bytes": -1}})

    def test_catalog_reports_unknown_base_device(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "a.yaml").write_text("device_id: orphan\nbase_device: missing\n")
            from TokenSim.hardware.device import DeviceCatalog

            with self.assertRaisesRegex(ConfigurationError, "unknown base devices"):
                DeviceCatalog.load(tmp)

    def test_operator_data_device_walks_the_base_chain(self):
        h100 = self.ctx.device("h100_sxm")
        self.assertIs(self.ctx.operator_data_device(h100), h100)
        self.assertIs(self.ctx.operator_data_device(self.ctx.device("h100_sxm_hbm3e_48g")), h100)
        nested = self.ctx.devices.derive("h100_sxm_hbm3e_48g", {"memory": {"capacity_bytes": 40 * GIB}})
        self.assertIs(self.ctx.operator_data_device(nested), h100)
        self.assertIsNone(self.ctx.operator_data_device(self.ctx.device("rtx_4090")))

    def test_cluster_worker_group_carries_overrides(self):
        cluster = ClusterConfig.from_file(REPO_ROOT / "data" / "clusters" / "8_h100" / "tp8_gddr7_32g.json")
        workers = cluster.workers()
        device = self.ctx.device(workers[0].hardware, workers[0].hardware_overrides)
        self.assertEqual(device.base_device_id, "h100_sxm")
        self.assertEqual(device.memory_kind, "gddr7")
        self.assertEqual(device.memory_capacity_bytes.value, 32 * GIB)
        self.assertEqual(device.memory_bandwidth_bytes_per_s.value, 1.792e12)


class DerivedDeviceLatencyTest(unittest.TestCase):
    """A variant reuses the base device's measured tables, rescaled analytically."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.ctx = HardwareContext.load(REPO_ROOT / "data")
        cls.base = cls.ctx.device("h100_sxm")
        cls.package = cls.ctx.operator_package("h100_sxm", "vllm")
        cls.model = cls.ctx.model("llama-3-8b")

    def _latency(self, device, requests) -> float:
        backend = build_latency_backend(
            "operator_table",
            device=device,
            model=self.model,
            package=self.package,
            table_device=self.ctx.operator_data_device(device),
        )
        return backend.estimate_step_latency(requests)

    @staticmethod
    def _decode_batch():
        return [_LatencyRequest(prefill_len=2048, generation_idx=16, is_prefill=False) for _ in range(8)]

    @staticmethod
    def _prefill_batch():
        return [_LatencyRequest(prefill_len=4096, generation_idx=0, is_prefill=True)]

    def test_capacity_only_variant_matches_base_exactly(self):
        variant = self.ctx.device("h100_sxm", {"memory": {"capacity_bytes": 32 * GIB}})
        for batch in (self._decode_batch(), self._prefill_batch()):
            self.assertEqual(self._latency(variant, batch), self._latency(self.base, batch))

    def test_bandwidth_variant_slows_memory_bound_decode_more_than_prefill(self):
        half = self.ctx.device(
            "h100_sxm",
            {"memory": {"bandwidth_bytes_per_s": self.base.memory_bandwidth_bytes_per_s.value / 2}},
        )
        decode_ratio = self._latency(half, self._decode_batch()) / self._latency(self.base, self._decode_batch())
        prefill_ratio = self._latency(half, self._prefill_batch()) / self._latency(self.base, self._prefill_batch())
        # Small-batch decode streams weights and KV: close to 2x, never above.
        self.assertGreater(decode_ratio, 1.6)
        self.assertLessEqual(decode_ratio, 2.0 + 1e-9)
        # A 4k-token prefill is compute bound: bandwidth barely matters.
        self.assertLess(prefill_ratio, 1.15)
        self.assertGreaterEqual(prefill_ratio, 1.0)

    def test_variant_results_record_the_table_device(self):
        variant = self.ctx.device("h100_sxm_hbm3e_48g")
        backend = build_latency_backend(
            "operator_table",
            device=variant,
            model=self.model,
            package=self.package,
            table_device=self.ctx.operator_data_device(variant),
        )
        backend.estimate_step_latency(self._decode_batch())
        self.assertEqual(backend.describe()["table_device_id"], "h100_sxm")
        self.assertGreater(sum(backend.stats_dict()["operator_variant_scaled_counts"].values()), 0)


class MemoryTierPlacementTest(unittest.TestCase):
    """Weights or KV cache placed in an extra device memory tier (e.g. HBF next to HBM)."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.ctx = HardwareContext.load(REPO_ROOT / "data")
        cls.base = cls.ctx.device("h100_sxm")
        cls.package = cls.ctx.operator_package("h100_sxm", "vllm")
        cls.model = cls.ctx.model("llama-3-8b")
        cls.hbf_tier = {"hbf": {"kind": "hbf", "capacity_bytes": 512 * GIB, "bandwidth_bytes_per_s": 1.0e12}}

    def _device(self, placement):
        return self.ctx.device("h100_sxm", {"memory_tiers": self.hbf_tier, "placement": placement})

    def _backend(self, device):
        return build_latency_backend(
            "operator_table",
            device=device,
            model=self.model,
            package=self.package,
            table_device=self.ctx.operator_data_device(device),
        )

    def test_tier_parsing_and_export(self):
        device = self._device({"weights": "hbf"})
        self.assertEqual(device.tier_for("weights"), "hbf")
        self.assertEqual(device.tier_for("kv_cache"), "primary")
        self.assertEqual(device.tier_capacity("hbf"), 512 * GIB)
        exported = device.to_dict()
        self.assertEqual(exported["placement"], {"weights": "hbf", "kv_cache": "primary"})
        self.assertEqual(exported["memory_tiers"]["hbf"]["bandwidth_bytes_per_s"], 1.0e12)
        with self.assertRaises(ConfigurationError):
            self.ctx.device("h100_sxm", {"placement": {"weights": "nowhere"}})
        with self.assertRaises(ConfigurationError):
            self._device({"activations": "hbf"})

    def test_weights_in_slow_tier_slow_gemms_not_attention(self):
        weights_hbf = self._backend(self._device({"weights": "hbf"}))
        base = self._backend(self.base)
        decode = [_LatencyRequest(prefill_len=2048, generation_idx=16, is_prefill=False) for _ in range(8)]
        slow = weights_hbf.estimate_step_latency(decode)
        fast = base.estimate_step_latency(decode)
        self.assertGreater(slow / fast, 1.5)
        self.assertAlmostEqual(weights_hbf._attention_decode(8, 2048), base._attention_decode(8, 2048), places=9)
        # KV in the slow tier instead: attention slows, weight GEMMs do not.
        kv_hbf = self._backend(self._device({"kv_cache": "hbf"}))
        self.assertGreater(kv_hbf._attention_decode(8, 2048), base._attention_decode(8, 2048))
        self.assertAlmostEqual(kv_hbf._gemm(8, 4096, 4096), base._gemm(8, 4096, 4096), places=9)

    def test_capacity_follows_placement(self):
        from TokenSim.config.cache_config import CacheConfig

        base = CacheConfig(16, self.base, self.model)
        weights_out = CacheConfig(16, self._device({"weights": "hbf"}), self.model)
        kv_out = CacheConfig(16, self._device({"kv_cache": "hbf"}), self.model)
        per_block = base.size_per_token * 16
        self.assertEqual(weights_out.kv_capacity_bytes, base.usable_memory_bytes)
        self.assertGreater(weights_out.num_gpu_blocks, base.num_gpu_blocks)
        self.assertEqual(
            weights_out.num_gpu_blocks - base.num_gpu_blocks,
            int(base.usable_memory_bytes / per_block // 1) - base.num_gpu_blocks,
        )
        self.assertEqual(kv_out.kv_capacity_bytes, 512 * GIB)
        tiny = self.ctx.device(
            "h100_sxm",
            {
                "memory_tiers": {"hbf": {"capacity_bytes": 1 * GIB, "bandwidth_bytes_per_s": 1.0e12}},
                "placement": {"weights": "hbf"},
            },
        )
        with self.assertRaisesRegex(ConfigurationError, "do not fit in tier"):
            CacheConfig(16, tiny, self.model)


class MemoryTierAttachTest(unittest.TestCase):
    """How a tier is attached (link, sharing, access latency), not just its bandwidth."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.ctx = HardwareContext.load(REPO_ROOT / "data")
        cls.model = cls.ctx.model("llama-3-8b")

    def _device(self, attach, latency=0.0):
        return self.ctx.device(
            "h100_sxm",
            {
                "memory_tiers": {
                    "pool": {
                        "kind": "cxl_dram",
                        "capacity_bytes": 1024 * GIB,
                        "bandwidth_bytes_per_s": 400.0e9,
                        "access_latency_us": latency,
                        "attach": attach,
                    }
                },
                "placement": {"kv_cache": "pool"},
            },
        )

    def test_link_caps_bandwidth_and_sharing_splits_it(self):
        link_bw = self.ctx.links.get("pcie5_x16").bandwidth_per_direction_bytes_per_s
        behind_pcie = self._device({"link": "pcie5_x16"})
        self.assertEqual(behind_pcie.tier_bandwidth("pool"), min(400.0e9, link_bw))
        two_links = self._device({"link": "pcie5_x16", "links": 2})
        self.assertEqual(two_links.tier_bandwidth("pool"), min(400.0e9, 2 * link_bw))
        shared = self._device({"link": "pcie5_x16", "links": 2, "shared_by": 8})
        self.assertEqual(shared.tier_bandwidth("pool"), min(400.0e9, 2 * link_bw) / 8)
        self.assertEqual(shared.tier_capacity("pool"), 1024 * GIB / 8)
        on_package = self._device({})
        self.assertEqual(on_package.tier_bandwidth("pool"), 400.0e9)
        with self.assertRaises(ConfigurationError):
            self._device({"link": "no-such-link"})

    def test_attach_changes_latency(self):
        def decode_attention(device):
            backend = build_latency_backend("analytical", device=device, model=self.model)
            return backend._attention_decode(16, 4096)

        on_package = decode_attention(self._device({}))
        behind_pcie = decode_attention(self._device({"link": "pcie5_x16"}))
        shared = decode_attention(self._device({"link": "pcie5_x16", "shared_by": 4}))
        slow_media = decode_attention(self._device({}, latency=20.0))
        self.assertLess(on_package, behind_pcie)
        self.assertLess(behind_pcie, shared)
        self.assertAlmostEqual(slow_media - on_package, 20.0, places=6)


class HbfConfigGeneratorTest(unittest.TestCase):
    def test_generator_writes_paired_configs(self):
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run(
                [
                    sys.executable,
                    "scripts/hbf/make_configs.py",
                    "--cluster",
                    "data/clusters/8_b200/tp8.json",
                    "--preset",
                    "HBF2",
                    "--out",
                    tmp,
                ],
                cwd=REPO_ROOT,
                check=True,
                capture_output=True,
            )
            cluster = json.loads((Path(tmp) / "cluster.json").read_text())
            hbf = json.loads((Path(tmp) / "hbf.json").read_text())["kv_connector_extra_config"]
            ssd = json.loads((Path(tmp) / "ssd.json").read_text())["kv_connector_extra_config"]
        memory = cluster["worker_groups"][0]["hardware_overrides"]["memory"]
        self.assertEqual(memory, {"kind": "hbm3e", "capacity_bytes": 96 * GIB, "bandwidth_bytes_per_s": 4.0e12})
        self.assertEqual(hbf["offload_tier"], "hbf")
        self.assertEqual(hbf["hbf_capacity_gb"], ssd["ssd_capacity_gb"])
        self.assertEqual(hbf["hbf_seq_read_bw_gbps"], 1200.0)


if __name__ == "__main__":
    unittest.main()
