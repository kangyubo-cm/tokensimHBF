from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path

from research.hbf_campaign.contracts.schema import (TRACE_EXPECTED, digest,
                                                    validate_case, validate_manifest)
from research.hbf_campaign.matrix import build_manifest
from research.hbf_campaign.aggregate import summarize_campaign
from research.hbf_campaign.run_case import case_argv
from research.hbf_campaign.trace_plan import audit_plan, prepare_plan


class ContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        folder = Path(cls.temp.name)
        for tid, (n, pin, pout) in TRACE_EXPECTED.items():
            metadata = {
                "trace_id": tid, "request_count": n, "input_tokens": pin,
                "output_tokens": pout, "max_total_tokens": 100000,
                "source_path": str(folder / f"{tid}.source.jsonl"),
                "source_sha256": "a" * 64,
                "plan_path": str(folder / f"{tid}.plan.jsonl"),
                "plan_sha256": "b" * 64,
                "source_t0_s": 0.0, "source_t_last_s": 7199.0,
                "source_window_s": 7200, "source_active_span_s": 7199.0,
                "scale": n / (7200 * 4), "arrival_window_s": n / 4,
                "arrival_last_s": 7199 * n / (7200 * 4),
                "session_count": n, "open_loop": True, "no_second_scaling": True,
            }
            (folder / f"{tid}_q4_root_v1.jsonl.meta.json").write_text(json.dumps(metadata))
            (folder / f"{tid}_q4_root_v1.jsonl").write_text("")
        cls.manifest = build_manifest(plans_dir=folder, code_root=Path.cwd(), code_commit="a" * 40)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_approved_128_cells_and_controls(self):
        self.assertEqual(validate_manifest(self.manifest), [])
        modified = copy.deepcopy(self.manifest)
        modified["cases"][0]["fabric"]["spec"] = copy.deepcopy(modified["cases"][0]["fabric"]["spec"])
        modified["cases"][0]["fabric"]["spec"]["per_endpoint_send_Bps"] += 1
        modified["cases"][0]["configuration_sha256"] = digest({
            k: v for k, v in modified["cases"][0].items() if k != "configuration_sha256"})
        self.assertTrue(any("fabric content" in e for e in validate_manifest(modified)))
        modified = copy.deepcopy(self.manifest)
        modified["cases"][0] = copy.deepcopy(modified["cases"][1])
        self.assertTrue(any("repeated model/architecture/trace" in e for e in validate_manifest(modified)))

    def test_h100_matrix_requires_platform_catalog_and_3350_shared_a3_bus(self):
        with self.assertRaisesRegex(ValueError, "reviewed architecture catalog"):
            build_manifest(plans_dir=Path(self.temp.name), code_root=Path.cwd(),
                           code_commit="a" * 40, platform="H100")
        # Synthetic catalog here tests phase and bandwidth contracts only.
        catalog = json.loads((Path(__file__).resolve().parents[1] / "profiles"
                              / "b200_architectures_v1.json").read_text())
        a3 = catalog["architectures"]["A3"]
        a3["hbm_array_shared_read_write_Bps_per_gpu"] = 3350000000000
        a3["shared_gpu_entry_shared_read_write_Bps"] = 3350000000000
        with tempfile.TemporaryDirectory() as folder:
            catalog_path = Path(folder) / "h100_synthetic_catalog.json"
            catalog_path.write_text(json.dumps(catalog))
            manifest = build_manifest(
                plans_dir=Path(self.temp.name), code_root=Path.cwd(),
                platform="H100", code_commit="a" * 40,
                bindings={"architecture_catalog_file": str(catalog_path)},
            )
        self.assertEqual(validate_manifest(manifest), [])
        self.assertEqual(manifest["phase"], "h100_prefix_off_v1")
        self.assertEqual(len(manifest["cases"]), 128)
        self.assertTrue(all(case["case_id"].startswith("h100-off-")
                            and case["architecture"]["platform"] == "H100"
                            for case in manifest["cases"]))
        a3_case = next(case for case in manifest["cases"]
                       if case["architecture"]["id"] == "A3")
        self.assertFalse(any("independent HBM array bandwidth" in error for error in
                             validate_case(a3_case, formal=True)))
        a3_case["architecture"]["spec"]["shared_gpu_entry_shared_read_write_Bps"] = 8000000000000
        a3_case["configuration_sha256"] = digest({
            key: value for key, value in a3_case.items() if key != "configuration_sha256"
        })
        self.assertTrue(any("independent HBM array bandwidth" in error for error in
                            validate_case(a3_case, formal=True)))
        manifest["cases"][0]["architecture"]["platform"] = "B200"
        manifest["cases"][0]["configuration_sha256"] = digest({
            key: value for key, value in manifest["cases"][0].items()
            if key != "configuration_sha256"
        })
        self.assertTrue(any("platform differs from manifest phase" in error
                            for error in validate_manifest(manifest)))

    def test_aggregate_keeps_all_128_unrun_cells_visible(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            manifest_file = root / "manifest.json"
            manifest_file.write_text(json.dumps(self.manifest), encoding="utf-8")
            (root / "results").mkdir()
            (root / "reviews").mkdir()
            summary = summarize_campaign(manifest_file=manifest_file,
                                         results_root=root / "results",
                                         review_dir=root / "reviews")
            self.assertEqual(summary["case_count"], 128)
            self.assertEqual(summary["status_counts"], {"configuration_pending": 128})
            self.assertEqual(len(summary["comparisons"]), 128)
            self.assertTrue(all(pair["state"] == "incomplete_pair"
                                for pair in summary["comparisons"]))

    def test_git_sha1_commit_is_distinct_from_sha256_content(self):
        case = copy.deepcopy(self.manifest["cases"][0])
        case["code"]["commit"] = "a" * 40
        case["code"]["dirty"] = False
        for item in (case["model"], case["architecture"], case["fabric"]):
            item["profile_sha256"] = "b" * 64
        case["model"]["revision"] = "source-config-commit"
        case["runtime"]["model_psla_sha256"] = "b" * 64
        case["runtime"]["cluster_sha256"] = "b" * 64
        case["runtime"]["memory_system_profile_sha256"] = "b" * 64
        case["tensor_residency_ledger"]["sha256"] = "b" * 64
        case["required_observability"] = {
            "schema_version": "hbf-observability-v1", "status": "frozen",
            "event_types": ["operator", "resource", "counter", "capability"],
            "operator_phases": ["prefill", "decode"],
            "resource_kinds": ["hbf_planes"], "tensor_classes": ["weights"],
            "counter_names": ["logical_read_bytes"],
            "required_capabilities": ["model_execution"],
        }
        case["capability"]["state"] = "supported"
        case["configuration_sha256"] = digest({k: v for k, v in case.items()
                                                if k != "configuration_sha256"})
        self.assertEqual(validate_case(case, formal=True), [])
        case["code"]["commit"] = "a" * 64
        case["configuration_sha256"] = digest({k: v for k, v in case.items()
                                                if k != "configuration_sha256"})
        self.assertTrue(any("commit" in e for e in validate_case(case, formal=True)))

    def test_hbf_case_uses_finite_memory_profile_and_analytical_path(self):
        case = copy.deepcopy(self.manifest["cases"][0])
        self.assertEqual(case["architecture"]["id"], "A2")
        case["runtime"].update({"model_psla_file": "/model.json",
                                 "cluster_file": "/cluster.json",
                                 "memory_system_profile_file": "/memory.json"})
        argv = case_argv(case, Path("/tmp/results"))
        self.assertEqual(argv[argv.index("--latency_backend") + 1], "analytical")
        self.assertEqual(argv[argv.index("--memory_system_profile") + 1], "/memory.json")
        self.assertNotIn("--operator_backend", argv)
        self.assertEqual(argv[argv.index("--prefix_cache") + 1], "off")

    def test_a0_uses_analytical_resident_profile_and_requires_its_hash(self):
        case = copy.deepcopy(next(c for c in self.manifest["cases"]
                                  if c["architecture"]["id"] == "A0"))
        runtime = case["runtime"]
        self.assertEqual(runtime["latency_backend"], "analytical")
        self.assertEqual(runtime["latency_fallback"], "analytical_only")
        self.assertIsNone(runtime["operator_backend"])
        runtime["memory_system_profile_file"] = "/a0-hbm.json"
        argv = case_argv(case, Path("/tmp/results"))
        self.assertEqual(argv[argv.index("--memory_system_profile") + 1],
                         "/a0-hbm.json")
        self.assertEqual(argv[argv.index("--latency_backend") + 1],
                         "analytical")
        self.assertNotIn("--operator_backend", argv)
        case["code"]["dirty"] = False
        for item in (case["model"], case["architecture"], case["fabric"]):
            item["profile_sha256"] = "b" * 64
        case["model"]["revision"] = "source-revision"
        runtime["model_psla_sha256"] = "b" * 64
        runtime["cluster_sha256"] = "b" * 64
        runtime["memory_system_profile_sha256"] = "b" * 64
        case["tensor_residency_ledger"]["sha256"] = "b" * 64
        case["required_observability"] = {
            "schema_version": "hbf-observability-v1", "status": "frozen",
            "event_types": ["operator", "resource", "counter", "capability"],
            "operator_phases": ["prefill", "decode"],
            "resource_kinds": ["hbm_array"], "tensor_classes": ["weights"],
            "counter_names": ["hbm_resident_bytes"],
            "required_capabilities": ["hbm_resident_model_state"],
        }
        case["capability"]["state"] = "supported"
        case["configuration_sha256"] = digest({k: v for k, v in case.items()
                                                if k != "configuration_sha256"})
        self.assertEqual(validate_case(case, formal=True), [])
        runtime["memory_system_profile_sha256"] = None
        case["configuration_sha256"] = digest({k: v for k, v in case.items()
                                                if k != "configuration_sha256"})
        self.assertTrue(any("memory system profile" in e
                            for e in validate_case(case, formal=True)))

    def test_a1_selected_curve_uses_finite_analytical_ssd_path(self):
        catalog = (Path(__file__).resolve().parents[1] / "profiles"
                   / "b200_architectures_v1_a1_cm7v.json")
        matrix = build_manifest(
            plans_dir=Path(self.temp.name), code_root=Path.cwd(),
            bindings={"architecture_catalog_file": str(catalog), "code_dirty": False},
            code_commit="a" * 40,
        )
        case = next(c for c in matrix["cases"] if c["architecture"]["id"] == "A1")
        spec = case["architecture"]["spec"]
        self.assertEqual(spec["hbm_capacity_bytes_per_gpu"], 193273528320)
        self.assertEqual(spec["ssd_count_per_gpu"], 4)
        self.assertEqual(spec["ssd_small_io_curve_status"],
                         "derived_reference_not_direct_lookup")
        self.assertEqual(spec["ssd_small_io_evidence_grade"], "D")
        self.assertTrue(spec["hbm_no_host_dram_cache"])
        self.assertEqual(case["runtime"]["latency_backend"], "analytical")
        self.assertEqual(case["runtime"]["latency_fallback"], "analytical_only")
        self.assertIsNone(case["runtime"]["operator_backend"])
        case["runtime"]["memory_system_profile_file"] = "/a1-hbm-ssd.json"
        argv = case_argv(case, Path("/tmp/results"))
        self.assertEqual(argv[argv.index("--memory_system_profile") + 1],
                         "/a1-hbm-ssd.json")
        self.assertNotIn("--operator_backend", argv)

    def test_full_length_and_parent_root_survive_plan(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "source.jsonl"
            plan = Path(folder) / "plan.jsonl"
            source.write_text("\n".join(json.dumps(r) for r in (
                {"timestamp": 0.0, "chat_id": 10, "parent_chat_id": -1,
                 "input_length": 90000, "output_length": 20000, "hash_ids": [1, 2]},
                {"timestamp": 10.0, "chat_id": 11, "parent_chat_id": 10,
                 "input_length": 100, "output_length": 30000, "hash_ids": [1, 3]},
            )) + "\n", encoding="utf-8")
            metadata = prepare_plan(source, plan, trace_id="fixture")
            self.assertEqual(audit_plan(source, plan, metadata)["matched_requests"], 2)
            rows = [json.loads(line) for line in plan.read_text(encoding="utf-8").splitlines()]
            self.assertEqual([r["session_root_id"] for r in rows], [10, 10])
            self.assertEqual([r["output_length"] for r in rows], [20000, 30000])
            self.assertAlmostEqual(rows[1]["timestamp"], 10 * 2 / (7200 * 4))


if __name__ == "__main__":
    unittest.main()
