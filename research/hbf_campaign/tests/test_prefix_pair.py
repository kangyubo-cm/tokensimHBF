"""Synthetic identity and evidence gates for the pending 128-cell on phase."""

from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path

from research.hbf_campaign.contracts.schema import TRACE_EXPECTED, digest, task_run_key, validate_manifest
from research.hbf_campaign.matrix import build_manifest
from research.hbf_campaign.prefix_pair import (
    OFF_REFERENCE_APPROVED, SNAPSHOT_SUPPORTED, build_pending_template,
    compare_paired_results, validate_pair_identity, validate_template,
)
from research.hbf_campaign.trace_plan import sha256_file


class PrefixPairTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        for tid, (count, pin, pout) in TRACE_EXPECTED.items():
            metadata = {
                "trace_id": tid, "request_count": count, "input_tokens": pin,
                "output_tokens": pout, "max_total_tokens": 100000,
                "source_path": str(cls.root / f"{tid}.source.jsonl"),
                "source_sha256": "a" * 64,
                "plan_path": str(cls.root / f"{tid}.plan.jsonl"),
                "plan_sha256": "b" * 64,
                "source_t0_s": 0.0, "source_t_last_s": 7199.0,
                "source_window_s": 7200, "source_active_span_s": 7199.0,
                "scale": count / (7200 * 4), "arrival_window_s": count / 4,
                "arrival_last_s": 7199 * count / (7200 * 4),
                "session_count": count, "open_loop": True, "no_second_scaling": True,
            }
            (cls.root / f"{tid}_q4_root_v1.jsonl.meta.json").write_text(json.dumps(metadata))
            (cls.root / f"{tid}_q4_root_v1.jsonl").write_text("")
        cls.off = build_manifest(plans_dir=cls.root, code_root=Path.cwd(), code_commit="a" * 40)
        cls.off_file = cls.root / "off.json"
        cls.off_file.write_text(json.dumps(cls.off) + "\n")
        cls.off_sha = sha256_file(cls.off_file)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_complete_pending_template_pairs_every_control_without_mutating_off(self):
        before = self.off_file.read_bytes()
        on = build_pending_template(self.off_file)
        self.assertEqual(self.off_file.read_bytes(), before)
        self.assertEqual(validate_template(on, self.off, self.off_sha), [])
        self.assertEqual(len(on["cases"]), 128)
        self.assertEqual(on["formal_ready_case_ids"], [])
        self.assertTrue(all(case["serving"]["prefix_cache"] is True
                            and case["code"]["commit"] is None
                            and case["capability"]["state"] == "pending_full_state_snapshot"
                            for case in on["cases"]))
        self.assertTrue(validate_manifest(on), "current formal queue must reject distinct on schema")
        by_model = {case["model"]["id"]: case for case in on["cases"]}
        for model, needed in (("M1", "gdn_recurrent_state"),
                              ("M3", "kda_recurrent_state"),
                              ("M5", "compressor_partial_state"),
                              ("M6", "engram_ngram_boundary_state")):
            self.assertIn(needed, by_model[model]["prefix_restore"]["required_state_classes_provisional"])
        old, new = self.off["cases"][0], copy.deepcopy(on["cases"][0])
        new["trace"]["plan_sha256"] = "c" * 64
        new["configuration_sha256"] = digest({k: v for k, v in new.items()
                                               if k != "configuration_sha256"})
        self.assertTrue(any("trace" in e for e in validate_pair_identity(new, old, self.off_sha)))
        new = copy.deepcopy(on["cases"][0])
        new["architecture"]["spec"]["hbf_capacity_bytes_per_gpu"] += 1
        new["configuration_sha256"] = digest({k: v for k, v in new.items()
                                               if k != "configuration_sha256"})
        self.assertTrue(any("architecture" in e for e in validate_pair_identity(new, old, self.off_sha)))

    def test_only_manager_recorded_prefix_profile_deltas_are_allowed(self):
        old = self.off["cases"][0]
        on = build_pending_template(self.off_file)["cases"][0]
        changes = {
            "architecture.profile_sha256": (old["architecture"]["profile_sha256"], "c" * 64),
            "runtime.cluster_sha256": (old["runtime"]["cluster_sha256"], "d" * 64),
            "runtime.memory_system_profile_sha256": (
                old["runtime"]["memory_system_profile_sha256"], "e" * 64),
            "tensor_residency_ledger.sha256": (
                old["tensor_residency_ledger"]["sha256"], "f" * 64),
        }
        on["architecture"]["profile_sha256"] = "c" * 64
        on["runtime"]["cluster_sha256"] = "d" * 64
        on["runtime"]["memory_system_profile_sha256"] = "e" * 64
        on["tensor_residency_ledger"]["sha256"] = "f" * 64
        on["configuration_sha256"] = digest({k: v for k, v in on.items()
                                              if k != "configuration_sha256"})
        on_sha = "1" * 64
        self.assertTrue(validate_pair_identity(on, old, self.off_sha,
                                                on_manifest_sha=on_sha))
        review = {
            "status": "approved", "reviewer": "manager",
            "scope": "prefix_specific_profile_or_ledger_only",
            "off_manifest_file_sha256": self.off_sha,
            "on_manifest_file_sha256": on_sha,
            "on_case_id": on["case_id"],
            "unchanged_architecture_spec_sha256": digest(old["architecture"]["spec"]),
            "approved_differences": {
                key: {"off": before, "on": after}
                for key, (before, after) in changes.items()
            },
        }
        self.assertEqual(validate_pair_identity(
            on, old, self.off_sha, profile_review=review,
            on_manifest_sha=on_sha), [])
        wrong = copy.deepcopy(review)
        wrong["approved_differences"]["runtime.cluster_sha256"]["on"] = "0" * 64
        self.assertTrue(validate_pair_identity(
            on, old, self.off_sha, profile_review=wrong,
            on_manifest_sha=on_sha))
        physical = copy.deepcopy(on)
        physical["architecture"]["spec"]["hbf_capacity_bytes_per_gpu"] += 1
        physical["configuration_sha256"] = digest({
            k: v for k, v in physical.items() if k != "configuration_sha256"})
        self.assertTrue(any("physical capacity" in e for e in validate_pair_identity(
            physical, old, self.off_sha, profile_review=review,
            on_manifest_sha=on_sha)))
        precision = copy.deepcopy(on)
        precision["model"]["precision"] = "changed"
        precision["configuration_sha256"] = digest({
            k: v for k, v in precision.items() if k != "configuration_sha256"})
        self.assertTrue(any("model structure/precision" in e for e in validate_pair_identity(
            precision, old, self.off_sha, profile_review=review,
            on_manifest_sha=on_sha)))

    def test_comparator_requires_snapshot_review_run_identity_and_explicit_code_equivalence(self):
        on = build_pending_template(self.off_file)
        pending_file = self.root / "pending_on.json"
        pending_file.write_text(json.dumps(on) + "\n")
        pending = compare_paired_results(off_manifest_file=self.off_file,
                                         on_manifest_file=pending_file)
        self.assertEqual(len(pending["comparisons"]), 128)
        self.assertTrue(all(row["state"] == "pending_authoritative_off_binding"
                            and all(metric["state"] == "not_modeled"
                                    for metric in row["metrics"].values())
                            for row in pending["comparisons"]))

        old = self.off["cases"][0]
        first = on["cases"][0]
        first["paired_off"]["reference_state"] = OFF_REFERENCE_APPROVED
        first["configuration_sha256"] = digest({k: v for k, v in first.items()
                                                  if k != "configuration_sha256"})
        approved_off_only = self.root / "approved_off_pending_snapshot.json"
        approved_off_only.write_text(json.dumps(on) + "\n")
        pending_snapshot = compare_paired_results(off_manifest_file=self.off_file,
                                                  on_manifest_file=approved_off_only)
        self.assertEqual(pending_snapshot["comparisons"][0]["state"],
                         "pending_full_state_snapshot")
        self.assertTrue(all(metric["state"] == "not_modeled"
                            for metric in pending_snapshot["comparisons"][0]["metrics"].values()))
        first["code"] = {"commit": old["code"]["commit"], "dirty": False,
                         "root": "/new/release"}
        first["capability"]["state"] = "supported"
        first["prefix_restore"].update({"state": SNAPSHOT_SUPPORTED,
                                        "model_contract_status": "manager_approved",
                                        "restore_boundary_evidence_sha256": "c" * 64,
                                        "manager_review_id": "snapshot-review"})
        first["runtime"]["binding_state"] = "approved_on_release"
        first["configuration_sha256"] = digest({k: v for k, v in first.items()
                                                  if k != "configuration_sha256"})
        self.assertEqual(validate_pair_identity(first, old, self.off_sha), [])
        missing_cost_file = self.root / "missing_snapshot_cost_on.json"
        missing_cost_file.write_text(json.dumps(on) + "\n")
        missing_cost = compare_paired_results(off_manifest_file=self.off_file,
                                              on_manifest_file=missing_cost_file)
        self.assertEqual(missing_cost["comparisons"][0]["state"],
                         "pending_full_state_snapshot")
        first["prefix_restore"]["snapshot_cost_evidence_sha256"] = "e" * 64
        first["configuration_sha256"] = digest({k: v for k, v in first.items()
                                                  if k != "configuration_sha256"})
        supported_file = self.root / "supported_on.json"
        supported_file.write_text(json.dumps(on) + "\n")
        supported_sha = sha256_file(supported_file)
        off_metrics = {"ttft_s": {"mean": 2.0, "p50": 1.0},
                       "tpot_s": {"mean": 0.2}, "e2e_s": {"mean": 4.0},
                       "output_tokens_per_overall_s": 100.0,
                       "output_tokens_per_arrival_window_s": None}
        on_metrics = {"ttft_s": {"mean": 1.0, "p50": 0.5},
                      "tpot_s": {"mean": 0.1}, "e2e_s": {"mean": 3.0},
                      "output_tokens_per_overall_s": 120.0,
                      "output_tokens_per_arrival_window_s": None}
        off_cell = {"case_id": old["case_id"], "state": "reviewed_succeeded",
                    "run_key": task_run_key("formal", old["case_id"], self.off_sha,
                                            old["configuration_sha256"], old["code"]["commit"]),
                    "metrics": off_metrics}
        on_cell = {"case_id": first["case_id"], "state": "reviewed_succeeded",
                   "run_key": task_run_key("formal", first["case_id"], supported_sha,
                                           first["configuration_sha256"], first["code"]["commit"]),
                   "metrics": on_metrics}
        off_inventory = {"manifest_file_sha256": self.off_sha, "cells": [off_cell]}
        on_inventory = {"manifest_file_sha256": supported_sha, "cells": [on_cell]}
        result = compare_paired_results(off_manifest_file=self.off_file,
                                        on_manifest_file=supported_file,
                                        off_inventory=off_inventory, on_inventory=on_inventory)
        pair = result["comparisons"][0]
        self.assertEqual(pair["state"], "comparable_with_not_modeled_metrics")
        self.assertEqual(pair["metrics"]["ttft_mean_s"]["ratio_on_over_off"], 0.5)
        self.assertEqual(pair["metrics"]["output_tokens_per_arrival_window_s"]["state"], "not_modeled")

        # A future snapshot implementation changes code; it is not comparable
        # merely because the case completed or returned the same metric names.
        first["code"]["commit"] = "d" * 40
        first["configuration_sha256"] = digest({k: v for k, v in first.items()
                                                  if k != "configuration_sha256"})
        changed_file = self.root / "changed_code_on.json"
        changed_file.write_text(json.dumps(on) + "\n")
        changed_sha = sha256_file(changed_file)
        on_cell["run_key"] = task_run_key("formal", first["case_id"], changed_sha,
                                           first["configuration_sha256"], first["code"]["commit"])
        on_inventory["manifest_file_sha256"] = changed_sha
        blocked = compare_paired_results(off_manifest_file=self.off_file,
                                         on_manifest_file=changed_file,
                                         off_inventory=off_inventory, on_inventory=on_inventory)
        self.assertEqual(blocked["comparisons"][0]["state"],
                         "incompatible_code_without_manager_equivalence")
        review = {"status": "approved", "reviewer": "manager",
                  "off_manifest_file_sha256": self.off_sha,
                  "on_manifest_file_sha256": changed_sha,
                  "off_code_commit": old["code"]["commit"],
                  "on_code_commit": first["code"]["commit"],
                  "allowed_on_case_ids": [first["case_id"]]}
        wrong_review = {**review, "on_manifest_file_sha256": "f" * 64}
        still_blocked = compare_paired_results(off_manifest_file=self.off_file,
                                               on_manifest_file=changed_file,
                                               off_inventory=off_inventory, on_inventory=on_inventory,
                                               code_equivalence_review=wrong_review)
        self.assertEqual(still_blocked["comparisons"][0]["state"],
                         "incompatible_code_without_manager_equivalence")
        accepted = compare_paired_results(off_manifest_file=self.off_file,
                                          on_manifest_file=changed_file,
                                          off_inventory=off_inventory, on_inventory=on_inventory,
                                          code_equivalence_review=review)
        self.assertEqual(accepted["comparisons"][0]["state"],
                         "comparable_with_not_modeled_metrics")
        on_cell["run_key"] = "wrong"
        mismatch = compare_paired_results(off_manifest_file=self.off_file,
                                          on_manifest_file=changed_file,
                                          off_inventory=off_inventory, on_inventory=on_inventory,
                                          code_equivalence_review=review)
        self.assertEqual(mismatch["comparisons"][0]["state"], "result_provenance_mismatch")


if __name__ == "__main__":
    unittest.main()
