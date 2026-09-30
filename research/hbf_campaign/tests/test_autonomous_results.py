"""Small formal-identity fixtures for automatic independent collection."""
from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq

from research.hbf_campaign.autonomous_results import (
    REVIEWER_REVISION, WAVES, _paired_progress, run_once,
)
from research.hbf_campaign.contracts.schema import digest, task_run_key
from research.hbf_campaign.trace_plan import sha256_file


def write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n", encoding="utf-8")


class AutonomousResultTests(unittest.TestCase):
    def test_pair_ratios_require_exact_off_identity_and_code(self):
        off = {"case_id": "h100-off-m1", "run_key": "o" * 64,
               "manifest_sha256": "m" * 64, "configuration_sha256": "c" * 64,
               "code_commit": "a" * 40, "platform": "H100", "model": "M1",
               "architecture": "A2", "trace": "traceA", "prefix_cache": False,
               "state": "review_passed",
               "metrics": {"ttft_s": {"mean": 2.0}, "tpot_s": {"mean": 1.0},
                           "e2e_s": {"mean": 4.0},
                           "output_tokens_per_arrival_window_s": 5.0,
                           "output_tokens_per_overall_s": 6.0}}
        on = {**off, "case_id": "h100-on-m1", "run_key": "n" * 64,
              "prefix_cache": True,
              "paired_off": {"reference_state": "manager_selected_approved_off",
                             "run_key_if_formal": off["run_key"],
                             "manifest_file_sha256": off["manifest_sha256"],
                             "configuration_sha256": off["configuration_sha256"],
                             "code_commit": off["code_commit"]}}
        direct = _paired_progress([off, on])[0]
        self.assertEqual(direct["state"], "directly_comparable")
        self.assertEqual(direct["metrics"]["ttft_mean_s"]["ratio_on_over_off"], 1.0)
        on["code_commit"] = "b" * 40
        self.assertEqual(_paired_progress([off, on])[0]["state"],
                         "code_equivalence_review_required")
        off["state"] = on["state"] = "capacity_limited"
        limited = _paired_progress([off, on])[0]
        self.assertEqual(limited["state"], "capacity_limited_pair")
        self.assertIsNone(limited["metrics"])

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.rows = []
        self.cases = []
        self.dbrows = []
        self.root.joinpath("queue").mkdir()
        self.root.joinpath("approvals").mkdir()
        self.plan_file = self.root / "plan.jsonl"
        self.plan_file.write_text("\n".join(json.dumps(row, sort_keys=True) for row in (
            {"request_id": 1, "input_length": 10, "output_length": 2,
             "timestamp": 0.0, "source_timestamp": 0.0, "session_root_id": 1},
            {"request_id": 2, "input_length": 20, "output_length": 3,
             "timestamp": 0.1, "source_timestamp": 0.1, "session_root_id": 2},
        )) + "\n", encoding="utf-8")
        self.plan_sha = sha256_file(self.plan_file)
        registry = self.root / "queue" / "batches.json"
        write(registry, {"schema_version": "hbf-batch-registry-v1", "batches": []})
        for phase, _ in WAVES:
            platform = "H100" if phase.startswith("h100_") else "B200"
            on = "_prefix_on_" in phase
            case_id = f"{platform.lower()}-{'on' if on else 'off'}-p1-m1-a2-tracea-q4"
            case = {
                "case_id": case_id,
                "priority": 1,
                "model": {"id": "M1", "tp": 2, "dp": 4, "pp": 1},
                "architecture": {"id": "A2", "platform": platform},
                "fabric": {"profile_sha256": "f" * 64},
                "trace": {"id": "traceA", "request_count": 2,
                          "input_tokens": 30, "output_tokens": 5,
                          "arrival_window_s": 1.0, "plan_sha256": self.plan_sha,
                          "source_sha256": "c" * 64,
                          "plan_file": str(self.plan_file)},
                "serving": {"prefix_cache": on, "target_qps_node": 4,
                            "total_gpus": 8, "max_step_tokens": 8192},
                "runtime": {"model_psla_file": "/model.json",
                            "cluster_file": "/cluster.json",
                            "memory_system_profile_file": "/memory.json"},
                "code": {"commit": "a" * 40},
            }
            case["configuration_sha256"] = digest(case)
            manifest = {"campaign_id": "hbf_arch_v1", "schema_version": "fixture-v1",
                        "phase": phase, "cases": [case]}
            if on:
                manifest["formal_ready_case_ids"] = [case_id]
            manifest_file = self.root / "queue" / "manifests" / f"{phase}.json"
            write(manifest_file, manifest)
            manifest_sha = sha256_file(manifest_file)
            approval = {"schema_version": "hbf-approval-v1", "status": "approved",
                        "reviewer": "manager", "campaign_id": "hbf_arch_v1",
                        "approval_id": f"{phase}-fixture-approved",
                        "phase": phase, "configuration_schema_version": "fixture-v1",
                        "manifest_file_sha256": manifest_sha,
                        "code_commit": "a" * 40, "allowed_case_ids": [case_id]}
            approval_file = self.root / "approvals" / f"{phase}.json"
            write(approval_file, approval)
            run_key = task_run_key("formal", case_id, manifest_sha,
                                   case["configuration_sha256"], "a" * 40)
            row = {"phase": phase, "case_id": case_id, "run_key": run_key,
                   "priority": 1,
                   "model": "M1", "architecture": "A2", "trace": "traceA",
                   "platform": platform, "prefix_cache": on,
                   "target_qps_node": 4, "total_gpus": 8,
                   "tp": 2, "dp": 4, "pp": 1,
                   "fabric_profile_sha256": "f" * 64,
                   "plan_sha256": self.plan_sha, "source_sha256": "c" * 64,
                   "manifest_file": str(manifest_file),
                   "manifest_sha256": manifest_sha,
                   "approval_file": str(approval_file),
                   "approval_sha256": sha256_file(approval_file),
                   "code_commit": "a" * 40,
                   "configuration_sha256": case["configuration_sha256"],
                   "expected_capacity_preflight": False}
            self.rows.append(row)
            self.cases.append(case)
            self.dbrows.append({"run_key": run_key, "case_id": case_id,
                                "mode": "formal", "manifest_file_sha256": manifest_sha,
                                "configuration_sha256": case["configuration_sha256"],
                                "code_commit": "a" * 40, "state": "pending",
                                "attempt": 0, "output_dir": None, "reason": None})
        self.inventory_file = self.root / "reports" / "approved_inventory.json"
        self._save_inventory()
        self.db = self.root / "queue" / "tasks.sqlite3"
        with sqlite3.connect(self.db) as connection:
            connection.execute("""CREATE TABLE tasks_v2 (
                run_key TEXT, case_id TEXT, mode TEXT, manifest_file_sha256 TEXT,
                configuration_sha256 TEXT, code_commit TEXT, state TEXT,
                attempt INTEGER, output_dir TEXT, reason TEXT)""")
        self._save_db()

    def _save_inventory(self):
        write(self.inventory_file, {
            "schema_version": "hbf-campaign-512-registration-inventory-v1",
            "current_logical_case_count": 4,
            "campaign_root": str(self.root),
            "results_root": str(self.root / "results"),
            "registry_file": str(self.root / "queue" / "batches.json"),
            "registry_sha256": sha256_file(self.root / "queue" / "batches.json"),
            "capacity_declaration_case_ids": [row["case_id"] for row in self.rows
                                               if row["expected_capacity_preflight"]],
            "cases": self.rows,
        })

    def _save_db(self):
        with sqlite3.connect(self.db) as connection:
            connection.execute("DELETE FROM tasks_v2")
            connection.executemany("INSERT INTO tasks_v2 VALUES (?,?,?,?,?,?,?,?,?,?)", [
                tuple(row[key] for key in (
                    "run_key", "case_id", "mode", "manifest_file_sha256",
                    "configuration_sha256", "code_commit", "state", "attempt",
                    "output_dir", "reason")) for row in self.dbrows
            ])

    def _successful_attempt(self, index: int = 0) -> Path:
        row, case = self.rows[index], self.cases[index]
        attempt = (self.root / "results" / row["case_id"] / row["run_key"] /
                   "attempt-0001")
        attempt.mkdir(parents=True)
        identity = {"manifest_file_sha256": row["manifest_sha256"],
                    "approval_file_sha256": row["approval_sha256"],
                    "approval_id": f"{row['phase']}-fixture-approved",
                    "lease_id": "fixture-lease"}
        write(attempt / "manifest.json", {"mode": "formal", "identity": {**identity, "case": case},
                                          "case": case})
        write(attempt / "status.json", {"mode": "formal", "case_id": row["case_id"],
                                        "identity": identity, "state": "succeeded",
                                        "session_check_valid": True})
        check = {"valid": True, "error_count": 0, "terminal_status": "succeeded",
                 "planned_requests": 2, "arrived_requests": 2,
                 "final_requests": 2, "succeeded_requests": 2,
                 "unreached_requests": 0, "arrived_input_tokens": 30,
                 "arrived_output_tokens": 5, "produced_output_tokens": 5,
                 "visible_output_tokens_total": 5,
                 "visible_output_tokens_within_arrival_window": 5,
                 "last_visible_output_s": 0.16, "step_count": 5}
        write(attempt / "session_check.json", check)
        events = {"terminal_status": "succeeded", "expected_requests": 2,
                  "observed_arrivals": 2, "final_records": 2,
                  "not_arrived": 0, "arrived_input_tokens": 30,
                  "arrived_output_tokens": 5, "completed_output_tokens": 5,
                  "final_status_counts": {"succeeded": 2}, "last_sequence": 9,
                  "event_counts": {"request_arrival": 2, "request_final": 2, "step": 5}}
        write(attempt / "event_counts.json", events)
        write(attempt / "runtime.json", {"event_counts": events,
                                         "session_check_valid": True})
        engine = {"request_count": 2, "prefill_lens": [10, 20],
                  "decode_lens": [2, 3], "notdone": [], "duration": 0.16,
                  "simulation_config": {
                      "model_config_path": "/model.json", "cluster_path": "/cluster.json",
                      "request_count": 2, "max_num_batched_tokens": 8192,
                      "prefix_cache_setting": "on" if case["serving"]["prefix_cache"] else "off",
                      "memory_system_profile": "/memory.json",
                      "parallel_config": {"tensor_parallel_size": 2,
                                          "data_parallel_size": 4,
                                          "pipeline_parallel_size": 1}}}
        write(attempt / "engine" / "result_4.0.json", engine)
        requests = [
            {"request_id": 1, "status": "succeeded", "requested_input_tokens": 10,
             "requested_output_tokens": 2, "produced_output_tokens": 2,
             "source_arrival_s": 0.0, "session_root_id": "1",
             "arrival_s": 0.0, "first_scheduled_s": 0.01,
             "first_token_s": 0.02, "completion_s": 0.05,
             "ttft_s": 0.02, "tpot_s": 0.03, "e2e_s": 0.05},
            {"request_id": 2, "status": "succeeded", "requested_input_tokens": 20,
             "requested_output_tokens": 3, "produced_output_tokens": 3,
             "source_arrival_s": 0.1, "session_root_id": "2",
             "arrival_s": 0.1, "first_scheduled_s": 0.11,
             "first_token_s": 0.12, "completion_s": 0.16,
             "ttft_s": 0.02, "tpot_s": 0.02, "e2e_s": 0.06},
        ]
        pq.write_table(pa.Table.from_pylist(requests), attempt / "requests.parquet")
        self.dbrows[index].update(state="succeeded", attempt=1,
                                  output_dir=str(attempt))
        self._save_db()
        return attempt

    def _run(self):
        return run_once(inventory_file=self.inventory_file, campaign_root=self.root,
                        expected_cells=4)

    def test_success_is_independent_cached_and_archive_safe(self):
        attempt = self._successful_attempt()
        result = self._run()
        self.assertEqual(result["totals"]["review_passed"], 1)
        self.assertEqual(result["wave_order"], [name for name, _ in WAVES])
        receipt_file = self.root / "autonomous" / "reviews" / f"{self.rows[0]['run_key']}.json"
        receipt = json.loads(receipt_file.read_text())
        self.assertEqual((receipt["state"], receipt["reviewer"]), ("accepted", "automated"))
        self.assertEqual(receipt["metrics"]["output_tokens"], 5)
        original_bytes = receipt_file.read_bytes()
        for name in ("steps.parquet", "operators.parquet", "memory_and_links.parquet",
                     "counters.parquet"):
            (attempt / name).write_bytes(b"archived elsewhere")
        for name in ("steps.parquet", "operators.parquet", "memory_and_links.parquet",
                     "counters.parquet"):
            (attempt / name).unlink()
        write(self.root / "autonomous" / "archive_receipts" /
              f"{self.rows[0]['run_key']}.json", {
                  "run_key": self.rows[0]["run_key"], "attempt_path": str(attempt),
                  "state": "archived_verified", "verified": True,
                  "review_sha256": sha256_file(receipt_file)})
        with patch("research.hbf_campaign.autonomous_results._request_metrics",
                   side_effect=AssertionError("unchanged accepted request table rescanned")):
            again = self._run()
        self.assertEqual(again["totals"]["review_passed"], 1)
        self.assertEqual(receipt_file.read_bytes(), original_bytes)
        rows = json.loads((self.root / "reports" / "autonomous_results" /
                           "case_results.json").read_text())["cases"]
        self.assertTrue(next(row for row in rows if row["case_id"] == self.rows[0]["case_id"])
                        ["archived_large_tables"])

    def test_old_rejection_without_reviewer_revision_is_rechecked(self):
        self._successful_attempt()  # formal identity has case and no top-level code_commit
        self.assertEqual(self._run()["totals"]["review_passed"], 1)
        receipt_file = self.root / "autonomous" / "reviews" / f"{self.rows[0]['run_key']}.json"
        old = json.loads(receipt_file.read_text())
        old.update(state="rejected", errors=["old redundant code field required"],
                   metrics=None)
        old.pop("reviewer_revision")
        write(receipt_file, old)
        self.assertEqual(self._run()["totals"]["review_passed"], 1)
        updated = json.loads(receipt_file.read_text())
        self.assertEqual(updated["state"], "accepted")
        self.assertEqual(updated["reviewer_revision"], REVIEWER_REVISION)
        unchanged = receipt_file.read_bytes()
        self._run()
        self.assertEqual(receipt_file.read_bytes(), unchanged)

    def test_present_wrong_redundant_code_field_still_rejects(self):
        attempt = self._successful_attempt()
        manifest_file = attempt / "manifest.json"
        status_file = attempt / "status.json"
        manifest = json.loads(manifest_file.read_text())
        status = json.loads(status_file.read_text())
        manifest["identity"]["code_commit"] = "d" * 40
        status["identity"]["code_commit"] = "d" * 40
        write(manifest_file, manifest)
        write(status_file, status)
        self.assertEqual(self._run()["totals"]["failed"], 1)
        receipt = json.loads((self.root / "autonomous" / "reviews" /
                              f"{self.rows[0]['run_key']}.json").read_text())
        self.assertEqual(receipt["state"], "rejected")
        self.assertIn("identity", " ".join(receipt["errors"]))

    def test_valid_session_check_cannot_hide_wrong_event_or_request(self):
        attempt = self._successful_attempt()
        event_file = attempt / "event_counts.json"
        events = json.loads(event_file.read_text())
        events["completed_output_tokens"] = 4
        write(event_file, events)
        result = self._run()
        self.assertEqual(result["totals"]["failed"], 1)
        receipt = json.loads((self.root / "autonomous" / "reviews" /
                              f"{self.rows[0]['run_key']}.json").read_text())
        self.assertEqual(receipt["state"], "rejected")
        self.assertIn("event", " ".join(receipt["errors"]))
        events["completed_output_tokens"] = 5
        write(event_file, events)
        requests = pq.read_table(attempt / "requests.parquet").to_pylist()
        requests[1]["completion_s"] = 0.09  # before first token and arrival
        pq.write_table(pa.Table.from_pylist(requests), attempt / "requests.parquet")
        result = self._run()
        self.assertEqual(result["totals"]["failed"], 1)
        receipt = json.loads((self.root / "autonomous" / "reviews" /
                              f"{self.rows[0]['run_key']}.json").read_text())
        self.assertIn("causal", " ".join(receipt["errors"]))

    def test_valid_session_check_cannot_hide_wrong_engine_totals(self):
        attempt = self._successful_attempt()
        engine_file = attempt / "engine" / "result_4.0.json"
        engine = json.loads(engine_file.read_text())
        engine["decode_lens"] = [2, 4]
        write(engine_file, engine)
        self.assertEqual(self._run()["totals"]["failed"], 1)
        receipt = json.loads((self.root / "autonomous" / "reviews" /
                              f"{self.rows[0]['run_key']}.json").read_text())
        self.assertEqual(receipt["state"], "rejected")
        self.assertIn("engine decode_lens", " ".join(receipt["errors"]))

    def test_equal_total_output_cannot_hide_swapped_request_lengths(self):
        attempt = self._successful_attempt()
        path = attempt / "requests.parquet"
        requests = pq.read_table(path).to_pylist()
        requests[0].update(requested_output_tokens=3, produced_output_tokens=3,
                           tpot_s=0.015)
        requests[1].update(requested_output_tokens=2, produced_output_tokens=2,
                           tpot_s=0.04)
        pq.write_table(pa.Table.from_pylist(requests), path)
        self.assertEqual(self._run()["totals"]["failed"], 1)
        receipt = json.loads((self.root / "autonomous" / "reviews" /
                              f"{self.rows[0]['run_key']}.json").read_text())
        self.assertIn("approved plan", " ".join(receipt["errors"]))

    def test_unapproved_case_is_not_collected(self):
        approval_file = Path(self.rows[0]["approval_file"])
        approval = json.loads(approval_file.read_text())
        approval["allowed_case_ids"] = []
        write(approval_file, approval)
        self.rows[0]["approval_sha256"] = sha256_file(approval_file)
        self._save_inventory()
        with self.assertRaisesRegex(ValueError, "unapproved"):
            self._run()
        self.assertFalse((self.root / "autonomous" / "reviews").exists())

    def test_running_and_validation_phase_are_separate(self):
        row = self.rows[1]
        attempt = self.root / "results" / row["case_id"] / row["run_key"] / "attempt-0001"
        attempt.mkdir(parents=True)
        self.dbrows[1].update(state="running", attempt=1, output_dir=str(attempt))
        self._save_db()
        write(attempt / "progress.json", {"phase": "simulating"})
        self.assertEqual(self._run()["totals"]["running"], 1)
        write(attempt / "progress.json", {"phase": "validating"})
        self.assertEqual(self._run()["totals"]["validating"], 1)

    def test_capacity_requires_declaration_receipt_and_null_performance(self):
        row, case = self.rows[0], self.cases[0]
        case["expected_capacity_preflight"] = {"test_declaration": True}
        case["configuration_sha256"] = digest({key: value for key, value in case.items()
                                               if key != "configuration_sha256"})
        row["configuration_sha256"] = case["configuration_sha256"]
        row["expected_capacity_preflight"] = True
        manifest_file = Path(row["manifest_file"])
        manifest = json.loads(manifest_file.read_text())
        manifest["cases"] = [case]
        write(manifest_file, manifest)
        row["manifest_sha256"] = sha256_file(manifest_file)
        approval_file = Path(row["approval_file"])
        approval = json.loads(approval_file.read_text())
        approval["manifest_file_sha256"] = row["manifest_sha256"]
        write(approval_file, approval)
        row["approval_sha256"] = sha256_file(approval_file)
        row["run_key"] = task_run_key("formal", row["case_id"], row["manifest_sha256"],
                                      row["configuration_sha256"], row["code_commit"])
        dbrow = self.dbrows[0]
        dbrow.update(run_key=row["run_key"], manifest_file_sha256=row["manifest_sha256"],
                     configuration_sha256=row["configuration_sha256"])
        attempt = self.root / "results" / row["case_id"] / row["run_key"] / "attempt-0001"
        attempt.mkdir(parents=True)
        identity = {"manifest_file_sha256": row["manifest_sha256"],
                    "approval_file_sha256": row["approval_sha256"],
                    "approval_id": f"{row['phase']}-fixture-approved",
                    "lease_id": "fixture-lease"}
        write(attempt / "manifest.json", {"mode": "formal", "identity": {**identity, "case": case},
                                          "case": case})
        write(attempt / "status.json", {"mode": "formal", "case_id": row["case_id"],
                                        "identity": identity, "state": "capacity_limited",
                                        "session_check_valid": True})
        write(attempt / "session_check.json", {"valid": True,
                                                "terminal_status": "capacity_limited",
                                                "planned_requests": 2,
                                                "arrived_requests": 0, "final_requests": 0,
                                                "unreached_requests": 2,
                                                "arrived_input_tokens": 0,
                                                "arrived_output_tokens": 0,
                                                "produced_output_tokens": 0,
                                                "visible_output_tokens_total": 0,
                                                "step_count": 0})
        write(attempt / "event_counts.json", {"terminal_status": "capacity_limited",
                                               "expected_requests": 2,
                                               "observed_arrivals": 0,
                                               "final_records": 0,
                                               "completed_output_tokens": 0})
        write(attempt / "capacity_preflight.json", {"test_receipt": True})
        dbrow.update(state="capacity_limited", attempt=1, output_dir=str(attempt))
        self._save_inventory()
        self._save_db()
        # The real receipt verifier must reject a mere declaration and a
        # fabricated marker. Its detailed geometry is covered by its own tests.
        self.assertEqual(self._run()["totals"]["failed"], 1)
        receipt_file = self.root / "autonomous" / "reviews" / f"{row['run_key']}.json"
        receipt_file.unlink()
        with patch("research.hbf_campaign.autonomous_results.receipt_errors",
                   return_value=[]):
            result = self._run()
        self.assertEqual(result["totals"]["capacity_limited"], 1)
        self.assertIsNone(json.loads(receipt_file.read_text())["metrics"])
        (attempt / "capacity_preflight.json").unlink()
        with patch("research.hbf_campaign.autonomous_results.receipt_errors",
                   return_value=["missing actual preflight receipt"]):
            result = self._run()
        self.assertEqual(result["totals"]["failed"], 1)
        self.assertEqual(json.loads(receipt_file.read_text())["state"], "rejected")


if __name__ == "__main__":
    unittest.main()
