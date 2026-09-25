from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from research.hbf_campaign.validate_result import (
    _valid_modeled_counter_names, validate_result,
)
from research.hbf_campaign.writer import CampaignWriter
from research.hbf_campaign.aggregate import _summarize_attempt


class ResultValidationTests(unittest.TestCase):
    def test_counter_predicate_keeps_valid_finite_cumulative_names_only(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "counters.parquet"
            base = {"status": "modeled", "source_id": "profile",
                    "measurement_semantics": "cumulative_snapshot"}
            rows = [
                {**base, "name": "valid_zero", "value": 0.0},
                {**base, "name": "valid_positive", "value": 2.0},
                {**base, "name": "negative", "value": -1.0},
                {**base, "name": "nan", "value": float("nan")},
                {**base, "name": "null_value", "value": None},
                {**base, "name": "empty_source", "value": 1.0,
                 "source_id": ""},
                {**base, "name": "wrong_status", "value": 1.0,
                 "status": "not_modeled"},
                {**base, "name": "wrong_semantics", "value": 1.0,
                 "measurement_semantics": "delta_per_step"},
            ]
            pq.write_table(pa.Table.from_pylist(rows), path)
            self.assertEqual(
                _valid_modeled_counter_names(path),
                {"valid_zero", "valid_positive"},
            )

    def test_window_throughput_counts_tokens_before_completion_and_rejects_cumulative_resources(self):
        with tempfile.TemporaryDirectory() as folder:
            attempt = Path(folder)
            (attempt / "engine").mkdir()
            pq.write_table(pa.Table.from_pylist([
                {"status": "succeeded", "requested_input_tokens": 10,
                 "produced_output_tokens": 2, "arrival_s": 0.0,
                 "completion_s": 0.2, "ttft_s": 0.1, "tpot_s": 0.1, "e2e_s": 0.2},
                {"status": "succeeded", "requested_input_tokens": 20,
                 "produced_output_tokens": 3, "arrival_s": 0.9,
                 "completion_s": 1.2, "ttft_s": 0.1, "tpot_s": 0.1, "e2e_s": 0.3},
            ]), attempt / "requests.parquet")
            (attempt / "engine" / "result_4.0.json").write_text(json.dumps({"duration": 1.2}))
            check_file = attempt / "session_check.json"
            check_file.write_text(json.dumps({
                "visible_output_tokens_total": 5,
                "visible_output_tokens_within_arrival_window": 3,
                "last_visible_output_s": 1.2,
            }))
            case = {"trace": {"arrival_window_s": 1.0, "request_count": 2}}
            result = _summarize_attempt(attempt, case)
            self.assertEqual(result["output_tokens_per_arrival_window_s"], 3.0)
            self.assertEqual(result["completed_request_output_tokens_per_arrival_window_s"], 2.0)
            check_file.write_text("{}")
            missing = _summarize_attempt(attempt, case)
            self.assertIsNone(missing["output_tokens_per_arrival_window_s"])
            self.assertEqual(missing["arrival_window_throughput_status"],
                             "not_modeled_missing_visible_output_time_counts")
            resource_file = attempt / "memory_and_links.parquet"
            row = {"rank_id": 0, "resource": "hbf-stack-0:planes",
                   "resource_kind": "hbf_planes", "tensor_class": "weights",
                   "phase": "decode", "busy_time_semantics": "sum_across_resources",
                   "measurement_semantics": "cumulative_snapshot",
                   "payload_json": "{\"resource_ids\":[\"stack-0\"]}",
                   "logical_read_bytes": 4096, "logical_write_bytes": 0,
                   "physical_read_bytes": 4096, "physical_write_bytes": 0,
                   "queue_wait_s": 0.0, "service_busy_s": 0.1,
                   "exposed_stall_s": None}
            pq.write_table(pa.Table.from_pylist([row]), resource_file)
            with self.assertRaisesRegex(ValueError, "delta_per_step"):
                _summarize_attempt(attempt, case)
            row["measurement_semantics"] = "delta_per_step"
            pq.write_table(pa.Table.from_pylist([row]), resource_file)
            delta = _summarize_attempt(attempt, case)
            self.assertEqual(delta["resource_totals"][0]["delta_sums"]["physical_read_bytes"], 4096.0)
            total = {**row, "sequence": 20, "resource": "hbm-array-shared-bus",
                     "resource_kind": "hbm_array", "tensor_class": "activation_total",
                     "status": "modeled_total_only",
                     "busy_time_semantics": "per_resource",
                     "logical_read_bytes": None, "logical_write_bytes": None,
                     "physical_read_bytes": None, "physical_write_bytes": None,
                     "occupancy_bytes": None,
                     "payload_json": json.dumps({
                         "logical_total_bytes": 1024, "physical_total_bytes": 1024,
                         "direction_status": "not_modeled"})}
            state = {**row, "sequence": 21, "resource": "hbm-residency",
                     "resource_kind": "hbm_capacity", "tensor_class": "resident",
                     "status": "modeled", "measurement_semantics": "state_at_step_end",
                     "logical_read_bytes": 0, "logical_write_bytes": 0,
                     "physical_read_bytes": 0, "physical_write_bytes": 0,
                     "service_busy_s": 0.0, "occupancy_bytes": 100,
                     "payload_json": json.dumps({"capacity_bytes": 200})}
            annotation = {**row, "sequence": 22, "resource": "hbm-structural-kv",
                          "resource_kind": "hbm_kv_annotation",
                          "tensor_class": "window_kv",
                          "status": "derived_subset_nonadditive",
                          "measurement_semantics": "subset_of_array_traffic_not_additive",
                          "logical_read_bytes": 0, "logical_write_bytes": 0,
                          "physical_read_bytes": 0, "physical_write_bytes": 0,
                          "service_busy_s": 0.0, "occupancy_bytes": None,
                          "payload_json": json.dumps({"derived_persistent_write_bytes": 64})}
            pq.write_table(pa.Table.from_pylist([total, state, annotation]),
                           resource_file)
            a0 = _summarize_attempt(attempt, {
                **case, "architecture": {"id": "A0"}})
            self.assertEqual(len(a0["resource_totals"]), 1)
            self.assertEqual(a0["resource_totals"][0]["status"], "modeled_total_only")
            self.assertEqual(a0["resource_totals"][0]["direction_status"], "not_modeled")
            self.assertNotIn("physical_read_bytes",
                             a0["resource_totals"][0]["delta_sums"])
            self.assertEqual(a0["resource_totals"][0]["delta_sums"]
                             ["logical_total_bytes"], 1024.0)
            self.assertEqual(a0["resource_state_by_rank"][0]
                             ["final_occupancy_bytes"], 100)
            self.assertEqual(a0["resource_nonadditive_annotations"][0]
                             ["derived_persistent_write_bytes"], 64)

    def test_equal_total_tokens_cannot_hide_swapped_request_outputs(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            plan = root / "plan.jsonl"
            plan.write_text("\n".join(json.dumps({
                "request_id": rid, "timestamp": float(rid),
                "source_timestamp": float(rid * 2), "session_root_id": rid,
                "input_length": 10, "output_length": output,
            }) for rid, output in ((0, 2), (1, 3))) + "\n")
            output = root / "out"
            writer = CampaignWriter(output, expected_requests=2)
            seq = 0
            for rid, tokens in ((0, 2), (1, 3)):
                seq += 1
                writer({"schema_version": "hbf-event-v1", "event_type": "request_arrival",
                        "sequence": seq, "sim_time_s": float(rid),
                        "replica_id": None, "rank_id": None,
                        "payload": {"id": rid, "arrival_s": float(rid),
                                    "source_arrival_s": float(rid * 2),
                                    "session_root_id": rid,
                                    "requested_input_tokens": 10,
                                    "requested_output_tokens": tokens}})
                seq += 1
                writer({"schema_version": "hbf-event-v1", "event_type": "request_final",
                        "sequence": seq, "sim_time_s": float(rid) + 0.2,
                        "replica_id": 0, "rank_id": 0,
                        "payload": {"id": rid, "status": "succeeded",
                                    "first_scheduled_s": float(rid),
                                    "first_token_s": float(rid) + 0.1,
                                    "completion_s": float(rid) + 0.2,
                                    "ttft_s": 0.1, "e2e_s": 0.2,
                                    "tpot_s": 0.1 / (tokens - 1),
                                    "produced_output_tokens": tokens}})
            writer.close(terminal_status="succeeded", plan_file=plan)
            before = validate_result(output_dir=output, plan_file=plan,
                                     expected_requests=2, terminal_status="succeeded")
            self.assertTrue(before["valid"], before["errors"])
            formal_case = {
                "trace": {"input_tokens": 20, "output_tokens": 5},
                "serving": {"max_active_per_replica": 256},
                "required_observability": {
                    "schema_version": "hbf-observability-v1", "status": "frozen",
                    "event_types": ["operator", "resource", "counter", "capability"],
                    "operator_phases": ["prefill", "decode"],
                    "resource_kinds": ["hbf_planes"],
                    "tensor_classes": ["weights"],
                    "counter_names": ["logical_read_bytes"],
                    "required_capabilities": ["model_execution"],
                },
            }
            missing_mechanisms = validate_result(output_dir=output, plan_file=plan,
                                                 expected_requests=2,
                                                 terminal_status="succeeded",
                                                 case=formal_case)
            self.assertTrue(any("required operator event stream" in e for e in
                                missing_mechanisms["errors"]))
            self.assertTrue(any("required active resource kind" in e for e in
                                missing_mechanisms["errors"]))
            a0_case = json.loads(json.dumps(formal_case))
            a0_case["architecture"] = {"id": "A0"}
            common = {"sequence": 20, "source_id": "research-A0",
                      "resource_kind": "hbm_array", "tensor_class": "activation_total",
                      "status": "modeled_total_only",
                      "measurement_semantics": "delta_per_step",
                      "busy_time_semantics": "per_resource",
                      "logical_read_bytes": None, "logical_write_bytes": None,
                      "physical_read_bytes": None, "physical_write_bytes": None,
                      "queue_wait_s": 0.0, "service_busy_s": 0.01,
                      "exposed_stall_s": None, "occupancy_bytes": None,
                      "payload_json": json.dumps({
                          "logical_total_bytes": 1024, "physical_total_bytes": 1024,
                          "direction_status": "not_modeled"})}
            capacity = {**common, "sequence": 21, "resource_kind": "hbm_capacity",
                        "tensor_class": "resident_weights_request_state_workspace",
                        "status": "modeled", "measurement_semantics": "state_at_step_end",
                        "logical_read_bytes": 0, "logical_write_bytes": 0,
                        "physical_read_bytes": 0, "physical_write_bytes": 0,
                        "service_busy_s": 0.0, "occupancy_bytes": 100,
                        "payload_json": json.dumps({"capacity_bytes": 200})}
            annotation = {**common, "sequence": 22,
                          "resource_kind": "hbm_kv_annotation",
                          "tensor_class": "compressed_main",
                          "status": "derived_subset_nonadditive",
                          "measurement_semantics": "subset_of_array_traffic_not_additive",
                          "logical_read_bytes": 0, "logical_write_bytes": 0,
                          "physical_read_bytes": 0, "physical_write_bytes": 0,
                          "service_busy_s": 0.0,
                          "payload_json": json.dumps({"derived_persistent_write_bytes": 64})}
            resource_file = output / "memory_and_links.parquet"
            pq.write_table(pa.Table.from_pylist([common, capacity, annotation]),
                           resource_file)
            typed = validate_result(output_dir=output, plan_file=plan,
                                    expected_requests=2, terminal_status="succeeded",
                                    case=a0_case)
            self.assertFalse(any("A0 " in e or "per-step delta" in e
                                 for e in typed["errors"]), typed["errors"])
            tampered = dict(common, logical_read_bytes=1024)
            pq.write_table(pa.Table.from_pylist([tampered, capacity, annotation]),
                           resource_file)
            wrong_direction = validate_result(
                output_dir=output, plan_file=plan, expected_requests=2,
                terminal_status="succeeded", case=a0_case)
            self.assertTrue(any("invents direction" in e
                                for e in wrong_direction["errors"]))
            request_file = output / "requests.parquet"
            table = pq.read_table(request_file)
            rows = table.to_pylist()
            rows[0]["produced_output_tokens"], rows[1]["produced_output_tokens"] = 3, 2
            pq.write_table(pa.Table.from_pylist(rows, schema=table.schema), request_file)
            after = validate_result(output_dir=output, plan_file=plan,
                                    expected_requests=2, terminal_status="succeeded")
            self.assertFalse(after["valid"])
            self.assertTrue(any("request 0 produced" in e for e in after["errors"]))
            self.assertEqual(sum(r["produced_output_tokens"] for r in rows), 5)
            rows[0]["produced_output_tokens"], rows[1]["produced_output_tokens"] = 2, 3
            rows[0]["tpot_s"] = -0.1
            pq.write_table(pa.Table.from_pylist(rows, schema=table.schema), request_file)
            bad_tpot = validate_result(output_dir=output, plan_file=plan,
                                       expected_requests=2, terminal_status="succeeded")
            self.assertTrue(any("TPOT differs" in e for e in bad_tpot["errors"]))


if __name__ == "__main__":
    unittest.main()
