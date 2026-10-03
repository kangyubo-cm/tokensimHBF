from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import pyarrow.parquet as pq

from research.hbf_campaign.writer import CampaignWriter


def event(sequence, kind, rid, time, **payload):
    return {"schema_version": "hbf-event-v1", "event_type": kind,
            "sequence": sequence, "sim_time_s": time,
            "replica_id": 0, "rank_id": 0,
            "payload": {"id": rid, **payload}}


class WriterTests(unittest.TestCase):
    def test_censored_arrivals_and_unreached_plan_are_distinct(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            plan = root / "plan.jsonl"
            plan.write_text("\n".join(json.dumps({
                "request_id": rid, "timestamp": float(rid),
                "source_timestamp": float(rid * 2),
                "input_length": 100, "output_length": 200,
            }) for rid in range(3)) + "\n", encoding="utf-8")
            writer = CampaignWriter(root / "out", expected_requests=3, batch_rows=1)
            writer(event(1, "request_arrival", 0, 0.0, arrival_s=0.0,
                         source_arrival_s=0.0, requested_input_tokens=100,
                         requested_output_tokens=200))
            writer(event(2, "request_final", 0, 0.5, status="succeeded",
                         produced_output_tokens=200, completion_s=0.5))
            writer(event(3, "request_arrival", 1, 1.0, arrival_s=1.0,
                         source_arrival_s=2.0, requested_input_tokens=100,
                         requested_output_tokens=200))
            result = writer.close(terminal_status="incomplete_timeout",
                                  reason="pilot time budget", sim_time_s=1.5,
                                  plan_file=plan)
            self.assertEqual((result["observed_arrivals"], result["final_records"],
                              result["not_arrived"], result["unreached_plan_rows"]),
                             (2, 2, 1, 1))
            requests = pq.read_table(root / "out" / "requests.parquet").to_pylist()
            self.assertEqual([r["status"] for r in requests],
                             ["succeeded", "incomplete_timeout"])
            unreached = pq.read_table(root / "out" / "unreached_plan.parquet").to_pylist()
            self.assertEqual([r["request_id"] for r in unreached], [2])
            self.assertEqual(pq.read_table(root / "out" / "arrivals.parquet").num_rows, 2)

    def test_cannot_mark_incomplete_run_succeeded(self):
        with tempfile.TemporaryDirectory() as folder:
            writer = CampaignWriter(Path(folder), expected_requests=2)
            writer(event(1, "request_arrival", 0, 0.0, arrival_s=0.0,
                         requested_input_tokens=1, requested_output_tokens=1))
            with self.assertRaisesRegex(ValueError, "missing arrivals"):
                writer.close(terminal_status="succeeded")

    def test_final_conflict_or_wrong_output_fails_per_request(self):
        with tempfile.TemporaryDirectory() as folder:
            writer = CampaignWriter(Path(folder), expected_requests=1)
            writer(event(1, "request_arrival", 0, 0.0, arrival_s=0.0,
                         source_arrival_s=4.0, requested_input_tokens=3,
                         requested_output_tokens=2))
            with self.assertRaisesRegex(ValueError, "conflicts with arrival"):
                writer(event(2, "request_final", 0, 1.0, status="succeeded",
                             arrival_s=0.1, produced_output_tokens=2))
        with tempfile.TemporaryDirectory() as folder:
            writer = CampaignWriter(Path(folder), expected_requests=1)
            writer(event(1, "request_arrival", 0, 0.0, arrival_s=0.0,
                         requested_input_tokens=3, requested_output_tokens=2))
            with self.assertRaisesRegex(ValueError, "produced 1 of 2"):
                writer(event(2, "request_final", 0, 1.0, status="succeeded",
                             produced_output_tokens=1))

    def test_existing_parquet_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            (output / "requests.parquet").write_bytes(b"prior attempt")
            with self.assertRaises(FileExistsError):
                CampaignWriter(output, expected_requests=1)
            self.assertEqual((output / "requests.parquet").read_bytes(), b"prior attempt")

    def test_operator_rows_are_aggregated_by_rank_layer_shape(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            writer = CampaignWriter(output, expected_requests=1)
            writer(event(1, "request_arrival", 0, 0.0, arrival_s=0.0,
                         requested_input_tokens=1, requested_output_tokens=1))
            for seq in (2, 3):
                writer({"schema_version": "hbf-event-v1", "event_type": "operator",
                        "sequence": seq, "sim_time_s": 0.1 * seq,
                        "replica_id": 0, "rank_id": 0,
                        "payload": {"layer": 1, "kind": "gemm", "shape": [8, 16, 32],
                                    "precision": "bf16", "source_status": "analytical",
                                    "calls": 1, "flops": 100.0, "bytes": 40,
                                    "latency_s": 0.01}})
            writer(event(4, "request_final", 0, 0.5, status="succeeded",
                         produced_output_tokens=1))
            writer.close(terminal_status="succeeded")
            rows = pq.read_table(output / "operators.parquet").to_pylist()
            self.assertEqual(len(rows), 1)
            self.assertEqual((rows[0]["calls"], rows[0]["flops"], rows[0]["bytes"]),
                             (2, 200.0, 80))

    def test_same_shape_keeps_phase_source_and_tensor_bytes_separate(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            writer = CampaignWriter(output, expected_requests=1)
            writer(event(1, "request_arrival", 0, 0.0, arrival_s=0.0,
                         requested_input_tokens=1, requested_output_tokens=1))
            for seq, phase, source in ((2, "prefill", "table-A"),
                                       (3, "prefill", "table-A"),
                                       (4, "decode", "table-A"),
                                       (5, "decode", "fallback-B")):
                writer({"schema_version": "hbf-event-v1", "event_type": "operator",
                        "sequence": seq, "sim_time_s": 0.1 * seq,
                        "replica_id": 0, "rank_id": 0,
                        "payload": {"layer": 1, "kind": "gemm", "phase": phase,
                                    "shape": [8, 16, 32], "precision": "bf16",
                                    "source_status": "analytical", "source_id": source,
                                    "calls": 1, "flops": 100.0, "bytes": 40,
                                    "weight_bytes": 10.0, "kv_bytes": 2.0,
                                    "state_read_bytes": 4.0, "state_write_bytes": 3.0,
                                    "activation_bytes": 5.0, "latency_s": 0.01}})
            writer(event(6, "request_final", 0, 0.6, status="succeeded",
                         produced_output_tokens=1))
            writer.close(terminal_status="succeeded")
            rows = pq.read_table(output / "operators.parquet").to_pylist()
            self.assertEqual(len(rows), 3)
            groups = {(row["phase"], row["source_id"]): row for row in rows}
            self.assertEqual(groups[("prefill", "table-A")]["calls"], 2)
            self.assertEqual(groups[("prefill", "table-A")]["weight_bytes"], 20.0)
            self.assertEqual(groups[("prefill", "table-A")]["state_read_bytes"], 8.0)
            self.assertEqual(groups[("decode", "table-A")]["calls"], 1)
            self.assertEqual(groups[("decode", "fallback-B")]["calls"], 1)

    def test_large_integer_counter_keeps_exact_json_and_float_summary(self):
        values = {"logical_weight_read_bytes": 9007199915269248,
                  "odd_integer_count": 2**53 + 1,
                  "media_queue_wait_s": 0.25}
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            writer = CampaignWriter(output, expected_requests=0, batch_rows=2)
            writer({"schema_version": "hbf-event-v1", "event_type": "counter",
                    "sequence": 1, "sim_time_s": 0.5, "replica_id": 0, "rank_id": 0,
                    "payload": {"status": "modeled", "source_id": "fixture",
                                "measurement_semantics": "cumulative_snapshot",
                                "counters": values}})
            writer.close(terminal_status="diagnostic")
            rows = pq.read_table(output / "counters.parquet").to_pylist()
            self.assertEqual(len(rows), 3)
            for row in rows:
                self.assertEqual(row["value"], float(values[row["name"]]))
                self.assertEqual(json.loads(row["payload_json"])["counters"], values)
            self.assertEqual(values["odd_integer_count"], 9007199254740993)

    def test_cumulative_snapshot_expands_to_named_counter_rows(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            writer = CampaignWriter(output, expected_requests=1)
            writer(event(1, "request_arrival", 0, 0.0, arrival_s=0.0,
                         requested_input_tokens=1, requested_output_tokens=1))
            writer({"schema_version": "hbf-event-v1", "event_type": "counter",
                    "sequence": 2, "sim_time_s": 0.5, "replica_id": 0, "rank_id": 0,
                    "payload": {"phase": "decode", "status": "modeled",
                                "source_id": "hbf-analytical-v1",
                                "measurement_semantics": "cumulative_snapshot",
                                "counters": {"hbf_read_bytes": 4096,
                                             "media_queue_wait_s": 0.25,
                                             "hbf_page_reads": 1}}})
            writer(event(3, "request_final", 0, 0.6, status="succeeded",
                         produced_output_tokens=1))
            writer.close(terminal_status="succeeded")
            rows = pq.read_table(output / "counters.parquet").to_pylist()
            original_snapshot = {
                "phase": "decode", "status": "modeled",
                "source_id": "hbf-analytical-v1",
                "measurement_semantics": "cumulative_snapshot",
                "counters": {"hbf_read_bytes": 4096,
                             "media_queue_wait_s": 0.25,
                             "hbf_page_reads": 1},
            }
            snapshot_bytes = json.dumps(
                original_snapshot, ensure_ascii=False, separators=(",", ":"),
                allow_nan=False,
            ).encode()
            self.assertEqual([row["payload_json"].encode() for row in rows],
                             [snapshot_bytes] * 3)
            values = {row["name"]: (row["value"], row["unit"]) for row in rows}
            self.assertEqual(values, {"hbf_read_bytes": (4096.0, "bytes"),
                                      "media_queue_wait_s": (0.25, "seconds"),
                                      "hbf_page_reads": (1.0, "count")})
            self.assertTrue(all(row["measurement_semantics"] == "cumulative_snapshot"
                                for row in rows))


if __name__ == "__main__":
    unittest.main()
