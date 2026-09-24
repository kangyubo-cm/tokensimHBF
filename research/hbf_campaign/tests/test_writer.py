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


if __name__ == "__main__":
    unittest.main()
