from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from research.hbf_campaign.validate_result import validate_result
from research.hbf_campaign.writer import CampaignWriter


class ResultValidationTests(unittest.TestCase):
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
