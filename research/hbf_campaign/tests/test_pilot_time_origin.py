"""A declared pilot origin preserves strict formal arrival checks."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from research.hbf_campaign.run_case import _pilot_loader_time_origin
from research.hbf_campaign.validate_result import validate_result
from research.hbf_campaign.writer import CampaignWriter


class PilotTimeOriginTests(unittest.TestCase):
    @staticmethod
    def _events(output: Path, *, arrival_s: float) -> None:
        writer = CampaignWriter(output, expected_requests=1)
        writer({"schema_version": "hbf-event-v1", "event_type": "request_arrival",
                "sequence": 1, "sim_time_s": arrival_s,
                "replica_id": None, "rank_id": None,
                "payload": {"id": 60, "arrival_s": arrival_s,
                            "source_arrival_s": 20.668,
                            "session_root_id": 60,
                            "requested_input_tokens": 776,
                            "requested_output_tokens": 2}})
        writer({"schema_version": "hbf-event-v1", "event_type": "request_final",
                "sequence": 2, "sim_time_s": arrival_s + 0.2,
                "replica_id": 0, "rank_id": 0,
                "payload": {"id": 60, "status": "succeeded",
                            "first_scheduled_s": arrival_s,
                            "first_token_s": arrival_s + 0.1,
                            "completion_s": arrival_s + 0.2,
                            "ttft_s": 0.1, "tpot_s": 0.1, "e2e_s": 0.2,
                            "produced_output_tokens": 2}})
        writer.close(terminal_status="succeeded")

    def test_declared_plan_origin_passes_but_wrong_origin_arrival_and_formal_exception_fail(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            plan = root / "original_row.jsonl"
            plan.write_text(json.dumps({
                "request_id": 60, "timestamp": 30.900095277777776,
                "source_timestamp": 20.668, "session_root_id": 60,
                "input_length": 776, "output_length": 2,
            }) + "\n")
            pilot = {"loader_time_origin_s": 30.900095277777776,
                     "argv": ["--workload_type", "qwen_jsonl",
                              "--dataset_path", str(plan), "--request_count", "1"]}
            origin = _pilot_loader_time_origin(pilot, plan, 1)
            self.assertEqual(origin, 30.900095277777776)
            output = root / "correct"
            self._events(output, arrival_s=0.0)
            check = validate_result(output_dir=output, plan_file=plan,
                                    expected_requests=1, terminal_status="succeeded",
                                    pilot_loader_time_origin_s=origin)
            self.assertTrue(check["valid"], check["errors"])
            self.assertEqual(check["pilot_loader_time_origin_s"], origin)

            wrong_pilot = {**pilot, "loader_time_origin_s": 30.8}
            with self.assertRaisesRegex(ValueError, "differs from input plan minimum"):
                _pilot_loader_time_origin(wrong_pilot, plan, 1)
            wrong_offset = validate_result(output_dir=output, plan_file=plan,
                                           expected_requests=1, terminal_status="succeeded",
                                           pilot_loader_time_origin_s=30.8)
            self.assertIn("request 60 scaled arrival mismatch", wrong_offset["errors"])

            wrong_output = root / "wrong_arrival"
            self._events(wrong_output, arrival_s=1.0)
            wrong_arrival = validate_result(output_dir=wrong_output, plan_file=plan,
                                            expected_requests=1, terminal_status="succeeded",
                                            pilot_loader_time_origin_s=origin)
            self.assertIn("request 60 scaled arrival mismatch", wrong_arrival["errors"])

            formal_case = {"trace": {"input_tokens": 776, "output_tokens": 2},
                           "serving": {"max_active_per_replica": 256}}
            with self.assertRaisesRegex(ValueError, "formal case validation cannot use"):
                validate_result(output_dir=output, plan_file=plan, expected_requests=1,
                                terminal_status="succeeded", case=formal_case,
                                pilot_loader_time_origin_s=origin)
            strict_formal = validate_result(output_dir=output, plan_file=plan,
                                            expected_requests=1, terminal_status="failed",
                                            case=formal_case)
            self.assertIn("request 60 scaled arrival mismatch", strict_formal["errors"])


if __name__ == "__main__":
    unittest.main()
