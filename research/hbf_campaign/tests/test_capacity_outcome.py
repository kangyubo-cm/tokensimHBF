"""The declared H100 capacity outcome only matches an actual pre-env capacity error."""
from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from research.hbf_campaign.capacity_outcome import (
    build_declaration, classify_expected_preflight, receipt_errors,
    verify_declared_inputs,
)


ConfigurationError = type("ConfigurationError", (Exception,), {"__module__": "TokenSim.errors"})


def raised_capacity_error(message: str) -> Exception:
    namespace = {"ConfigurationError": ConfigurationError, "message": message}
    source = "def validate_request_capacity():\n    raise ConfigurationError(message)\n"
    exec(compile(source, "/fixture/TokenSim/llm/llm_engine.py", "exec"), namespace)
    try:
        namespace["validate_request_capacity"]()
    except Exception as exc:
        return exc
    raise AssertionError("fixture did not raise")


class CapacityOutcomeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        cls.rows = [
            {"request_id": 40976, "source_index": 40976,
             "input_tokens": 79389, "output_tokens": 828, "total_tokens": 80217},
            {"request_id": 41813, "source_index": 41813,
             "input_tokens": 82770, "output_tokens": 778, "total_tokens": 83548},
            {"request_id": 42334, "source_index": 42334,
             "input_tokens": 86105, "output_tokens": 632, "total_tokens": 86737},
            {"request_id": 42811, "source_index": 42811,
             "input_tokens": 89286, "output_tokens": 682, "total_tokens": 89968},
        ]
        by_id = {row["request_id"]: row for row in cls.rows}
        cls.plan = cls.root / "traceA.jsonl"
        with cls.plan.open("w") as handle:
            for index in range(43058):
                row = by_id.get(index)
                handle.write(json.dumps({
                    "request_id": index,
                    "input_length": row["input_tokens"] if row else 1,
                    "output_length": row["output_tokens"] if row else 1,
                }) + "\n")
        plan_sha = hashlib.sha256(cls.plan.read_bytes()).hexdigest()
        cls.review = cls.root / "manager_review.json"
        cls.review.write_text(json.dumps({
            "status": "capacity_bound_confirmed_not_full_runtime_case_result",
            "platform": "H100", "model": "M7", "architecture": "A0",
            "trace_plan_sha256_reused": plan_sha,
            "reported_allocator_bound": 78912,
            "independently_located_oversized_requests": cls.rows,
        }) + "\n")
        cls.case = {
            "case_id": "h100-off-p3-m7-a0-tracea-q4",
            "model": {"id": "M7"}, "architecture": {"id": "A0", "platform": "H100"},
            "trace": {"id": "traceA", "plan_sha256": plan_sha, "request_count": 43058},
            "serving": {"prefix_cache": False, "target_qps_node": 4,
                        "block_tokens": 16, "total_gpus": 8},
            "code": {"commit": "1" * 40},
        }
        cls.case["expected_capacity_preflight"] = build_declaration(
            cls.case, review_content_file=cls.review,
        )

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_exact_original_request_and_rank_block_error_is_capacity_limited(self):
        self.assertEqual(verify_declared_inputs(self.case, self.plan), [])
        message = ("request 40976 cannot fit on prefill worker 0: "
                   "required_blocks=4962 (token=4962, state=0), "
                   "available_blocks=4932, prefill_len=79389, "
                   "decode_len=828, block_size=16")
        receipt = classify_expected_preflight(
            case=self.case, plan_file=self.plan,
            exception=raised_capacity_error(message), event_count=64,
            event_type_counts={"capability": 64}, result_file=None,
        )
        self.assertIsNotNone(receipt)
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            (output / "capacity_preflight.json").write_text(json.dumps(receipt))
            (output / "event_counts.json").write_text(
                json.dumps({"event_counts": {"capability": 64}}))
            self.assertEqual(receipt_errors(self.case, self.plan, output), [])

    def test_other_capacity_or_progress_cannot_be_reclassified(self):
        message = ("request 40976 cannot fit on prefill worker 0: "
                   "required_blocks=4962 (token=4962, state=0), "
                   "available_blocks=4931, prefill_len=79389, "
                   "decode_len=828, block_size=16")
        self.assertIsNone(classify_expected_preflight(
            case=self.case, plan_file=self.plan,
            exception=raised_capacity_error(message), event_count=0,
            event_type_counts={}, result_file=None,
        ))
        good = message.replace("available_blocks=4931", "available_blocks=4932")
        self.assertIsNone(classify_expected_preflight(
            case=self.case, plan_file=self.plan,
            exception=raised_capacity_error(good), event_count=1,
            event_type_counts={"step": 1}, result_file=None,
        ))


if __name__ == "__main__":
    unittest.main()
