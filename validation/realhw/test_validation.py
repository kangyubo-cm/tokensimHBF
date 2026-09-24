import copy
import unittest
from pathlib import Path
import tempfile

from compare_real_sim import assess, summarize


def row(idx=0):
    return {"id": idx, "arrival": float(idx), "prefill_len": 32, "decode_len": 4,
            "ttft": 0.1, "tpot": 0.2, "e2e": 0.7}


class PairedValidationTest(unittest.TestCase):
    def test_identical_complete_run_passes_distribution_checks(self):
        rows = [row(i) for i in range(3)]
        result = summarize(rows, copy.deepcopy(rows))
        self.assertTrue(result["acceptance"]["passed"])
        self.assertEqual(result["e2e"]["cdf_ks"], 0)
        self.assertEqual(result["e2e"]["max"]["rel_err"], 0)

    def test_duplicate_ids_cannot_silently_overwrite_observations(self):
        with self.assertRaisesRegex(ValueError, "duplicate request id"):
            summarize([row()], [row(), row()])

    def test_failed_request_keeps_sample_incomplete(self):
        real = [row(0), {**row(1), "error": "disconnected", "ttft": None}]
        report = summarize(real, [row(0), row(1)])
        self.assertEqual(report["matched"], 1)
        self.assertEqual(report["sample_integrity"]["failed_real"], 1)
        self.assertFalse(report["acceptance"]["passed"])

    def test_matching_ids_with_different_lengths_cannot_pass(self):
        report = summarize([row()], [{**row(), "prefill_len": 64}])
        self.assertEqual(report["sample_integrity"]["length_mismatch_ids"], [0])
        self.assertFalse(report["acceptance"]["passed"])

    def test_throughput_uses_recorded_send_times(self):
        real = [{**row(0), "send_offset": 0.0, "e2e": 2.0},
                {**row(1), "send_offset": 10.0, "e2e": 2.0}]
        sim = [{**row(0), "e2e": 2.0}, {**row(1), "e2e": 2.0}]
        report = summarize(real, sim)
        self.assertAlmostEqual(report["output_tok_per_s"]["real"], 8 / 12)
        self.assertAlmostEqual(report["output_tok_per_s"]["sim"], 8 / 3)

    def test_tail_regression_is_not_hidden_by_a_good_mean(self):
        real = [row(i) for i in range(100)]
        sim = copy.deepcopy(real)
        sim[-1]["e2e"] = 1.4
        report = summarize(real, sim)
        self.assertLess(report["e2e"]["mean"]["rel_err"], 0.05)
        self.assertIn("e2e.max", report["acceptance"]["failed_checks"])

    def test_empty_overlap_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "no successful matched"):
            summarize([row(0)], [row(1)])


class ObservedArrivalTest(unittest.TestCase):
    def test_preserves_ids_and_failed_request_load_when_sends_reorder(self):
        from replay_alignment import observed_plan
        plan = [{"input_length": 32, "output_length": 4, "timestamp": 0.0},
                {"input_length": 32, "output_length": 4, "timestamp": 0.0}]
        real = [{**row(0), "send_offset": 0.2},
                {**row(1), "send_offset": 0.1, "error": "disconnected"}]
        aligned = observed_plan(plan, real)
        self.assertEqual([r["request_id"] for r in aligned], [0, 1])
        self.assertEqual([r["timestamp"] for r in aligned], [0.2, 0.1])

    def test_missing_send_cannot_silently_use_planned_time(self):
        from replay_alignment import observed_plan
        with self.assertRaisesRegex(ValueError, "observed send"):
            observed_plan([{"input_length": 32, "output_length": 4}], [row()])

    def test_plan_mismatch_rejected(self):
        from replay_alignment import observed_plan
        with self.assertRaisesRegex(ValueError, "planned lengths"):
            observed_plan([{"input_length": 64, "output_length": 4}], [{**row(), "send_offset": 0.1}])


class RuntimeCapacityTest(unittest.TestCase):
    def test_reads_capacity_from_the_actual_run_log(self):
        from runtime_evidence import capacity_from_log
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "server.log"
            path.write_text("block_size=16\nGPU KV cache size: 193,376 tokens\n")
            evidence = capacity_from_log(path)
            self.assertEqual(evidence["kv_blocks"], 12086)

    def test_wrong_memory_pool_cannot_pass_with_matching_timings(self):
        from runtime_evidence import capacity_alignment
        report = summarize([row()], [row()])
        report["runtime_capacity_alignment"] = capacity_alignment(
            {"kv_blocks": 12086, "block_size": 16},
            {"hardware_devices": {"fixture": {"rank0_memory": {"num_gpu_blocks": 11846, "block_size": 16}}}},
        )
        verdict = assess(report)
        self.assertFalse(verdict["passed"])
        self.assertIn("runtime.kv_capacity", verdict["failed_checks"])

    def test_ambiguous_log_does_not_select_a_convenient_capacity(self):
        from runtime_evidence import capacity_from_log
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "server.log"
            path.write_text("GPU KV cache size: 193,376 tokens\nGPU KV cache size: 189,536 tokens\n")
            with self.assertRaises(ValueError):
                capacity_from_log(path, 16)


class IndependentCalibrationTest(unittest.TestCase):
    def test_does_not_add_positive_overhead_when_steps_are_already_slow(self):
        from calibrate import independent_step_overhead
        value, evidence = independent_step_overhead(
            {"a": {"kind": "decode", "steps": 20, "real_ms": 24, "sim_ms": 24.2},
             "b": {"kind": "decode", "steps": 30, "real_ms": 30, "sim_ms": 30.1}},
            {"step_overhead_us": 0},
        )
        self.assertEqual(value, 0)
        self.assertLess(evidence["median_residual_us"], 0)

    def test_uses_residual_above_the_existing_baseline_and_excludes_prefill(self):
        from calibrate import independent_step_overhead
        value, _ = independent_step_overhead(
            {"a": {"kind": "decode", "steps": 20, "real_ms": 24.2, "sim_ms": 24},
             "b": {"kind": "packed", "steps": 30, "real_ms": 2000, "sim_ms": 1000}},
            {"step_overhead_us": 100},
        )
        self.assertAlmostEqual(value, 300)

    def test_missing_measured_decode_is_rejected(self):
        from calibrate import independent_step_overhead
        with self.assertRaises(ValueError):
            independent_step_overhead({}, {"step_overhead_us": 0})


if __name__ == "__main__":
    unittest.main()
