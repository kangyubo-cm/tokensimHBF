import copy
import unittest
import statistics

from TokenSim.errors import ConfigurationError
from TokenSim.operator_data.ragged import RaggedAttentionProfile
from TokenSim.operator_data.lookup import LookupPolicy, OperatorLookup
from TokenSim.operator_data.package import OperatorDataPackage, PackageMeta, SourceRecord


class RaggedProfileTest(unittest.TestCase):
    def setUp(self):
        self.data = {
            "schema_version": 1, "source_id": "fixture", "geometry": {"num_heads": 4},
            "feature_weights": [1, 1, 1, 1], "neighbors": 1, "distance_epsilon": 0.01,
            "quantization": [1, 1, 0.01, 0.01],
            "measurements": [
                {"batch": 2, "mean_context": 200, "max_context": 300, "cv": 0.5, "ratio": 1.2},
                {"batch": 4, "mean_context": 400, "max_context": 800, "cv": 0.8, "ratio": 1.3},
            ],
        }

    def test_measurement_applies_to_declared_geometry(self):
        profile = RaggedAttentionProfile(self.data)
        value, status = profile.factor([100, 300], {"num_heads": 4})
        self.assertAlmostEqual(value, 1.2)
        self.assertEqual(status, "measured_interpolation")

    def test_other_geometry_cannot_borrow_the_correction(self):
        self.assertEqual(RaggedAttentionProfile(self.data).factor([100, 300], {"num_heads": 8}),
                         (1.0, "geometry_mismatch"))

    def test_no_extrapolation_beyond_measured_contexts(self):
        self.assertEqual(RaggedAttentionProfile(self.data).factor([100, 900], {"num_heads": 4}),
                         (1.0, "outside_measured_domain"))

    def test_uniform_batch_does_not_receive_a_ragged_penalty(self):
        self.assertEqual(RaggedAttentionProfile(self.data).factor([200, 200], {"num_heads": 4}),
                         (1.0, "uniform"))

    def test_invalid_profile_rejected(self):
        data = copy.deepcopy(self.data)
        data["feature_weights"] = [0, 1, 1, 1]
        with self.assertRaises(ConfigurationError):
            RaggedAttentionProfile(data)

    def test_kernel_regimes_are_not_blended(self):
        data = copy.deepcopy(self.data)
        left, right = [100, 300] * 8, [100, 300] * 8 + [200]
        data["neighbors"] = 4
        data["batch_regimes"] = {"16": "split", "17": "unsplit"}
        data["measurements"] = [
            {"batch": len(values), "mean_context": statistics.mean(values),
             "max_context": max(values), "cv": statistics.pstdev(values) / statistics.mean(values),
             "ratio": ratio, "regime": regime}
            for values, ratio, regime in [(left, 1.0, "split"), (right, 1.5, "unsplit")]
        ]
        value, status = RaggedAttentionProfile(data).factor(right, {"num_heads": 4})
        self.assertAlmostEqual(value, 1.5)
        self.assertEqual(status, "measured_interpolation")

    def test_measured_refinement_is_used_without_crossing_its_boundary(self):
        data = copy.deepcopy(self.data)
        data["neighbors"] = 2
        data["refined_batch_regimes"] = {"2": "first_wave"}
        data["measurements"][0]["refined_regime"] = "first_wave"
        data["measurements"][1]["refined_regime"] = "second_wave"
        value, status = RaggedAttentionProfile(data).factor([100, 300], {"num_heads": 4})
        self.assertAlmostEqual(value, 1.2)
        self.assertEqual(status, "measured_refined_interpolation")

    def test_missing_refinement_retains_measured_coarse_penalty(self):
        data = copy.deepcopy(self.data)
        data["refined_batch_regimes"] = {"2": "unmeasured_wave"}
        value, status = RaggedAttentionProfile(data).factor([100, 300], {"num_heads": 4})
        self.assertAlmostEqual(value, 1.2)
        self.assertEqual(status, "measured_coarse_interpolation")

    def test_shape_outside_refinement_can_still_use_the_original_domain(self):
        data = copy.deepcopy(self.data)
        data["refined_batch_regimes"] = {"2": "narrow"}
        data["measurements"][1]["refined_regime"] = "narrow"
        value, status = RaggedAttentionProfile(data).factor([100, 300], {"num_heads": 4})
        self.assertAlmostEqual(value, 1.2)
        self.assertEqual(status, "measured_coarse_interpolation")


class LinearInterpolationPolicyTest(unittest.TestCase):
    def test_linear_policy_preserves_an_affine_work_cost(self):
        source = SourceRecord(source_id="fixture", grade="A", method="measured")
        meta = PackageMeta(dataset_version="fixture", device_id="test", backend="test", sources={"fixture": source})
        package = OperatorDataPackage.from_rows(meta, {"gemm": [
            {"dtype": "bf16", "m": m, "n": 16, "k": 16, "latency_us": float(10 * m), "source_id": "fixture"}
            for m in (1, 4)
        ]})
        key = {"dtype": "bf16", "m": 2, "n": 16, "k": 16}
        self.assertAlmostEqual(OperatorLookup(package, LookupPolicy(axis_scale_override="linear")).lookup("gemm", key).latency_us, 20.0)
        # The schema default is deliberately unchanged for baseline compatibility.
        self.assertAlmostEqual(OperatorLookup(package).lookup("gemm", key).latency_us, 25.0)
        attention_only = LookupPolicy(axis_scale_override={"generation_attention": "linear"})
        self.assertAlmostEqual(OperatorLookup(package, attention_only).lookup("gemm", key).latency_us, 25.0)

    def test_invalid_axis_override_rejected(self):
        with self.assertRaises(ValueError):
            LookupPolicy(axis_scale_override="unknown")


if __name__ == "__main__":
    unittest.main()
