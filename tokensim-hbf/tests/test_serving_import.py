import unittest
from scripts.collect.import_serving_attention import replace_measured_regions, unsplit_wave_partition


class ServingImportTest(unittest.TestCase):
    def test_older_points_between_new_measurements_are_removed(self):
        rows = [{"dtype": "bf16", "batch_size": 4, "context_len": n} for n in [64, 128, 256, 512, 1024]]
        new = [{"batch_size": 4, "context_len": 128}, {"batch_size": 4, "context_len": 512}]
        self.assertEqual([r["context_len"] for r in replace_measured_regions(rows, {"dtype": "bf16"}, new)], [64, 1024])

    def test_other_geometry_and_batch_are_preserved(self):
        rows = [{"dtype": "fp16", "batch_size": 4, "context_len": 256},
                {"dtype": "bf16", "batch_size": 8, "context_len": 256}]
        new = [{"batch_size": 4, "context_len": 128}, {"batch_size": 4, "context_len": 512}]
        self.assertEqual(replace_measured_regions(rows, {"dtype": "bf16"}, new), rows)

    def test_unsplit_ratios_do_not_cross_active_grid_wave_jumps(self):
        data = {"num_sms": 84, "geometry": {"num_heads": 32, "num_kv_heads": 8},
                "heuristic_source": "https://github.com/Dao-AILab/flash-attention/",
                "batch_regimes": {"16": "split5", "21": "split1", "22": "split1", "31": "split1", "32": "split1"},
                "ragged": [{"batch": 21, "regime": "split1"}, {"batch": 22, "regime": "split1"}]}
        groups, rows = unsplit_wave_partition(data)
        self.assertEqual(groups["16"], "split5")
        self.assertNotEqual(groups["21"], groups["22"])
        self.assertEqual(groups["22"], groups["31"])
        self.assertNotEqual(groups["31"], groups["32"])
        self.assertEqual(rows[1]["refined_regime"], groups["22"])
        self.assertEqual(rows[1]["regime"], "split1")
        # The boundary derives from device geometry, not a model/GPU name.
        data["num_sms"] = 108
        self.assertEqual(*[unsplit_wave_partition(data)[0][b] for b in ("21", "22")])


if __name__ == "__main__":
    unittest.main()
