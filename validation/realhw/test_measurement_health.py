import json
from pathlib import Path
import tempfile
import unittest

from measurement_health import limiting_status, number, parse_gpu_xml, summarize_run


class MeasurementHealthTest(unittest.TestCase):
    def test_idle_low_clock_is_not_thermal_throttling(self):
        rows = parse_gpu_xml("""<nvidia_smi_log><gpu id="0"><clocks><sm_clock>210 MHz</sm_clock></clocks>
          <clocks_throttle_reasons><clocks_throttle_reason_gpu_idle>Active</clocks_throttle_reason_gpu_idle>
          <clocks_throttle_reason_sw_thermal_slowdown>Not Active</clocks_throttle_reason_sw_thermal_slowdown>
          </clocks_throttle_reasons></gpu></nvidia_smi_log>""")
        self.assertEqual(rows[0]["sm_mhz"], 210)
        self.assertEqual(limiting_status(rows, ["sw_thermal_slowdown"])["status"], "not_observed_in_samples")

    def test_new_reason_names_and_unavailable_sensor_values(self):
        rows = parse_gpu_xml("""<nvidia_smi_log><gpu id="0"><temperature><gpu_temp>86 C</gpu_temp>
          <memory_temp>N/A</memory_temp></temperature><gpu_power_readings>
          <instant_power_draw>299.4 W</instant_power_draw><current_power_limit>300 W</current_power_limit>
          </gpu_power_readings><clocks_event_reasons>
          <clocks_event_reason_sw_thermal_slowdown>Active</clocks_event_reason_sw_thermal_slowdown>
          <clocks_event_reason_sw_power_cap>Active</clocks_event_reason_sw_power_cap>
          </clocks_event_reasons></gpu></nvidia_smi_log>""")
        self.assertEqual(rows[0]["power_limit_w"], 300)
        self.assertIsNone(rows[0]["temperatures_c"]["memory_temp"])
        self.assertEqual(limiting_status(rows, ["sw_thermal_slowdown"])["status"], "observed")
        self.assertIsNone(number("[Not Supported]"))

    def test_legacy_frequency_variation_remains_unknown_not_clean(self):
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            (run / "power.csv").write_text("t, 299, 99, 80, 1455, 7601\nt, 290, 99, 80, 1770, 7601\n")
            report = summarize_run(run)
            self.assertEqual(report["thermal_limiting"]["status"], "unknown")
            self.assertEqual(report["busy_sm_mhz"]["min"], 1455)
            self.assertEqual(report["busy_sm_mhz"]["max"], 1770)

    def test_high_end_snapshot_does_not_prove_a_thermal_reason(self):
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            (run / "gpu_after.csv").write_text("name, temperature.gpu, power.draw [W]\nfixture, 86, 289 W\n")
            report = summarize_run(run)
            self.assertEqual(report["after"][0]["temperature_c"], 86)
            self.assertEqual(report["thermal_limiting"]["status"], "unknown")
            self.assertIn("continuous_telemetry_missing", report["warnings"])

    def test_monitor_error_is_not_reported_as_a_clean_measurement(self):
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            (run / "health.jsonl").write_text(json.dumps({"error": "NVML unavailable"}) + "\n")
            report = summarize_run(run)
            self.assertIn("telemetry_collection_errors", report["warnings"])
            self.assertEqual(report["power_limiting"]["status"], "unknown")

    def test_a_missing_reason_remains_explicit_when_another_is_inactive(self):
        result = limiting_status([{"clock_event_reasons": {"sw_thermal_slowdown": False}}],
                                 ["sw_thermal_slowdown", "hw_thermal_slowdown"])
        self.assertEqual(result["status"], "partially_recorded_no_event_observed")
        self.assertEqual(result["unknown_observations"], 1)


if __name__ == "__main__":
    unittest.main()
