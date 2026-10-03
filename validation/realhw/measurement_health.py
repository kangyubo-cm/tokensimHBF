"""Read-only GPU/host telemetry and evidence-aware benchmark summaries.

Missing clock-event reasons stay unknown. Neither a low clock nor a high
temperature alone is labeled thermal throttling; idle clock changes are normal.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import platform
import re
import signal
import statistics
import subprocess
import time
import xml.etree.ElementTree as ET


def number(value):
    match = re.match(r"^\s*(-?\d+(?:\.\d+)?)", str(value))
    result = float(match.group(1)) if match else None
    return result if result is not None and math.isfinite(result) else None


def parse_gpu_xml(text):
    root = ET.fromstring(text)
    rows = []
    for gpu in root.findall("gpu"):
        def numeric(*paths):
            return next((v for path in paths if (v := number(gpu.findtext(path))) is not None), None)
        reasons = {}
        for parent in ("clocks_event_reasons", "clocks_throttle_reasons"):
            for elem in gpu.findall(parent + "/*"):
                key = re.sub(r"^clocks_(?:event|throttle)_reason_", "", elem.tag)
                state = (elem.text or "").strip().lower()
                reasons[key] = True if state == "active" else False if state == "not active" else None
        temperatures = {e.tag: number(e.text) for e in gpu.findall("temperature/*")}
        rows.append({
            "gpu_id": gpu.get("id"), "uuid": gpu.findtext("uuid"),
            "name": gpu.findtext("product_name"), "driver": root.findtext("driver_version"),
            "pstate": gpu.findtext("performance_state"),
            "sm_mhz": numeric("clocks/sm_clock"), "memory_mhz": numeric("clocks/mem_clock"),
            "utilization_percent": numeric("utilization/gpu_util"),
            "power_w": numeric("gpu_power_readings/instant_power_draw", "gpu_power_readings/power_draw", "power_readings/power_draw"),
            "power_limit_w": numeric("gpu_power_readings/current_power_limit", "gpu_power_readings/power_limit", "power_readings/power_limit"),
            "temperatures_c": temperatures, "clock_event_reasons": reasons,
            "processes": [{child.tag: child.text for child in p}
                          for p in gpu.findall("processes/process_info")],
        })
    return rows


def limiting_status(rows, keys):
    observations = [r.get("clock_event_reasons", {}).get(key) for r in rows for key in keys]
    known = [v for v in observations if isinstance(v, bool)]
    status = ("observed" if any(known) else "unknown" if not known
              else "partially_recorded_no_event_observed" if len(known) < len(observations)
              else "not_observed_in_samples")
    return {"status": status,
            "active_observations": sum(known), "known_observations": len(known),
            "unknown_observations": len(observations) - len(known)}


def distribution(values):
    values = sorted(v for v in values if v is not None)
    if not values:
        return None
    def pct(q):
        k = (len(values) - 1) * q
        lo = int(k)
        return values[lo] + (values[min(lo + 1, len(values) - 1)] - values[lo]) * (k - lo)
    return {"min": values[0], "p05": pct(.05), "median": pct(.5), "p95": pct(.95),
            "max": values[-1], "mean": statistics.mean(values)}


def legacy_snapshot(path):
    if not path.exists():
        return []
    with path.open() as handle:
        rows = []
        for row in csv.DictReader(handle):
            clean = {k.strip().split(" [")[0]: v.strip() for k, v in row.items() if k and v}
            if "temperature.gpu" in clean:
                rows.append({"name": clean.get("name"), "temperature_c": number(clean["temperature.gpu"]),
                             "sm_mhz": number(clean.get("clocks.current.sm")),
                             "memory_mhz": number(clean.get("clocks.current.memory")),
                             "power_w": number(clean.get("power.draw"))})
    return rows


def summarize_run(run):
    run = Path(run)
    rows, errors = [], []
    telemetry = run / "health.jsonl"
    mode = "full_telemetry" if telemetry.exists() else "legacy_power_only"
    if telemetry.exists():
        for line in telemetry.read_text().splitlines():
            try:
                frame = json.loads(line)
                rows.extend(frame.get("gpus", []))
                if frame.get("error"):
                    errors.append(frame["error"])
            except (ValueError, TypeError):
                errors.append("malformed telemetry frame")
    elif (run / "power.csv").exists():
        with (run / "power.csv").open() as handle:
            for line in csv.reader(handle):
                if len(line) != 6:
                    errors.append("unrecognized legacy power row")
                    continue
                power, utilization, _, sm, mem = [number(v) for v in line[1:]]
                if utilization is None or sm is None:
                    errors.append("invalid legacy power row")
                    continue
                rows.append({"power_w": power, "utilization_percent": utilization,
                             "sm_mhz": sm, "memory_mhz": mem})
    else:
        mode = "snapshots_only"
    ids = {r.get("uuid") or r.get("gpu_id") for r in rows if r.get("uuid") or r.get("gpu_id")}
    active = [r for r in rows if (r.get("utilization_percent") or 0) >= 90]
    thermal = limiting_status(rows, ("sw_thermal_slowdown", "hw_thermal_slowdown"))
    power = limiting_status(rows, ("sw_power_cap", "hw_power_brake_slowdown"))
    warnings = []
    if not rows:
        warnings.append("continuous_telemetry_missing")
    if thermal["status"] == "unknown":
        warnings.append("thermal_limiting_not_recorded")
    if power["status"] == "unknown":
        warnings.append("power_limiting_not_recorded")
    if thermal["unknown_observations"] and thermal["known_observations"]:
        warnings.append("thermal_reason_coverage_incomplete")
    if power["unknown_observations"] and power["known_observations"]:
        warnings.append("power_reason_coverage_incomplete")
    if errors:
        warnings.append("telemetry_collection_errors")
    if thermal["status"] == "observed":
        warnings.append("thermal_limiting_observed")
    if power["status"] == "observed":
        warnings.append("power_limiting_observed")
    if len(ids) > 1:
        warnings.append("multiple_gpus_pooled_review_per_device_raw_samples")
    return {"run": str(run), "mode": mode, "samples": len(rows), "busy_samples_util_ge_90": len(active),
            "busy_sm_mhz": distribution([r.get("sm_mhz") for r in active]),
            "busy_memory_mhz": distribution([r.get("memory_mhz") for r in active]),
            "busy_power_w": distribution([r.get("power_w") for r in active]),
            "temperature_c": distribution([r.get("temperatures_c", {}).get("gpu_temp") for r in rows]),
            "before": legacy_snapshot(run / "gpu_before.csv"), "after": legacy_snapshot(run / "gpu_after.csv"),
            "thermal_limiting": thermal, "power_limiting": power,
            "warnings": warnings, "collection_errors": errors,
            "qualification": "Measured on this recorded environment, not an error-free or cross-machine ground truth.",
            "note": "Clock variation alone is not proof of thermal slowdown. Absence in sampled flags is not proof of absence between samples. No samples are filtered from latency comparisons."}


def collect(smi, out, interval, samples=None):
    out.mkdir(parents=True, exist_ok=True)
    host = {"platform": platform.platform(), "python": platform.python_version(),
            "cpu_count": os.cpu_count()}
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        match = re.search(r"^model name\s*:\s*(.+)$", cpuinfo.read_text(), re.MULTILINE)
        host["cpu_model"] = match.group(1) if match else None
    governor = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
    try:
        host["cpu0_governor"] = governor.read_text().strip()
    except OSError:
        host["cpu0_governor"] = None
    (out / "host_environment.json").write_text(json.dumps(host, indent=2) + "\n")
    stopping = False
    def stop(*_):
        nonlocal stopping
        stopping = True
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    last_xml = None
    start = time.monotonic()
    count = 0
    with (out / "health.jsonl").open("w", buffering=1) as handle:
        while not stopping and (samples is None or count < samples):
            stamp = time.monotonic()
            frame = {"epoch": time.time(), "elapsed_s": stamp - start,
                     "cpu_count": os.cpu_count(),
                     "cpu_affinity_count": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
                     "host_loadavg": os.getloadavg() if hasattr(os, "getloadavg") else None}
            try:
                result = subprocess.run([smi, "-q", "-x"], text=True, capture_output=True, timeout=5)
                if result.returncode:
                    frame["error"] = result.stderr.strip() or result.stdout.strip()
                else:
                    frame["gpus"] = parse_gpu_xml(result.stdout)
                    if last_xml is None:
                        (out / "gpu_environment_start.xml").write_text(result.stdout)
                    last_xml = result.stdout
            except (OSError, subprocess.TimeoutExpired, ET.ParseError) as exc:
                frame["error"] = str(exc)
            frame["collection_duration_s"] = time.monotonic() - stamp
            handle.write(json.dumps(frame) + "\n")
            count += 1
            if not stopping and (samples is None or count < samples):
                time.sleep(max(0.0, interval - frame["collection_duration_s"]))
    if last_xml:
        (out / "gpu_environment_end.xml").write_text(last_xml)
    return last_xml is not None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--smi", default="nvidia-smi")
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--interval", type=float, default=1.0)
    c.add_argument("--samples", type=int)
    s = sub.add_parser("summarize")
    s.add_argument("--run", type=Path, required=True)
    s.add_argument("--out", type=Path)
    args = ap.parse_args()
    if args.command == "collect":
        if args.interval <= 0 or (args.samples is not None and args.samples < 1):
            ap.error("interval and samples must be positive")
        return 0 if collect(args.smi, args.out, args.interval, args.samples) else 1
    else:
        report = summarize_run(args.run)
        (args.out or args.run / "measurement_health.json").write_text(json.dumps(report, indent=2) + "\n")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
