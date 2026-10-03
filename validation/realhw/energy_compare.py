#!/usr/bin/env python3
"""Measured vs simulated energy of a replay.

    python energy_compare.py runs/qwen3-8b/<plan> sim/<variant>/<plan>

Measured: trapezoidal integral of the nvidia-smi power samples between the
replay's first request and its last completion. Simulated: ``energy.total_j``
of the TokenSim result (steps at the modeled step power, idle time at idle
power) over the simulated makespan.
"""
import csv
import datetime
import json
import sys
from pathlib import Path


def measured(run: Path) -> tuple[float, float]:
    samples = []
    for row in csv.reader((run / "power.csv").open()):
        t = datetime.datetime.strptime(row[0].strip(), "%Y/%m/%d %H:%M:%S.%f").timestamp()
        samples.append((t, float(row[1])))
    start = float((run / "replay_start_epoch.txt").read_text()) + 1.0  # replay_vllm starts 1 s in
    real = [json.loads(l) for l in (run / "real.jsonl").read_text().splitlines() if l.strip()]
    end = start + max(r["send_offset"] + r["e2e"] for r in real)
    window = [(t, p) for t, p in samples if start <= t <= end]
    energy = sum((t2 - t1) * (p1 + p2) / 2 for (t1, p1), (t2, p2) in zip(window, window[1:]))
    return energy, end - start


def main() -> int:
    run, sim = Path(sys.argv[1]), Path(sys.argv[2])
    e_real, span_real = measured(run)
    result = json.loads(next(sim.glob("result_*.json")).read_text())
    e_sim, span_sim = result["energy"]["total_j"], result["duration"]
    print(f"{run.name:28s} energy real {e_real / 1e3:8.2f} kJ sim {e_sim / 1e3:8.2f} kJ ({(e_sim - e_real) / e_real * 100:+.2f}%) | "
          f"avg power real {e_real / span_real:6.1f} W sim {e_sim / span_sim:6.1f} W | makespan real {span_real:7.1f}s sim {span_sim:7.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
