#!/usr/bin/env python3
"""Run a case set against one TokenSim checkout and store the result JSONs.

usage: run_cases.py <repo_dir> <out_dir> {main,hbf,generic_hbf} [case ...]
"""
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cases import GENERIC_HBF_CASES, HBF_CASES, MAIN_CASES, TRACE_A  # noqa: E402


def main() -> int:
    repo, out, which = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), sys.argv[3]
    cases = {"main": MAIN_CASES, "hbf": HBF_CASES, "generic_hbf": GENERIC_HBF_CASES}[which]
    selected = sys.argv[4:] or list(cases)
    python = sys.executable
    env = dict(os.environ, PYTHONWARNINGS="ignore", MPLCONFIGDIR=str(out / ".mpl"))
    failures = 0
    for name in selected:
        args = cases[name]
        if str(TRACE_A) in args and not TRACE_A.exists():
            print(f"[skip] {name}: trace missing")
            continue
        case_dir = out / name
        case_dir.mkdir(parents=True, exist_ok=True)
        start = time.time()
        proc = subprocess.run(
            [python, "benchmark.py", *args, "--results_path", str(case_dir)],
            cwd=repo, env=env, capture_output=True, text=True,
        )
        (case_dir / "stdout.txt").write_text(proc.stdout)
        (case_dir / "stderr.txt").write_text(proc.stderr)
        status = "ok" if proc.returncode == 0 else f"FAIL({proc.returncode})"
        failures += proc.returncode != 0
        print(f"[{status}] {name} {time.time() - start:.1f}s")
        if proc.returncode != 0:
            print(proc.stderr[-2000:])
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
