"""Diagnostic perturbation of step time, never a calibrated prediction.

Replays an existing execution manifest with a uniform relative timing error to
measure how strongly queueing amplifies it. Output is explicitly diagnostic;
the multiplier is not a runtime option and must not be selected to hit a target.
"""
import argparse
import json
import os
from pathlib import Path
import runpy
import sys


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--scale", type=float, required=True)
    args = ap.parse_args()
    if args.scale <= 0:
        ap.error("scale must be positive")
    manifest = json.loads(args.manifest.read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    repo = manifest["working_directory"]
    command = list(manifest["command"])
    index = command.index("--results_path") + 1
    command[index] = str(args.out.resolve())
    os.chdir(repo)
    sys.path.insert(0, repo)
    from TokenSim.llm.llm_engine import LLMWorker
    original = LLMWorker.dynamic_batch
    def perturbed(worker, requests):
        return original(worker, requests) * args.scale
    LLMWorker.dynamic_batch = perturbed
    (args.out / "diagnostic.json").write_text(json.dumps({
        "kind": "step_time_sensitivity_only", "scale": args.scale,
        "manifest": str(args.manifest.resolve()),
        "note": "Not a fitted correction; kernel cost/energy counters are unscaled and not valid for this diagnostic.",
    }, indent=2) + "\n")
    sys.argv = command[1:]
    runpy.run_path(command[1], run_name="__main__")


if __name__ == "__main__":
    main()
