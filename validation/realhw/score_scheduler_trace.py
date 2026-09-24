"""Score stable real scheduler batches with a selected compute model."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics

from step_bench_report import StepRequest, build_backend, REPO


def load_steps(path):
    config, rows = None, []
    for line in path.read_text().splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue  # A live snapshot may end in a partial buffered row.
        if row.get("type") == "config":
            config = row
        elif row.get("type") == "step":
            rows.append(row)
    return config, rows


def pure_decode(row):
    return row["requests"] and all(
        r["tokens"] == 1 and r["computed_before"] >= r["prompt"]
        for r in row["requests"]
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--trace", type=Path, required=True)
    ap.add_argument("--cluster", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--operator-backend", default=None)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    config, rows = load_steps(args.trace)
    backend = build_backend(REPO / args.cluster, args.model, "ragged", True, args.operator_backend)
    scored = []
    for i, row in enumerate(rows[:-2]):
        group = rows[i:i + 3]
        if not all(pure_decode(x) for x in group):
            continue
        ids = [{r["id"] for r in x["requests"]} for x in group]
        if ids[0] != ids[1] or ids[0] != ids[2]:
            continue
        # Async scheduling builds k+1 while k executes.
        actual = rows[i + 2]["t"] - rows[i + 1]["t"]
        if actual <= 0:
            continue
        requests = [StepRequest(1, r["computed_before"], 0, True) for r in row["requests"]]
        predicted = backend.estimate_step_latency(requests)
        contexts = [r["computed_before"] + 1 for r in row["requests"]]
        mean = statistics.mean(contexts)
        scored.append({
            "index": row["index"], "t": row["t"], "batch": len(contexts),
            "mean_context": mean, "cv": statistics.pstdev(contexts) / mean,
            "max_context": max(contexts), "actual_s": actual, "predicted_s": predicted,
            "rel_err": predicted / actual - 1, "waiting": row["waiting"],
            "components_us": backend.last_step["components_us"],
        })
    groups = defaultdict(list)
    for row in scored:
        bucket = next((n for n in (1, 2, 4, 8, 16, 32, 64, 128, 256) if row["batch"] <= n), 512)
        groups[bucket].append(row)
    summary = {}
    for bucket, data in sorted(groups.items()):
        actual = sum(r["actual_s"] for r in data)
        predicted = sum(r["predicted_s"] for r in data)
        summary[bucket] = {
            "steps": len(data), "rel_err": predicted / actual - 1,
            "median_rel_err": statistics.median(r["rel_err"] for r in data),
            "mean_context": statistics.mean(r["mean_context"] for r in data),
            "mean_cv": statistics.mean(r["cv"] for r in data),
        }
        print("B<=", bucket, "steps", len(data), "error%", round((predicted / actual - 1) * 100, 2),
              "median%", round(summary[bucket]["median_rel_err"] * 100, 2),
              "context", round(summary[bucket]["mean_context"]))
    args.out.write_text(json.dumps({
        "trace": str(args.trace), "runtime": config, "backend": backend.describe(),
        "groups": summary, "steps": scored,
    }, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
