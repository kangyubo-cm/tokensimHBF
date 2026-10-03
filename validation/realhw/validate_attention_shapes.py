"""Validate recorded attention shapes and order permutations; never import as training data."""
import argparse
import json
from pathlib import Path
import random
import statistics
import sys
import time


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cases", type=Path, required=True)
    ap.add_argument("--protocol", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--collector-dir", required=True)
    ap.add_argument("--block-size", type=int, default=16)
    args = ap.parse_args()
    sys.path.insert(0, args.collector_dir)
    from collect_mixed_attention import AttentionHarness
    from common import environment_record
    import torch
    protocol = json.loads(args.protocol.read_text())
    g = protocol["geometry"]
    h = AttentionHarness(g["num_heads"], g["num_kv_heads"], g["head_dim"], args.block_size,
                         capture_max_seq_len=protocol["capture_max_seq_len"],
                         cuda_graph_sizes=tuple(protocol["cuda_graph_sizes"]))
    a = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
    start = time.perf_counter()
    while time.perf_counter() - start < 2:
        torch.mm(a, a)
        torch.cuda.synchronize()
    del a
    results = {"environment": environment_record(), "protocol": str(args.protocol),
               "purpose": "held-out validation only; measured workload shapes are not training data", "cases": []}
    for case in json.loads(args.cases.read_text()):
        lengths = case["contexts"]
        shuffled = list(lengths)
        random.Random(0).shuffle(shuffled)
        variants = {"recorded": lengths, "reversed": lengths[::-1], "shuffled": shuffled,
                    "uniform": [round(statistics.mean(lengths))] * len(lengths)}
        timings = {kind: [h.time_us(contexts, [1] * len(contexts), 12) for _ in range(3)]
                   for kind, contexts in variants.items()}
        row = {"label": case["label"], "batch": len(lengths), "contexts": lengths,
               "samples_us": timings, "median_us": {k: statistics.median(v) for k, v in timings.items()}}
        results["cases"].append(row)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=1) + "\n")
        print(row["label"], row["median_us"], flush=True)


if __name__ == "__main__":
    main()
