#!/usr/bin/env python3
"""Independent bimodal decode shapes; no request IDs or workload target values."""
import argparse
import json
from pathlib import Path
import random
import statistics
import time

from collect_mixed_attention import AttentionHarness, ints
from common import environment_record


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--protocol", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--batches", required=True)
    ap.add_argument("--means", default="2048,6144,10240")
    ap.add_argument("--block-size", type=int, default=16)
    args = ap.parse_args()
    import torch
    protocol = json.loads(args.protocol.read_text())
    g = protocol["geometry"]
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    if sms != protocol["num_sms"]:
        raise ValueError("device SM geometry differs from the recorded serving protocol")
    h = AttentionHarness(g["num_heads"], g["num_kv_heads"], g["head_dim"], args.block_size,
                         capture_max_seq_len=protocol["capture_max_seq_len"],
                         cuda_graph_sizes=tuple(protocol["cuda_graph_sizes"]))
    a = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
    started = time.perf_counter()
    while time.perf_counter() - started < 2:
        torch.mm(a, a)
        torch.cuda.synchronize()
    del a
    result = {k: protocol[k] for k in ("geometry", "num_sms", "cuda_graph_sizes", "capture_max_seq_len",
                                      "heuristic_source", "batch_regimes")}
    result.update({"environment": environment_record(), "uniform": [], "ragged": [], "failures": [],
                   "sampling_family": "independent_bimodal", "block_size": args.block_size})
    for batch in ints(args.batches):
        for mean in ints(args.means):
            for fraction in (.125, .25, .5, .75):
                count = max(1, round(batch * fraction))
                for spread in (2, 4, 8):
                    low = mean * batch / (batch - count + spread * count)
                    values = [round(low)] * (batch - count) + [min(protocol["capture_max_seq_len"], round(low * spread))] * count
                    actual_mean = statistics.mean(values)
                    for repeat in (0, 1):
                        lengths = list(values)
                        random.Random(batch * 100000 + mean * 10 + round(fraction * 100) + spread + repeat).shuffle(lengths)
                        try:
                            sample_start = time.time()
                            ragged = h.time_us(lengths, [1] * batch, 8)
                            uniform = h.time_us([round(actual_mean)] * batch, [1] * batch, 8)
                            if h.last_shape["flash_attention_version"] != 2:
                                raise ValueError("the supplied split/wave protocol requires FlashAttention 2")
                            result["ragged"].append({"batch": batch, "mean_context": actual_mean,
                                "max_context": max(lengths), "cv": statistics.pstdev(lengths) / actual_mean,
                                "ratio": ragged / uniform, "ragged_us": ragged, "uniform_us": uniform,
                                "regime": protocol["batch_regimes"][str(batch)], "repeat": repeat,
                                "family": "bimodal", "fraction": fraction, "spread": spread,
                                "sample_start_epoch": sample_start, "sample_end_epoch": time.time(),
                                "contexts": lengths})
                        except RuntimeError as exc:
                            result["failures"].append({"batch": batch, "mean": mean, "error": str(exc)})
                            torch.cuda.empty_cache()
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=1) + "\n")
        print("batch", batch, "samples", len(result["ragged"]), "failures", len(result["failures"]), flush=True)
    return 1 if result["failures"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
