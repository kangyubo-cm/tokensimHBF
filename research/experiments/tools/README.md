# Exact-science gate

Run before an optimized executor is allowed to replace a baseline:

```bash
python3 research/experiments/tools/exact_science_gate.py BASELINE_DIR CANDIDATE_DIR --report gate.json
```

The gate compares the scientific case projection, every required compact/raw scientific stream, and the scientific summary counters. It intentionally does **not** accept a match based only on E2E/TTFT/TBT.

Default floating tolerance is tight (`rtol=1e-10`, `atol=1e-11`). The only ignored keys are explicitly named executor-instrumentation counters for compiled-wave template bookkeeping. Additions to that allowlist require review; never add simulated cache, bytes, queue, bandwidth, service, stall, scheduling, or virtual-time fields.
