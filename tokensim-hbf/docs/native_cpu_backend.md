# Optional exact CPU backend for hybrid inference simulation

This is an implementation optimization, not a new GPU/HBF mechanism. Current validation targets M1/M3, prefix-off, original A1/A2/A3 profiles. The Python reference remains available.

## Build and enable

Build for the interpreter that will run the simulation:

```sh
python build_cpu_kernels.py
TOKENSIM_CPU_LAYOUTS=1 TOKENSIM_CPU_KERNELS=1 python benchmark.py ...
```

A C compiler and matching CPython development headers are required; no NumPy C ABI, Numba, Cython, or GPU compiler is used. Build flags disable fast-math and fused multiply-add. The generated build record contains source and binary SHA256, Python version, and compiler command. Binaries are host/ABI artifacts and are not checked into Git. The campaign runner requires explicit per-case native source/binary binding before enabling the flags.

## Implemented paths

- Immutable fixed-stage/weight-wave layouts and per-layer expert descriptors are shared across equal rank geometries; dynamic budgets retain the reference arithmetic and wave order.
- Native weight-cache phases preserve ordered LRU hits, FIFO victim order, dirty writeback lists, byte capacity and occupancy peaks. Timing still follows the existing transfer/consume sequence; planning cache transitions is not modeled prefetch. Caches with entry-change callbacks use the reference path.
- Resident-only KV scans validate all prior tiles before mutation. A miss or invalid prior state falls back to the original checks. Prefix reuse/aliases disable the batched KV path.
- Cached primary-memory effects update existing contiguous float64/int64 accounting arrays in C. Relative service offsets, absolute completion, read/write serialization, resource counters and periodic journals are retained. Cold or unsupported effects use the reference path.
- The counter-based top-k routing stream is generated into one contiguous int64 array; collision retries and 64-bit wrapping are bit-identical to the NumPy reference.
- CPU-only block-to-embedding seed memoization is bounded and preserves anonymous trace address generation. It does not enable model prefix caching.
- CacheEntry uses slots; both transfer and primary effect memoization obey the configured bound.

## Validation contract

Compare reference and native model timing, per-rank counters, LRU state/order, dirty writeback, capacity, full request input/output counts and request latencies. Integer counters and router IDs must match exactly; floating comparisons use relative1e-9/absolute1e-12. CPU template-hit telemetry is excluded from science equality. A fast-path cache miss must not partially mutate state.

Tests: tests/test_cpu_kernels.py plus the existing hybrid-memory, memory-fabric, SSD, routing and lazy/reference checks. Paired profiling scripts/results live under research/campaigns/hbf_p1_static_v1/diagnostics/cpu_optimization_v1. Short CPU speed measurements are not full-trace completion-time guarantees or validation against real HBF. Prefix-on and other model families are outside this release's deployment scope.

Existing frozen workers do not pick up this implementation automatically. Any rollout must use a separate exact-code/binary-bound configuration and preserve previous output as historical evidence.
