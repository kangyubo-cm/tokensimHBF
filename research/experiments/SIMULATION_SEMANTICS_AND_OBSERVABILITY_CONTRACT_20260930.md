# Simulation-semantics and observability contract — 2026-09-30

The 48-hour acceleration work is an **executor optimization problem**, not a change to the simulated architecture.

## Invariant simulated world

The following are scientific state and must remain invariant across an accelerated attempt and its baseline: request arrivals/order/lengths; scheduling and batch membership; prefill/decode phase behavior; TP/DP/fabric semantics; MoE routing; tensor sizes and precision; KV/GDN/conv state; HBM/HBF/SSD placement; page rounding; cache admission/eviction and hit/miss outcomes; resource queues and contention; bandwidth/latency/service-time models; physical/logical bytes; stalls; virtual timestamps and event ordering.

An executor change is acceptable only if it preserves those outcomes.

## Required outputs

Aggregate E2E/TTFT/TBT/TPOT are necessary but not sufficient. Preserve and validate:

- per-request final records;
- dynamic-batch windows;
- operator windows by phase/rank/kind;
- memory-link/resource windows by resource/tensor/phase/rank;
- counter windows and node/rank counter sums;
- capability records;
- logical weight/expert/state/KV/embedding/conv-state traffic;
- physical page read/write traffic;
- H2F traffic, HBM/HBF/SSD/fabric utilization and queue/stall observables;
- cache hits/misses/dirty writebacks and other architecture-specific counters.

Raw scientific streams remain authoritative and must be archived immutably with SHA256/source provenance.

## Allowed acceleration

Host-process parallelism, correct CPU/core affinity, native/C++ implementations, exact compiled-wave replay, reduced Python/envelope/serialization overhead, faster merge/checksum/postcheck, and elimination of duplicate attempts are allowed.

No speedup may be claimed if it obtains wall-time reduction by dropping/coarsening scientific events, changing simulated resource contention, skipping cache/storage operations, reducing modeled ranks/layers/tokens, altering routing, or changing the workload.

## Gate

Before replacing an in-progress or queued executor, compare the candidate against the same bounded workload. Scientific JSONL streams/counters must match exactly except explicitly documented execution-only instrumentation and numerically negligible floating-point roundoff. A candidate that is exact but slower is rejected.
