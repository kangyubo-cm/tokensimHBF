# M2 restoration — deferred eight-case extension

M2 is restored to the TokenSimHBF formal research scope by the 2026-09-30 user amendment.

- Model: **Qwen3.5-397B-A17B-FP8**
- Parallelism: **TP8 × DP1 × PP1**
- Precision: mixed FP8
- Reference payload: **378.234 GiB**
- Cases: **A1/A3 × traceA/traceB/coder/thinking = 8**
- Execution order: **after the currently unfinished M5–M8 32-case set**
- The historical `FINAL56_MANIFEST.json` remains unchanged for provenance. This file extends the scope to 64 logical cases rather than rewriting history.

This is a restoration, not a new guessed model. The repository already contains the detailed M2 model YAML, PSLA, TP8 cluster configurations, and A1/A3 tensor-residency ledgers. The pre-existing M2 scientific definition is the source of truth. M1 may be used as the structural family reference, but aggregate weight scaling must not replace M2's existing tensor/component accounting.

## Scientific-output requirement

E2E/TTFT/TBT alone are insufficient. Every formal M2 case must preserve the same fine-grained observability contract used by the current campaign: request outcomes, dynamic batching, operator windows, memory-link/resource windows, counters, capability declarations, and the detailed storage/cache/HBM/HBF/SSD/H2F/fabric traffic needed to reconstruct intermediate memory behavior.

## Deadline priority

No M2 formal run may consume resources required by the current M5–M8 32-case deadline. M2 configs/code can be prepared and exact-gated now; its eight full traces start after the current 32 are terminal and preserved.

See `M2_DEFERRED_EXTENSION_20260930.json` and `SIMULATION_SEMANTICS_AND_OBSERVABILITY_CONTRACT_20260930.md`.
