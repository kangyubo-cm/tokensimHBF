# HBF Final-56 Research Workspace

This directory is the canonical index for the formal HBF research campaign.

## Branch roles

- `main`: stable TokenSim/HBF simulator baseline.
- `research`: the single long-lived research branch after legacy `research/*` branches are retired.
- Until the Git ref namespace is cleaned up, this content is staged on `research/hbf-micro-foundation`, the current canonical research line.

A scientific experiment is identified by **model × architecture × trace**. Executor changes such as CPU-native, DP bundle, rank-process, restart, cache optimization, or host migration do **not** create a new scientific experiment if the scientific configuration remains identical.

## Formal scope: 56 logical cases

The final campaign is:

`7 models × 2 architectures × 4 traces = 56 cases`

M2 is intentionally excluded from this formal 56-case scope.

### Models

| ID | Model | Parallelism | Precision |
| --- | --- | --- | --- |
| M1 | Qwen3.5-35B-A3B-FP8 | TP2 × DP4 | mixed FP8 |
| M3 | Kimi-Linear-48B-A3B-Instruct | TP2 × DP4 | BF16 weights; separately typed recurrent state |
| M4 | NVlabs GatedDeltaNet-2 1.3B | TP1 × DP8 | BF16 weights; FP32 recurrent state |
| M5 | DeepSeek-V4-Flash | TP4 × DP2 | module-specific FP4/FP8/BF16 |
| M6 | DeepSeek-V4.1-Flash | TP8 × DP1 | module-specific mixed precision; Engram separate |
| M7 | Kimi-K2.7-Code | TP8 × DP1 | module-specific INT4/BF16 |
| M8 | Llama-3.1-405B-FP8 | TP8 × DP1 | module-specific FP8/BF16/F32 |

### Architectures

- **A1 — B200 + HBM + PCIe SSD**: SSD backing with causal HBM cache, no host-DRAM cache.
- **A3 — B200 + H3 HBM + HBF**: HBM near-cache with HBF backing through the modeled H2F path and finite controller SRAM.

Both architectures use the same eight-endpoint research fabric and eight total GPUs per logical experiment.

### Traces

- `traceA`
- `traceB`
- `coder`
- `thinking`

All formal cases are prefix-cache off, open-loop, target 4 QPS/node, and preserve the full trace request/order/length semantics.

## Canonical result layout

```text
research/experiments/
  FINAL56_MANIFEST.json
  STATUS_20260929.md
  results/
    M1/
      A1/
        traceA/
        traceB/
        coder/
        thinking/
      A3/
        ...
    M3/
    M4/
    M5/
    M6/
    M7/
    M8/
```

Each logical case directory should expose a stable research-facing view:

```text
case.json
status.json
summary.json
provenance.json
raw_manifest.json
metrics/
```

Executor-specific evidence belongs under provenance/attempt history, not as a second logical case.

## Raw-data policy

Full output streams are much larger than normal Git objects: individual `memory_link_windows.jsonl` files can exceed hundreds of MB and a completed model group can occupy multiple GB. Therefore:

1. Case definitions, status, summaries, compact metrics, reviews, provenance, SHA256 manifests, and archive locators are tracked directly in Git.
2. Full `requests.jsonl`, `memory_link_windows.jsonl`, `operator_windows.jsonl`, `counter_windows.jsonl`, and equivalent large streams are preserved as immutable compressed raw archives.
3. Every raw archive must be bound by SHA256 and an authoritative source locator in `raw_manifest.json`.
4. No scientific result is considered archived until its metadata and raw payload hashes agree.

This preserves the complete experiment while keeping ordinary Git history usable.

## Current execution topology

The current campaign is split across two hosts without changing logical experiment identity:

- **node04**: completed M1/M3/M4 archive; M5 accelerated validation/formal work; M6 acceleration research; M7/M8 A3 rank-process formal execution.
- **weipa-UniServer-R4900-G3**: original M5/M6 final56 execution; M7/M8 A1 rank-process formal execution.

The authoritative result for a logical case is selected only after exactness/provenance validation. Old executor attempts remain evidence, not separate scientific experiments.
