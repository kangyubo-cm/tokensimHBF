# AB5 5B (revised 2026-10-05): TP1xDP8 serving trace replay

The user redefined 5B: **not** batch-1 serial replay.  It is the standard
open-loop serving replay on the four existing q4 root plans, with a unified
TP1 x DP8 deployment.  This document records the revision, the generated
configuration set, and the config-validation results.  Per instruction the
full runs are **not started**; only the 16 case configs are produced and
validated.

## Revised design (authoritative, from the user)

- Models (unchanged): GDN2-1.3B, open-lm-engine/gdn-7b, Qwen3.5-9B,
  Ling-3.0-tiny.
- Traces: the four existing q4 plans
  `traceA_q4_root_v1`, `traceB_q4_root_v1`, `coder_q4_root_v1`,
  `thinking_q4_root_v1` (order, input/output lengths, session/root
  relationship, and q4 arrival timestamps preserved; no second scaling).
- Serving: `target_qps_node=4`, `open_loop=true`, continuous dynamic
  batching (no fixed batch size), scheduler
  `continuous_fcfs_decode_priority_nonstarving_prefill`,
  `max_active_per_replica=256`, `max_step_tokens=8192`,
  `chunked_prefill=true`, `prefix_cache=false`, `block_tokens=16`,
  `max_context_tokens=131072`, `seed=0`.
- Deployment (all models): `TP=1 DP=8 PP=1 EP=1`, `total_gpus=8`.
- DP assignment: `stable_sha256_session_root_else_request_id_v1`
  (implemented by `static_p1/dp_partition.py: rank_of(sha256(session_root_id
  else chat_id else request_id)) % dp`; per-shard conservation is checked).
- Batch-1 serial replay is explicitly disallowed.
- **First only generate the 16 case configs; do not start full runs.**

## What changed in the tree

Frozen tree: `/home/kyb/HBFidea/ab5_ablation/repo/ab5_dev_20261005`.
Commits (in order):

1. `dabe9d9577a82533b95266f5d6955fb4a7762e92` - added `ab5/prepare_dp8.py`,
   `ab5/validate_dp8_configs.py`, DP8 cluster
   `data/clusters/hbf_arch_v1/ab5_a3_b200_tp1_dp8.json`, and the four
   allowlist extensions (see below); also committed the AB5 Step-1 data
   files that were still untracked (gdn-7b / ling / qwen psla, tp1 cluster).
2. `1714f494...` (current HEAD at generation time) - path fix in
   `prepare_dp8.py`; the generated cases bind this commit.

Allowlist extensions (host-execution scope only, no science change):

- `static_p1/run.py`:
  - native CPU-acceleration scope: `+ [AB5-GDN2, AB5-GDN7B, AB5-QWEN35, AB5-LING]`
  - authorized-P1 model list: same four ids appended
  - DP-shard geometry: the four ids accepted with `(tp, dp) == (1, 8)`
- `static_p1/dp_bundle.py`: same geometry extension in `prepare_shards`.

These mirror the established "extend the allowlist, never the science"
pattern (e.g. commit afe109a in the repair24 campaign).

## Generated artifacts (node04)

`/home/kyb/HBFidea/ab5_ablation/cases_dp8/`:

- `cases/<case_id>.json` - 16 cases, `ab5-<model>-<trace>-dp8-q4-v1`,
  each sealed with `configuration_sha256`;
- `AB5_DP8_MANIFEST.json` - case list + sha256 + design block;
- `GENERATION_REPORT.json` - generation-time checks (plan hashes, counts);
- `CONFIG_VALIDATION.json` - per-case validation, **16/16 PASS, 0 errors**.

Per-case validation covers: the full serving block (QPS/open-loop/scheduler/
dynamic batching limits/prefix off/block/seed/dp policy), model geometry
TP1 DP8 PP1 EP1 and A3 architecture, `runtime.host_execution.mode=dp_bundle`,
plan sha256 vs file, order/lengths/no-second-scaling flags, DP8 partition
conservation of `request_count` / `input_tokens` / `output_tokens` over the
stable-hash assignment, `smoke_expected` = first-128-row totals, every bound
artifact hash (psla, DP8 cluster, memory profile, model YAML, fabric, native
kernel + compiled-wave binaries and their sources), fabric
`dp_synchronization=false`, and `code.commit == tree HEAD`.

## Superseded runs (do not count as results)

The two batch-1 serial-replay attempts (`ab5-gdn2-thinking`,
`ab5-gdn7b-thinking` in `ab5_ablation/results_formal/`) were stopped on
2026-10-05 ~23:12 once the design revision arrived; their partial outputs
(411 / ~50 requests) remain on disk for the record and must not enter any
result set.  The batch-1 case/config chain (`plan.py`,
`cases/AB5_MANIFEST.json`, `cases/cases/*.json`, `run_cases.py` batch-1
mode) is retained as history under the original commit binding; the revised
5B uses only `cases_dp8/`.

## Execution model when eventually launched

`static_p1/dp_bundle.py` runs one parent case as 8 independent original DP
shards (one `static_p1.run` process per rank, one granted CPU each), each
shard sourcing only its own stable-hash share of the same plan with the
original absolute arrival timestamps (`ShardSource`), and validates shard
counters against the pre-computed partition before postcheck.  Smoke mode
runs the first 128 plan rows the same way.
