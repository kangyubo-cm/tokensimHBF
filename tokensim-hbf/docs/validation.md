# Validation and credibility

## What the original TokenSim paper establishes

The [TokenSim paper, arXiv 2503.08415v2](https://arxiv.org/abs/2503.08415v2),
Sections III.C–D and Figures 4–7, validates LLaMA2-7B on an A100 with vLLM
0.6.2 and 2,000 ShareGPT requests across multiple arrival rates. It reports
geometric-mean errors of 0.109% for throughput and 0.6%, 0.254%, 0.337% for
request-latency P50, P99 and maximum, and compares latency CDFs. These are
results in that stated setting, not a universal error bound for every model,
GPU or framework version. The low-error claim is not restricted to throughput.

The reusable method is discrete-event scheduling, continuous batching,
block-granularity memory state, interchangeable compute models and explicit
communication timing. For its DistServe comparison the authors measured the
link bandwidth and acknowledged transport variability and runtime differences.
The present main snapshot uses operator tables and analytical fallback; this
must be distinguished from the 2025 paper's exact implementation and settings.

## A hardware-independent protocol

1. Use the same requests, arrivals, input/output lengths and prefix semantics
   on both sides. Record the model configuration, precision, framework/version,
   device, parallel layout, memory capacity, block size, scheduling policy and
   chunk budget. A run on another software stack is a separate validation.
2. Validate model parameters, KV/state bytes, capacity boundaries, scheduling,
   preemption and transfers before interpreting timing differences. Existing
   main alignment and physical-invariant tests cover these layers independently.
3. Match the measured operator backend to the target serving stack. Kernel
   timing mode, fusion and graph padding matter. Keep source grades, missing
   shapes, interpolation and analytical assumptions visible in the result.
   Do not select a different framework's table just because its numbers are
   smaller. Hardware changes are represented by catalogs and topology data.
4. Fit only the necessary runtime constants on an identified calibration set.
   Validate other loads with the same parameters. Record clock/load conditions;
   repeat measurements when observed variability materially affects a conclusion.
5. Compare throughput, TTFT, TPOT, E2E, percentiles, maxima and CDFs across
   arrival rates. Report incomplete samples, residual errors and the tested
   operating range. A low mean error cannot establish accurate tail latency.

The target for this project is 5%. A useful simulator can expose assumptions
and failed cases; it must not label an untested architecture as 5%-accurate.

## Commands and artifacts

From the HBFidea workspace:

```bash
.venv/bin/python validation/realhw/compare_real_sim.py real.jsonl simulated.jsonl \
  --threshold-percent 5 --require-pass --json comparison.json
```

The JSONL comparison schema is `id`, `arrival`, `prefill_len`, `decode_len`,
`ttft`, `tpot`, `e2e`, with times in seconds. Real records may additionally carry
`send_offset`, `completion_tokens`, `error`. Duplicate identifiers, missing
matches, length mismatches and failures cannot silently pass the accuracy gate.
Actual real send times are used for throughput when available. The runner now also replays those actual arrivals by default (`--arrival-mode observed`); preparing prompt tokens/JSON occurs before the client replay clock starts. KV-pool evidence from the corresponding server log is checked against the simulator capacity.

`evaluate.py` runs a set of plans, saves an execution manifest for every run,
and produces a per-scenario report. `--require-pass` returns 2 on a failed
accuracy/completeness gate; execution failures return 1. Without that flag it
remains a diagnostic command whose JSON still records the failed gate.
`--reuse` explicitly means re-comparing historical artifacts, not validating
current source files.

Every simulation result contains resolved device and operator provenance plus
`simulation_config` for actual scheduler and serving settings. Optional step
exports include batch context lengths/CV/maximum to diagnose mean-context
approximations without building a hardware-specific predictor into the engine.

## Optional scheduling policy

`--kv_allocation_mode eager` retains the original allocation and baseline
behavior. `scheduled` checks that the full input can fit at admission, allocates
only the current token chunk, registers completed prefix blocks incrementally,
keeps RUNNING admission order, and does not re-admit requests in a step that
preempted work. This policy also retains computed generated context for same-request
recovery, frees blocks tail first, preserves duplicate cached copies and reserves
the null block. Unknown generated tokens use request-private keys, never invented
cross-request prefix matches. It currently supports local KV; transfer connectors require
`eager`. This is an explicit policy choice, not an A6000-specific switch or a
promise that all vLLM timing details are reproduced.

## Current evidence

The current repair run passed 271 full-suite simulator tests, two subsequent
importer checks, 16 validation-tool tests and all eight main-alignment cases.
Existing reference fields remain identical across A100, H100, B200, MoE,
prefix reuse and Mooncake.

The current uniform validation uses `vllm_runtime_v3` and the corresponding
named runtime configuration. The original `vllm` package remains unchanged.
Measured graph-capture geometry, kernel transitions, rectangular prefix
attention and model-internal GEMM costs replace incompatible approximations
in this explicit validation package. Generic lookup/profile support carries
geometry, domain and sources rather than GPU/model-name branches.

The current independent calibration uses controlled single-step measurements
instead of fitting a fixed per-step cost to end-to-end TPOT. Queueing changes
batch composition, so end-to-end residuals are confounded with scheduling.
`calibrate.py` now preserves configured step overhead by default; `independent`
mode requires a measured step report and model/backend provenance. The old
`end-to-end` mode is retained only as an explicit diagnostic option.

With this evidence, extra step overhead is zero. Thinking mean TTFT error is
+5.8%, P90 +15.9%; coder mean TTFT is +3.5%. Near-threshold deviations and
sample-sensitive tails remain visible. A diagnostic uniform 1% step-cost
perturbation shifts pressure-window TTFT percentiles substantially; it is
sensitivity analysis, never a fitted multiplier or a statistical confidence
interval. Repeated real thinking runs changed P90 by only 0.72%.

See the [current report](../../validation/realhw/VALIDATION_REPORT.md),
[residual classification and upstream evidence](../../validation/realhw/history/RESIDUAL_CAUSES.md),
and [current raw comparison](../../validation/realhw/sim/independent_calibration_20260924/summary.json).
The earlier error-fix report is a historical snapshot. Small case-specific
residuals may be tolerated per the user's scope; no failed check is relabeled
as a pass. The asynchronous pipeline approximation remains a limitation,
but the present evidence does not uniquely identify it as the dominant P90 cause.

Structural support for hybrid attention, MoE and new hardware is described in
[modeling-extensions.md](modeling-extensions.md). Those configurations require
appropriate measurements or explicitly marked analytical estimates for new
accuracy claims.


## Measurement qualification

A repeatable measurement is not an error-free reference. The historical replay
logs include 86–87 C end snapshots and variable busy SM clocks near high power,
but no continuous limiting reasons, temperature, power limit or Pstate evidence.
Two close runs can share the same systematic power/thermal limitation. Idle
clock reduction must not be confused with throttling; unsupported event flags
must stay unknown. The historical data remains a reference for that machine's
recorded conditions, not a universal speed for the GPU model.

The replay runner now invokes `measurement_health.py` to collect GPU XML
samples, limiting flags, clocks, temperatures, power limits, processes and host
load/environment; the evaluator exposes this qualification separately from
numerical accuracy. The collector only reads settings. Historical samples are
never removed to improve an error figure. Local parser/collector tests passed;
the new collector has not yet run on the remote GPU because SSH was unavailable.
See [measurement evidence](../../validation/realhw/history/MEASUREMENT_REVIEW.md).

The user accepts the residual thinking P90 error (about 15.9%) if no supported
generic fix remains. It is retained as a limitation, rather than forcing another
hardware-specific fit or relabeling the strict numerical gate as passed.


## Latest P90 correction and framework comparison

The later pressure-driver investigation identified an attention estimate that
kept one large request's KV resident about 3.29 seconds too long. Refined
measurement partitions at FA2 active-grid wave boundaries, with coarse fallback
for sparse regions, plus independent bimodal shapes reduced thinking TTFT P90
error from +15.88% to +0.28%; the saved second real run gives -0.43%. The final
package is `vllm_runtime_v6`; serving constants are unchanged. Validation passed
277 simulator tests and all eight main-alignment cases. Other residuals remain
visible, so this is not a blanket accuracy claim.

The server became reachable again. The new telemetry collector has now run on
the GPU: one short validation had no sampled thermal event, while the longer
synthetic collection did record thermal and power limiting. These observations
qualify the new data; they do not reconstruct missing historical event flags.

See [current results](../../validation/realhw/VALIDATION_REPORT.md) and
[simulator validation and replacement analysis](../../validation/SIMULATOR_REVIEW.md).
That analysis distinguishes verification, independent calibration, held-out
validation, sensitivity of design conclusions, and reproducibility. The current
LLMServingSim 2.0 offers stronger heterogeneous/DAG/communication facilities,
but its special-model state and HBF write-path coverage do not directly replace
this project's scope. No migration or upstream source merge has been done.
