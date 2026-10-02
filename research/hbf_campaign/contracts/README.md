# HBF architecture campaign contracts (draft v1)

This is the shared interface between the simulator core and the campaign runner. The manager freezes a version after both sessions check it. `schema.py` validates scientific invariants independently of the execution engine.

## Case manifest

`manifest.json` has `schema_version`, `campaign_id`, `phase`, `prefix_followup`, `cases`, and `generation`. The 128 prefix-off cases are ordered P1 (48), P2 (48), P3 (32). Every case has a unique `case_id`, `priority`, `model`, `architecture`, `fabric`, `trace`, `serving`, `recording`, `code`, `capability`, and `configuration_sha256`.

Every referenced profile and prepared trace plan has an absolute or repository-relative path and SHA256. The `code.commit` field is the exact integrated Git commit. The manager's separate approval binds the byte digest of the manifest, this commit, the schema version, and an explicit allowed case list. Draft cases may have unresolved profile paths and `capability.state=pending_review`; they are never executable in formal mode.

`runtime.model_psla_file` is the JSON path passed to `benchmark --model`; `model.profile_file` is its architecture YAML. `runtime.cluster_file` is passed to `--cluster`; `architecture.profile_file` is the device YAML and `fabric.profile_file` the shared topology. All six paths are independently hashed. A formal candidate may retain blocked cells in the complete 128-row matrix; only a manager-approved subset whose selected cases pass strict validation can be dispatched.

The manager stages `approvals/<name>.json` with `schema_version=hbf-approval-v1`, `status=approved`, `reviewer=manager`, `campaign_id`, `phase`, `configuration_schema_version`, `manifest_file_sha256`, `code_commit`, `allowed_case_ids`, and `approval_id`. **`manifest_file_sha256` hashes the exact UTF-8 file bytes**; `manifest_canonical_sha256` in an audit is only a diagnostic digest and cannot authorize a run. The queue creates `leases/<run_key>.json`, where `run_key` binds case ID, manifest file SHA256, per-case configuration SHA256 and code commit. A new manifest or config creates a new task identity and attempt namespace; the queue cannot mistake an older success for a new experiment. The case runner rejects a missing, expired, wrong-case, wrong-config, wrong-commit, or wrong-manifest lease. Pilot mode is explicitly non-scientific and capped at four workers.

For one physical dispatcher to fill CPU slots from later approved campaigns, `queue.py --mode formal --batch-registry <campaign-root>/queue/batches.json` accepts an append-only registry:

```json
{"schema_version":"hbf-batch-registry-v1","batches":[
  {"repo":"/home/kyb/.../releases/<commit>",
   "manifest":"/home/kyb/.../queue/manifests/<name>.json",
   "approval":"/home/kyb/.../approvals/<name>.json"}
]}
```

Each batch independently verifies clean Git commit, raw manifest SHA, manager approval and allowed cases. The dispatcher keeps the release/manifest/approval path per task, not one mutable global set. It reloads a changed registry while running, adding only newly approved task identities; invalid registry updates are recorded while existing workers continue. On a controlled dispatcher handoff, the successor adopts already-running workers only after matching PID start time, UID and their exact output command, then renews the same leases. Their attempt directories and code processes are not restarted. Never remove an active batch from the registry during handoff.

Trace plans retain every source record, hash/session field, request order, input length, and output length. They replace `timestamp` with `(timestamp-t0) * N/(7200*4)` and add `source_timestamp`, `source_index`, `request_id`, and `session_root_id`. A source `chat_id` is unique per turn; `session_root_id` follows the prior `parent_chat_id` chain and must drive stable DP affinity. The plan sidecar records source and plan identities, 7200-second source window, arrival window `N/4`, last arrival, token totals, and original/target active-span rates. The engine must not apply a second timestamp/QPS scale.

## Core to runner hook

The core owns physics and emits an optional callback with envelope records:

```python
emit_campaign_event({
    "schema_version": "hbf-event-v1",
    "event_type": "request_arrival | request_final | step | operator | resource | counter | capability | detail",
    "sequence": 0,                    # monotonic per case
    "sim_time_s": 0.0,
    "replica_id": 0,                   # nullable for global events
    "rank_id": 0,                      # nullable for global events
    "payload": {...},
})
```

The runner writes events in bounded batches. `request_final` includes request ID, original and scaled arrival, replica, final state/reason, scheduled/first/last token times, requested and produced token counts, TTFT/TPOT/E2E when defined, preemptions, recompute, and tier wait. Every arrival has exactly one final record, including rejected and censored requests. `step` has actual batch/queue/step timing and per-rank work; no full-run `step_log` list is required when a sink is configured.

The writer refuses existing Parquet/partial output files. A case's `attempt-0001`, `attempt-0002`, etc. are separate immutable directories. When a run terminates before all planned arrivals, the writer adds final records only for arrivals already observed; rows whose planned time was never reached go to `unreached_plan.parquet` with no invented arrival event. The case checker independently compares every successful request's input/output lengths, produced tokens, source/scaled arrival, session root and causal times with the prepared plan. Equal aggregate output tokens cannot conceal compensating per-request mistakes.

`resource` records use distinct `logical_read_bytes`, `logical_write_bytes`, `physical_read_bytes`, `physical_write_bytes`, `queue_wait_s`, `service_busy_s`, `exposed_stall_s`, `occupancy_bytes`, and resource/tensor-class labels. Cumulative service time and exposed critical-path stall are separate; physical page amplification cannot be inferred from logical bytes. Unavailable quantities are `null` with `status=not_modeled` and a reason, never fabricated zero. `operator` records include layer/kind/shape/rank, FLOPs, bytes, precision, latency, and source status (`measured`, `interpolated`, `extrapolated`, `analytical`, `not_modeled`).

Operator events are aggregated in bounded groups by rank and **every non-additive metadata field**, including phase, source ID, backend, evidence grade, layer, shape and precision. Counts, FLOPs, time and weight/KV/state/activation/scale/communication/Engram/compressor/indexer byte classes are summed independently. A new metadata field cannot disappear during aggregation; it becomes part of the grouping key. The core should emit resource time-window or cumulative counters rather than an unbounded page-by-page stream; selected raw detail windows use the `detail` type. All request rows, compact steps and essential cumulative counters are retained.

Each formal case must freeze `required_observability` with required event types, prefill/decode operator phases, normalized active `resource_kind` labels, active tensor classes, modeled counter names and modeled capabilities. The case checker refuses a successful result that lacks any listed operator/resource/counter/capability evidence, even if requests and steps completed. A zero-valued placeholder does not satisfy an active resource requirement. Optional `not_modeled` capability rows keep a reason; a required mechanism with `not_modeled` cannot pass formal review.

The core also produces `tensor_residency_ledger.jsonl`, one row per model/architecture/rank/tensor class: logical/stored bytes, shard or replica rule, backing and cache tiers, cache object/tile size, live interval, dirty writeback rule, minimum workspace bytes, source and evidence. The runner checks the ledger and copies its identity into each case result.

## Result status

`succeeded`, `unsupported_model_path`, `weight_infeasible`, `workspace_infeasible`, `capacity_limited`, `overloaded_with_backlog`, `failed`, and `incomplete_timeout` are distinct. An execution process returning zero is insufficient to mark a case succeeded: full arrival count, request/token conservation, causal times, bytes/capacity bounds, and output identities must pass session review. Manager review is a separate field before scientific aggregation.

Prefix-on is a mandatory subsequent phase: the manifest field `prefix_followup` records 128 paired B200 cases as `required_pending`. Its own future manifest must use state-snapshot semantics for KV, recurrent/convolution, compressor, and indexer state.

`prefix_pair.py build` creates a separate **non-runnable** 128-cell prefix-on reference template from a validated prefix-off manifest. Every on case records the exact referenced off manifest SHA256, case/configuration/code/run-key and source/plan identities. Model, architecture, precision, TP/DP, fabric, timestamps, hash/length plan, QPS and all serving controls except the intended prefix switch stay paired. The on code identity, full-state snapshot implementation, restore boundary/cost evidence and observability stay pending; the present formal queue rejects the separate template schema. Conservative per-model state-class floors explicitly include GDN/KDA/GDN2 recurrence, convolution where relevant, CED compressor/indexer/candidate and Engram boundary state. Session1 must confirm the exact snapshot contract before any on case can become formal-ready. A reference built from one off manifest is **not** an authoritative selection across multiple approved off releases: its per-cell `paired_off.reference_state` remains pending until the manager binds the right off run identity.

`prefix_pair.py compare` produces one record per pair, retaining pending/unreviewed/incompatible states. It compares only reviewed, exact-run-key results after full snapshot support and an authoritative off binding. Different off/on code commits need a separate manager equivalence decision bound to both manifest hashes, both commits and the allowed on case ID; they are never comparable by default. Numeric metrics with the same definitions receive on/off ratios and deltas. A missing/nonfinite metric or zero off denominator is labeled `not_modeled` with a reason, never treated as zero. This interface does not alter the prefix-off generator, configuration hashes, queue, validator or existing results.

`aggregate.py` always lists all 128 cells and all P1/P2/P3 failures, pending profiles and unrun cases. It computes scientific metrics and paired architecture ratios only for an attempt whose session check passed and whose separate manager review selected that exact attempt and bound the manifest file SHA256, case configuration SHA256, code commit and session-check file SHA256. Multiple attempts require an explicit selection; a pilot cannot be laundered into a formal comparison. Arrival-window throughput and throughput including drain are reported separately. The A6000 real-hardware accuracy record is outside this predictive campaign's evidence scope.
