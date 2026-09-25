"""Independent per-request and runtime checks for one completed case attempt."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pyarrow.compute as pc
import pyarrow.parquet as pq

from .capacity_outcome import receipt_errors


def _near(a: Any, b: Any, *, atol: float = 1e-7) -> bool:
    try:
        return math.isfinite(float(a)) and math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=atol)
    except (TypeError, ValueError):
        return False


# Project every field the checks use; keep all rows and all existing checks.
ARRIVAL_COLUMNS = (
    "request_id", "source_arrival_s", "arrival_s",
    "requested_input_tokens", "requested_output_tokens", "session_root_id",
)
REQUEST_COLUMNS = ARRIVAL_COLUMNS + (
    "status", "produced_output_tokens", "first_scheduled_s", "first_token_s",
    "completion_s", "ttft_s", "tpot_s", "e2e_s",
)
UNREACHED_COLUMNS = ("request_id",)
STEP_COLUMNS = (
    "latency_s", "kv_blocks_used", "kv_blocks_total", "running",
    "output_count_authoritative", "payload_json", "produced_output_tokens",
)
RESOURCE_NEGATIVE_COLUMNS = (
    "logical_read_bytes", "logical_write_bytes", "physical_read_bytes",
    "physical_write_bytes", "queue_wait_s", "service_busy_s",
    "exposed_stall_s", "occupancy_bytes",
)
RESOURCE_SEMANTIC_COLUMNS = (
    "resource_kind", "status", "measurement_semantics", "busy_time_semantics",
    "source_id", "tensor_class",
)
OPERATOR_COLUMNS = (
    "sequence", "phase", "operator", "source_id", "backend",
    "evidence_grade", "status", "flops", "weight_bytes", "kv_bytes",
    "state_read_bytes", "state_write_bytes", "activation_bytes",
)
COUNTER_COLUMNS = ("name", "value", "status", "source_id", "measurement_semantics")
CAPABILITY_COLUMNS = ("component", "status", "source_id", "reason")


def _rows(path: Path, columns: tuple[str, ...]):
    parquet = pq.ParquetFile(path)
    for batch in parquet.iter_batches(batch_size=4096, columns=columns):
        for row in batch.to_pylist():
            yield row


def _valid_modeled_counter_names(path: Path) -> set[str]:
    """Evaluate the existing per-row counter predicate with Arrow batches."""
    names: set[str] = set()
    parquet = pq.ParquetFile(path)
    for batch in parquet.iter_batches(batch_size=65536, columns=COUNTER_COLUMNS):
        column = lambda name: batch.column(batch.schema.get_field_index(name))
        value = column("value")
        source = column("source_id")
        modeled = pc.equal(column("status"), "modeled")
        has_source = pc.and_(pc.is_valid(source), pc.not_equal(source, ""))
        cumulative = pc.equal(column("measurement_semantics"), "cumulative_snapshot")
        finite_nonnegative = pc.and_(
            pc.is_finite(value), pc.greater_equal(value, 0),
        )
        mask = pc.and_(pc.and_(modeled, has_source),
                       pc.and_(cumulative, finite_nonnegative))
        names.update(pc.unique(pc.filter(column("name"), mask)).to_pylist())
    return names


def compare_effective_config(case: dict[str, Any], result: dict[str, Any]) -> list[str]:
    config = result.get("simulation_config") or {}
    runtime, serving, model, trace = (case[k] for k in ("runtime", "serving", "model", "trace"))
    expected = {
        "model_config_path": runtime["model_psla_file"],
        "cluster_path": runtime["cluster_file"],
        "data_root": runtime["data_root"],
        "request_count": trace["request_count"],
        "block_size": serving["block_tokens"],
        "batching": "paged-attn",
        "max_num_batched_tokens": serving["max_step_tokens"],
        "effective_max_context_tokens": serving["max_context_tokens"],
        "prefix_cache_setting": "on" if serving["prefix_cache"] else "off",
        "dp_affinity_policy": "stable_hash",
        "latency_backend": runtime["latency_backend"],
        "latency_fallback": runtime["latency_fallback"],
        "operator_backend": runtime["operator_backend"],
        "memory_system_profile": runtime["memory_system_profile_file"],
        "trace_timestamp_scale": None,
        "trace_target_qps": None,
    }
    errors = [f"effective {field}={config.get(field)!r}, expected {value!r}"
              for field, value in expected.items() if config.get(field, object()) != value]
    effective_context = config.get("effective_max_context_tokens")
    if not isinstance(effective_context, int) or effective_context < trace["max_total_tokens"]:
        errors.append("effective context capacity below the longest plan request")
    parallel = config.get("parallel_config") or {}
    for key, value in {"tensor_parallel_size": model["tp"],
                       "pipeline_parallel_size": model["pp"],
                       "data_parallel_size": model["dp"]}.items():
        if parallel.get(key) != value:
            errors.append(f"effective parallel {key} mismatch")
    if parallel.get("enable_expert_parallel") is not False:
        errors.append("effective expert parallel must be disabled")
    workers = config.get("workers") or []
    if len(workers) != serving["total_gpus"]:
        errors.append("effective worker count differs from eight GPUs")
    for worker in workers:
        if worker.get("prefix_cache_effective") is not serving["prefix_cache"]:
            errors.append(f"worker {worker.get('worker')} prefix caching differs from case")
        if worker.get("max_parallem_sum") != serving["max_active_per_replica"]:
            errors.append(f"worker {worker.get('worker')} active-request cap mismatch")
        if worker.get("kv_allocation_mode") != serving["kv_allocation_mode"]:
            errors.append(f"worker {worker.get('worker')} KV allocation mode mismatch")
    return errors


def validate_prefix_result_fields(case: dict[str, Any], result: dict[str, Any]) -> list[str]:
    """Check prefix hit and finite snapshot counters in a completed on attempt."""
    if case.get("serving", {}).get("prefix_cache") is not True:
        return []
    errors = []
    hit_blocks, hit_tokens = result.get("reuse_hit_blocks"), result.get("reuse_hit_tokens")
    rate = result.get("prefix_cache_hit_rate")
    if (not isinstance(hit_blocks, int) or hit_blocks < 0
            or not isinstance(hit_tokens, int) or hit_tokens < 0
            or not isinstance(rate, (int, float)) or not math.isfinite(rate)
            or not 0 <= rate <= 1):
        errors.append("prefix hit counts/rate absent or invalid")
    snapshots = result.get("campaign_memory_per_rank")
    if not isinstance(snapshots, list) or len(snapshots) != case["serving"]["total_gpus"]:
        return errors + ["prefix attempt lacks one memory snapshot per GPU rank"]
    restored = 0
    for row in snapshots:
        rank = row.get("rank")
        values = {}
        for field in ("prefix_snapshot_write_bytes", "prefix_snapshot_padding_write_bytes",
                      "prefix_snapshot_restores", "prefix_snapshot_used_bytes",
                      "prefix_snapshot_capacity_bytes", "prefix_snapshot_evictions",
                      "prefix_snapshot_publish_rejected"):
            value = row.get(field)
            if (not isinstance(value, (int, float)) or isinstance(value, bool)
                    or not math.isfinite(value) or value < 0):
                errors.append(f"rank {rank} lacks nonnegative {field}")
            else:
                values[field] = value
        read_bytes = row.get("prefix_snapshot_read_bytes")
        if case["architecture"]["id"] == "A0":
            if case["model"]["id"] in {"M1", "M2", "M3", "M4", "M5", "M6"}:
                if (read_bytes is not None
                        or row.get("prefix_snapshot_read_status")
                           != "not_modeled_included_in_analytical_state_work"):
                    errors.append(f"rank {rank} A0 non-KV snapshot read must be null/included")
            elif (read_bytes != 0
                  or row.get("prefix_snapshot_read_status") != "not_applicable_kv_only"):
                errors.append(f"rank {rank} A0 KV-only snapshot read status differs")
        elif (not isinstance(read_bytes, (int, float))
              or isinstance(read_bytes, bool)
              or not math.isfinite(read_bytes) or read_bytes < 0):
            errors.append(f"rank {rank} lacks nonnegative prefix_snapshot_read_bytes")
        if (values.get("prefix_snapshot_used_bytes", 0)
                > values.get("prefix_snapshot_capacity_bytes", -1)):
            errors.append(f"rank {rank} prefix snapshot quota exceeded")
        restored += values.get("prefix_snapshot_restores", 0)
    if (isinstance(hit_tokens, int) and hit_tokens > 0
            and case["model"]["id"] in {"M1", "M2", "M3", "M4", "M5", "M6"}
            and restored <= 0):
        errors.append("non-KV prefix hit lacks any state restore")
    return errors


def validate_result(*, output_dir: Path, plan_file: Path, expected_requests: int,
                    terminal_status: str, case: dict[str, Any] | None = None,
                    pilot_loader_time_origin_s: float | None = None) -> dict[str, Any]:
    if pilot_loader_time_origin_s is not None:
        if case is not None:
            raise ValueError("formal case validation cannot use a pilot time origin")
        if (isinstance(pilot_loader_time_origin_s, bool)
                or not math.isfinite(float(pilot_loader_time_origin_s))
                or float(pilot_loader_time_origin_s) < 0):
            raise ValueError("pilot loader time origin must be finite and nonnegative")
        pilot_loader_time_origin_s = float(pilot_loader_time_origin_s)
    output_dir, plan_file = Path(output_dir), Path(plan_file)
    errors: list[str] = []
    error_count = 0

    def issue(message: str) -> None:
        nonlocal error_count
        error_count += 1
        if len(errors) < 200:
            errors.append(message)

    arrivals: dict[int, dict[str, Any]] = {}
    finals: dict[int, dict[str, Any]] = {}
    for row in _rows(output_dir / "arrivals.parquet", ARRIVAL_COLUMNS) if (output_dir / "arrivals.parquet").exists() else ():
        rid = row["request_id"]
        if rid in arrivals:
            issue(f"duplicate arrival {rid}")
        arrivals[rid] = row
    for row in _rows(output_dir / "requests.parquet", REQUEST_COLUMNS) if (output_dir / "requests.parquet").exists() else ():
        rid = row["request_id"]
        if rid in finals:
            issue(f"duplicate final {rid}")
        finals[rid] = row
    if set(finals) != set(arrivals):
        issue(f"final IDs differ from observed arrivals: {len(finals)} vs {len(arrivals)}")
    unreached_file = output_dir / "unreached_plan.parquet"
    unreached = ({row["request_id"] for row in _rows(unreached_file, UNREACHED_COLUMNS)}
                 if unreached_file.exists() else set())
    planned = 0
    input_total = output_total = produced_total = 0
    succeeded = 0
    with plan_file.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            plan = json.loads(line)
            rid = int(plan["request_id"])
            planned += 1
            row = arrivals.get(rid)
            final = finals.get(rid)
            if row is None:
                if rid not in unreached:
                    issue(f"planned request {rid} absent from both arrivals and unreached rows")
                continue
            if rid in unreached:
                issue(f"request {rid} both arrived and marked unreached")
            if row["requested_input_tokens"] != plan["input_length"]:
                issue(f"request {rid} input token mismatch")
            if row["requested_output_tokens"] != plan["output_length"]:
                issue(f"request {rid} output token mismatch")
            if not _near(row["source_arrival_s"], plan["source_timestamp"]):
                issue(f"request {rid} raw arrival mismatch")
            expected_arrival = (plan["timestamp"] - pilot_loader_time_origin_s
                                if pilot_loader_time_origin_s is not None else plan["timestamp"])
            if not _near(row["arrival_s"], expected_arrival):
                issue(f"request {rid} scaled arrival mismatch")
            if row["session_root_id"] != str(plan["session_root_id"]):
                issue(f"request {rid} session root mismatch")
            input_total += plan["input_length"]
            output_total += plan["output_length"]
            if final is None:
                continue
            for key in ("requested_input_tokens", "requested_output_tokens", "source_arrival_s",
                        "arrival_s", "session_root_id"):
                if final[key] != row[key]:
                    issue(f"request {rid} final {key} differs from arrival")
            if final["status"] == "succeeded":
                succeeded += 1
                if final["produced_output_tokens"] != plan["output_length"]:
                    issue(f"request {rid} produced {final['produced_output_tokens']} of {plan['output_length']}")
                produced_total += final["produced_output_tokens"] or 0
                arrival, scheduled, first, end = (final[k] for k in
                                                   ("arrival_s", "first_scheduled_s",
                                                    "first_token_s", "completion_s"))
                if any(x is None for x in (arrival, scheduled, first, end)):
                    issue(f"request {rid} missing causal timestamp")
                elif not (arrival - 1e-9 <= scheduled <= first + 1e-9 <= end + 1e-9):
                    issue(f"request {rid} impossible time order")
                if not _near(final["ttft_s"], first - arrival if first is not None and arrival is not None else None):
                    issue(f"request {rid} TTFT differs from timestamps")
                if not _near(final["e2e_s"], end - arrival if end is not None and arrival is not None else None):
                    issue(f"request {rid} E2E differs from timestamps")
                if plan["output_length"] == 1 and final["tpot_s"] is not None:
                    issue(f"request {rid} one-token TPOT should be null")
                if plan["output_length"] > 1:
                    tpot = final["tpot_s"]
                    if (tpot is None or not math.isfinite(float(tpot)) or tpot < 0
                            or not _near(tpot, (end - first) / (plan["output_length"] - 1)
                                         if end is not None and first is not None else None)):
                        issue(f"request {rid} TPOT differs from subsequent-token interval")
            elif terminal_status == "succeeded":
                issue(f"request {rid} non-successful final in successful case")
    if planned != expected_requests:
        issue(f"plan has {planned} rather than {expected_requests} requests")
    if len(arrivals) + len(unreached) != planned:
        issue("arrived plus unreached count differs from plan")
    if terminal_status == "succeeded" and (len(arrivals) != planned or succeeded != planned):
        issue("successful case lacks all planned arrivals/completions")
    event_counts: dict[str, Any] = {}
    event_count_file = output_dir / "event_counts.json"
    if event_count_file.exists():
        event_counts = json.loads(event_count_file.read_text(encoding="utf-8"))
        for key, actual in {"expected_requests": expected_requests,
                            "observed_arrivals": len(arrivals),
                            "final_records": len(finals),
                            "not_arrived": len(unreached),
                            "arrived_input_tokens": input_total,
                            "arrived_output_tokens": output_total,
                            "completed_output_tokens": produced_total}.items():
            if event_counts.get(key) != actual:
                issue(f"event_counts.{key} differs from Parquet/plan")
    else:
        issue("event_counts.json missing")
    if case is not None:
        trace = case["trace"]
        if terminal_status == "succeeded" and (input_total, output_total, produced_total) != (
            trace["input_tokens"], trace["output_tokens"], trace["output_tokens"]
        ):
            issue("case token totals differ from trace manifest")
        engine_result = output_dir / "engine" / "result_4.0.json"
        if engine_result.exists():
            parsed_engine_result = json.loads(engine_result.read_text())
            for mismatch in compare_effective_config(case, parsed_engine_result):
                issue(mismatch)
            if terminal_status == "succeeded":
                for mismatch in validate_prefix_result_fields(case, parsed_engine_result):
                    issue(mismatch)
        elif terminal_status == "succeeded":
            issue("successful case has no engine result")
    step_count = 0
    visible_output_tokens_total = 0
    visible_output_tokens_within_arrival_window = 0
    last_visible_output_s: float | None = None
    if (output_dir / "steps.parquet").exists():
        for step in _rows(output_dir / "steps.parquet", STEP_COLUMNS):
            step_count += 1
            if (step["latency_s"] is None or step["latency_s"] < 0
                    or step["kv_blocks_used"] is not None and step["kv_blocks_total"] is not None
                    and (step["kv_blocks_used"] < 0 or step["kv_blocks_used"] > step["kv_blocks_total"])):
                issue(f"invalid latency/KV capacity at step {step_count}")
            if case is not None and step["running"] is not None and step["running"] > case["serving"]["max_active_per_replica"]:
                issue(f"active requests exceed configured cap at step {step_count}")
            if case is not None and step["output_count_authoritative"] is None:
                issue(f"step {step_count} lacks output-count authority flag")
            if step["output_count_authoritative"] is True:
                detail = json.loads(step["payload_json"])
                visible = detail.get("visible_output_time_counts")
                if not isinstance(visible, list):
                    issue(f"authoritative step {step_count} lacks visible output times")
                    continue
                step_visible = 0
                for event in visible:
                    stamp, count = event.get("time_s"), event.get("count")
                    if (not isinstance(stamp, (int, float)) or not math.isfinite(stamp)
                            or stamp < 0 or not isinstance(count, int) or count < 0):
                        issue(f"invalid visible token counter at step {step_count}")
                        continue
                    step_visible += count
                    last_visible_output_s = max(last_visible_output_s or 0.0, stamp)
                    if case is not None and stamp <= case["trace"]["arrival_window_s"]:
                        visible_output_tokens_within_arrival_window += count
                if step["produced_output_tokens"] != step_visible:
                    issue(f"step {step_count} visible/produced output token mismatch")
                visible_output_tokens_total += step_visible
    if terminal_status == "capacity_limited":
        if case is None or case.get("expected_capacity_preflight") is None:
            issue("capacity_limited requires an exact formal declaration")
        else:
            for problem in receipt_errors(case, plan_file, output_dir):
                issue(problem)
        if arrivals or finals or step_count or visible_output_tokens_total:
            issue("capacity preflight has inference progress before env.run")
    if case is not None and terminal_status == "succeeded":
        if visible_output_tokens_total != case["trace"]["output_tokens"]:
            issue("authoritative step-visible output total differs from trace")
    observed_resource_kinds: set[str] = set()
    observed_tensor_classes: set[str] = set()
    if (output_dir / "memory_and_links.parquet").exists():
        completed_formal = case is not None and terminal_status == "succeeded"
        resource_columns = ("sequence",) + RESOURCE_NEGATIVE_COLUMNS
        if completed_formal:
            resource_columns += RESOURCE_SEMANTIC_COLUMNS
            if case["architecture"]["id"] == "A0":
                resource_columns += ("payload_json",)
        for row in _rows(output_dir / "memory_and_links.parquet", resource_columns):
            for key in ("logical_read_bytes", "logical_write_bytes", "physical_read_bytes",
                        "physical_write_bytes", "queue_wait_s", "service_busy_s",
                        "exposed_stall_s", "occupancy_bytes"):
                if row[key] is not None and row[key] < 0:
                    issue(f"negative resource {key} at sequence {row['sequence']}")
            if case is not None and terminal_status == "succeeded":
                is_a0 = case["architecture"]["id"] == "A0"
                kind, status = row["resource_kind"], row["status"]
                semantics = row["measurement_semantics"]
                payload = json.loads(row["payload_json"] or "{}") if is_a0 else {}
                if is_a0:
                    if kind == "hbm_array":
                        if semantics != "delta_per_step" or status not in {
                            "modeled", "modeled_total_only"
                        }:
                            issue(f"A0 array sequence {row['sequence']} has wrong status/semantics")
                        if status == "modeled_total_only":
                            if (any(row[key] is not None for key in (
                                    "logical_read_bytes", "logical_write_bytes",
                                    "physical_read_bytes", "physical_write_bytes"))
                                    or payload.get("direction_status") != "not_modeled"
                                    or not isinstance(payload.get("logical_total_bytes"), (int, float))
                                    or payload["logical_total_bytes"] <= 0):
                                issue(f"A0 total-only sequence {row['sequence']} invents direction or lacks total")
                    elif kind == "hbm_capacity":
                        if (status != "modeled" or semantics != "state_at_step_end"
                                or row["occupancy_bytes"] is None
                                or row["occupancy_bytes"] > payload.get("capacity_bytes", -1)):
                            issue(f"A0 capacity sequence {row['sequence']} has invalid state")
                    elif kind == "hbm_kv_annotation":
                        if (status != "derived_subset_nonadditive"
                                or semantics != "subset_of_array_traffic_not_additive"
                                or any((row[key] or 0) != 0 for key in (
                                    "logical_read_bytes", "logical_write_bytes",
                                    "physical_read_bytes", "physical_write_bytes"))
                                or payload.get("derived_persistent_write_bytes", 0) <= 0):
                            issue(f"A0 KV annotation sequence {row['sequence']} is additive or invalid")
                    elif kind == "critical_path":
                        if status != "modeled" or semantics != "delta_per_step":
                            issue(f"A0 critical-path sequence {row['sequence']} is invalid")
                    else:
                        issue(f"A0 resource sequence {row['sequence']} has unknown kind {kind}")
                elif semantics != "delta_per_step":
                    issue(f"resource sequence {row['sequence']} is not a per-step delta")
                if (row["service_busy_s"] or 0) > 0 and row["busy_time_semantics"] not in {
                    "sum_across_resources", "per_resource"
                }:
                    issue(f"resource sequence {row['sequence']} lacks busy-time semantics")
                if not row["source_id"]:
                    issue(f"resource sequence {row['sequence']} lacks source_id")
                active = any((row[key] or 0) > 0 for key in (
                    "logical_read_bytes", "logical_write_bytes", "physical_read_bytes",
                    "physical_write_bytes", "service_busy_s", "exposed_stall_s",
                    "occupancy_bytes"))
                if active and status == "modeled":
                    if kind:
                        observed_resource_kinds.add(kind)
                    if row["tensor_class"]:
                        observed_tensor_classes.add(row["tensor_class"])
    observed_phases: set[str] = set()
    observed_counter_names: set[str] = set()
    observed_capabilities: set[str] = set()
    if case is not None and terminal_status == "succeeded":
        obs = case.get("required_observability") or {}
        if obs.get("status") != "frozen" or obs.get("schema_version") != "hbf-observability-v1":
            issue("formal observability contract is not frozen")
        for kind in obs.get("event_types", []):
            if not (event_counts.get("event_counts") or {}).get(kind, 0):
                issue(f"required {kind} event stream is empty")
        operator_file = output_dir / "operators.parquet"
        if operator_file.exists():
            for row in _rows(operator_file, OPERATOR_COLUMNS):
                if row["phase"]:
                    observed_phases.add(row["phase"])
                if not row["operator"] or not row["source_id"] or not row["backend"] or not row["evidence_grade"]:
                    issue(f"operator sequence {row['sequence']} lacks operator/source/backend/evidence")
                if row["status"] != "modeled":
                    issue(f"operator sequence {row['sequence']} status is not modeled")
                for key in ("flops", "weight_bytes", "kv_bytes", "state_read_bytes",
                            "state_write_bytes", "activation_bytes"):
                    value = row[key]
                    if value is None or not math.isfinite(value) or value < 0:
                        issue(f"operator sequence {row['sequence']} lacks modeled {key}")
        for phase in obs.get("operator_phases", []):
            if phase not in observed_phases:
                issue(f"required operator phase {phase} absent")
        for kind in obs.get("resource_kinds", []):
            if kind not in observed_resource_kinds:
                issue(f"required active resource kind {kind} absent")
        for tensor_class in obs.get("tensor_classes", []):
            if tensor_class not in observed_tensor_classes:
                issue(f"required active tensor class {tensor_class} absent")
        counter_file = output_dir / "counters.parquet"
        if counter_file.exists():
            observed_counter_names.update(_valid_modeled_counter_names(counter_file))
        for name in obs.get("counter_names", []):
            if name not in observed_counter_names:
                issue(f"required modeled counter {name} absent")
        capability_file = output_dir / "capability.parquet"
        if capability_file.exists():
            for row in _rows(capability_file, CAPABILITY_COLUMNS):
                if row["status"] in {"modeled", "supported"} and row["source_id"]:
                    observed_capabilities.add(row["component"])
                elif row["status"] == "not_modeled" and not row["reason"]:
                    issue(f"capability {row['component']} not modeled without reason")
        for component in obs.get("required_capabilities", []):
            if component not in observed_capabilities:
                issue(f"required modeled capability {component} absent")
    return {"valid": error_count == 0, "error_count": error_count, "errors": errors,
            **({"pilot_loader_time_origin_s": pilot_loader_time_origin_s}
               if pilot_loader_time_origin_s is not None else {}),
            "planned_requests": planned, "arrived_requests": len(arrivals),
            "final_requests": len(finals), "unreached_requests": len(unreached),
            "succeeded_requests": succeeded, "arrived_input_tokens": input_total,
            "arrived_output_tokens": output_total,
            "produced_output_tokens": produced_total, "step_count": step_count,
            "visible_output_tokens_total": visible_output_tokens_total,
            "visible_output_tokens_within_arrival_window": visible_output_tokens_within_arrival_window,
            "last_visible_output_s": last_visible_output_s,
            "terminal_status": terminal_status,
            "observed_operator_phases": sorted(observed_phases),
            "observed_resource_kinds": sorted(observed_resource_kinds),
            "observed_tensor_classes": sorted(observed_tensor_classes),
            "observed_counter_names": sorted(observed_counter_names),
            "observed_capabilities": sorted(observed_capabilities)}
