"""Independent per-request and runtime checks for one completed case attempt."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq


def _near(a: Any, b: Any, *, atol: float = 1e-7) -> bool:
    try:
        return math.isfinite(float(a)) and math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=atol)
    except (TypeError, ValueError):
        return False


def _rows(path: Path):
    parquet = pq.ParquetFile(path)
    for batch in parquet.iter_batches(batch_size=4096):
        for row in batch.to_pylist():
            yield row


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
        "prefix_cache_setting": "off",
        "dp_affinity_policy": "stable_hash",
        "latency_backend": runtime["latency_backend"],
        "latency_fallback": runtime["latency_fallback"],
        "operator_backend": runtime["operator_backend"],
        "trace_timestamp_scale": None,
        "trace_target_qps": None,
    }
    errors = [f"effective {field}={config.get(field)!r}, expected {value!r}"
              for field, value in expected.items() if config.get(field, object()) != value]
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
        if worker.get("prefix_cache_effective") is not False:
            errors.append(f"worker {worker.get('worker')} has prefix caching enabled/unknown")
        if worker.get("max_parallem_sum") != serving["max_active_per_replica"]:
            errors.append(f"worker {worker.get('worker')} active-request cap mismatch")
        if worker.get("kv_allocation_mode") != serving["kv_allocation_mode"]:
            errors.append(f"worker {worker.get('worker')} KV allocation mode mismatch")
    return errors


def validate_result(*, output_dir: Path, plan_file: Path, expected_requests: int,
                    terminal_status: str, case: dict[str, Any] | None = None) -> dict[str, Any]:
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
    for row in _rows(output_dir / "arrivals.parquet") if (output_dir / "arrivals.parquet").exists() else ():
        rid = row["request_id"]
        if rid in arrivals:
            issue(f"duplicate arrival {rid}")
        arrivals[rid] = row
    for row in _rows(output_dir / "requests.parquet") if (output_dir / "requests.parquet").exists() else ():
        rid = row["request_id"]
        if rid in finals:
            issue(f"duplicate final {rid}")
        finals[rid] = row
    if set(finals) != set(arrivals):
        issue(f"final IDs differ from observed arrivals: {len(finals)} vs {len(arrivals)}")
    unreached_file = output_dir / "unreached_plan.parquet"
    unreached = ({row["request_id"] for row in _rows(unreached_file)}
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
            if not _near(row["arrival_s"], plan["timestamp"]):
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
            elif terminal_status == "succeeded":
                issue(f"request {rid} non-successful final in successful case")
    if planned != expected_requests:
        issue(f"plan has {planned} rather than {expected_requests} requests")
    if len(arrivals) + len(unreached) != planned:
        issue("arrived plus unreached count differs from plan")
    if terminal_status == "succeeded" and (len(arrivals) != planned or succeeded != planned):
        issue("successful case lacks all planned arrivals/completions")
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
            for mismatch in compare_effective_config(case, json.loads(engine_result.read_text())):
                issue(mismatch)
        elif terminal_status == "succeeded":
            issue("successful case has no engine result")
    step_count = 0
    if (output_dir / "steps.parquet").exists():
        for step in _rows(output_dir / "steps.parquet"):
            step_count += 1
            if (step["latency_s"] is None or step["latency_s"] < 0
                    or step["kv_blocks_used"] is not None and step["kv_blocks_total"] is not None
                    and (step["kv_blocks_used"] < 0 or step["kv_blocks_used"] > step["kv_blocks_total"])):
                issue(f"invalid latency/KV capacity at step {step_count}")
            if case is not None and step["running"] is not None and step["running"] > case["serving"]["max_active_per_replica"]:
                issue(f"active requests exceed configured cap at step {step_count}")
    if (output_dir / "memory_and_links.parquet").exists():
        for row in _rows(output_dir / "memory_and_links.parquet"):
            for key in ("logical_read_bytes", "logical_write_bytes", "physical_read_bytes",
                        "physical_write_bytes", "queue_wait_s", "service_busy_s",
                        "exposed_stall_s", "occupancy_bytes"):
                if row[key] is not None and row[key] < 0:
                    issue(f"negative resource {key} at sequence {row['sequence']}")
    return {"valid": error_count == 0, "error_count": error_count, "errors": errors,
            "planned_requests": planned, "arrived_requests": len(arrivals),
            "final_requests": len(finals), "unreached_requests": len(unreached),
            "succeeded_requests": succeeded, "arrived_input_tokens": input_total,
            "arrived_output_tokens": output_total,
            "produced_output_tokens": produced_total, "step_count": step_count,
            "terminal_status": terminal_status}
