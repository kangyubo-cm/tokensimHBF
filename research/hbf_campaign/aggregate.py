"""Rebuild a complete 128-cell inventory and reviewed paired comparisons."""
from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

import pyarrow.parquet as pq

from .contracts.schema import task_run_key, validate_manifest
from .prefix_formal import PREFIX_ON_SCHEMA_VERSION, validate_prefix_on_manifest
from .trace_plan import sha256_file


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _rows(path: Path) -> Iterable[dict[str, Any]]:
    parquet = pq.ParquetFile(path)
    for batch in parquet.iter_batches(batch_size=8192):
        yield from batch.to_pylist()


def _percentile(sorted_values: list[float], p: float) -> float | None:
    if not sorted_values:
        return None
    position = (len(sorted_values) - 1) * p
    low = math.floor(position)
    high = math.ceil(position)
    return sorted_values[low] + (sorted_values[high] - sorted_values[low]) * (position - low)


def _distribution(values: list[float]) -> dict[str, float | int | None]:
    values.sort()
    return {"n": len(values), "mean": statistics.fmean(values) if values else None,
            **{label: _percentile(values, p) for label, p in
               (("p50", 0.5), ("p90", 0.9), ("p95", 0.95), ("p99", 0.99))},
            "max": values[-1] if values else None}


def _summarize_attempt(attempt: Path, case: dict[str, Any]) -> dict[str, Any]:
    requests = attempt / "requests.parquet"
    if not requests.is_file():
        raise ValueError(f"{attempt}: requests.parquet absent")
    window = float(case["trace"]["arrival_window_s"])
    series = {"ttft_s": [], "tpot_s": [], "e2e_s": []}
    input_tokens = output_tokens = completed_request_output_within_window = completed = 0
    first_phase_completed = later_phase_completed = 0
    for row in _rows(requests):
        if row["status"] != "succeeded":
            continue
        completed += 1
        input_tokens += int(row["requested_input_tokens"])
        output_tokens += int(row["produced_output_tokens"])
        if row["completion_s"] <= window:
            completed_request_output_within_window += int(row["produced_output_tokens"])
        if row["arrival_s"] <= 0.1 * window:
            first_phase_completed += 1
        else:
            later_phase_completed += 1
        for field in series:
            if row[field] is not None:
                series[field].append(float(row[field]))
    engine_file = attempt / "engine" / "result_4.0.json"
    engine = _read(engine_file)
    check = _read(attempt / "session_check.json")
    duration = float(engine["duration"])
    visible_before_window = check.get("visible_output_tokens_within_arrival_window")
    last_visible = check.get("last_visible_output_s")
    exact_window_rate = (visible_before_window / window
                         if isinstance(visible_before_window, int)
                         and check.get("visible_output_tokens_total") == output_tokens else None)
    overall_window = max(window, duration, float(last_visible or 0))
    metrics = {
        "planned_requests": case["trace"]["request_count"],
        "completed_requests": completed,
        "completion_rate": completed / case["trace"]["request_count"],
        "input_tokens": input_tokens, "output_tokens": output_tokens,
        "arrival_window_s": window, "simulated_duration_s": duration,
        "drain_s": max(0.0, duration - window),
        "output_tokens_per_arrival_window_s": exact_window_rate,
        "arrival_window_throughput_status": (
            "authoritative_step_visible_tokens" if exact_window_rate is not None
            else "not_modeled_missing_visible_output_time_counts"
        ),
        "completed_request_output_tokens_per_arrival_window_s": (
            completed_request_output_within_window / window
        ),
        "output_tokens_per_overall_s": output_tokens / overall_window,
        "input_tokens_per_overall_s": input_tokens / overall_window,
        "first_10pct_arrival_completed_requests": first_phase_completed,
        "later_90pct_arrival_completed_requests": later_phase_completed,
        **{field: _distribution(values) for field, values in series.items()},
        "energy": engine.get("energy"),
        "operator_match_type_counts": engine.get("operator_match_type_counts"),
    }
    if case.get("serving", {}).get("prefix_cache") is True:
        ranks = engine.get("campaign_memory_per_rank")
        def total(field: str) -> int | float | None:
            if not isinstance(ranks, list) or not ranks:
                return None
            values = [row.get(field) for row in ranks]
            if any(not isinstance(value, (int, float)) or isinstance(value, bool)
                   or not math.isfinite(value) for value in values):
                return None
            return sum(values)
        metrics["prefix_policy_metrics"] = {
            "comparison_interpretation":
                "whole_prefix_serving_strategy_on_vs_off_not_isolated_prefix_hit",
            "reuse_hit_blocks": engine.get("reuse_hit_blocks"),
            "reuse_hit_tokens": engine.get("reuse_hit_tokens"),
            "reuse_miss_blocks": engine.get("reuse_miss_blocks"),
            "prefix_cache_hit_rate": engine.get("prefix_cache_hit_rate"),
            "snapshot_write_bytes_all_ranks": total("prefix_snapshot_write_bytes"),
            "snapshot_padding_write_bytes_all_ranks":
                total("prefix_snapshot_padding_write_bytes"),
            "snapshot_read_bytes_all_ranks": total("prefix_snapshot_read_bytes"),
            "snapshot_read_status": (
                "not_modeled_included_in_analytical_state_work"
                if case.get("architecture", {}).get("id") == "A0"
                and case.get("model", {}).get("id") in {"M1", "M2", "M3", "M4", "M5", "M6"}
                else "not_applicable_kv_only"
                if case.get("architecture", {}).get("id") == "A0"
                else "modeled" if total("prefix_snapshot_read_bytes") is not None
                else "not_modeled_missing_counter"
            ),
            "snapshot_restores_all_ranks": total("prefix_snapshot_restores"),
            "snapshot_used_bytes_at_end_all_ranks": total("prefix_snapshot_used_bytes"),
            "snapshot_capacity_bytes_all_ranks": total("prefix_snapshot_capacity_bytes"),
            "snapshot_component_energy_status":
                "not_modeled_without_measured_component_parameters",
        }
    operators = attempt / "operators.parquet"
    if operators.exists():
        sources = Counter()
        phases = Counter()
        for row in _rows(operators):
            sources[row["source_id"] or "unknown"] += int(row["calls"] or 0)
            phases[row["phase"] or "unknown"] += int(row["calls"] or 0)
        metrics["operator_calls_by_source"] = dict(sources)
        metrics["operator_calls_by_phase"] = dict(phases)
    resources = attempt / "memory_and_links.parquet"
    if resources.exists():
        is_a0 = case["architecture"]["id"] == "A0" if "architecture" in case else False
        traffic: dict[tuple[Any, ...], dict[str, float]] = defaultdict(lambda: defaultdict(float))
        states: dict[tuple[int | None, str], dict[str, Any]] = {}
        annotations: dict[tuple[int | None, str], float] = defaultdict(float)
        for row in _rows(resources):
            semantics = row["measurement_semantics"]
            detail = json.loads(row["payload_json"] or "{}")
            if is_a0 and semantics == "state_at_step_end":
                key = (row["rank_id"], row["resource_kind"])
                previous = states.get(key)
                occupancy = row["occupancy_bytes"]
                if occupancy is None:
                    raise ValueError("A0 occupancy state lacks bytes")
                states[key] = {
                    "rank_id": key[0], "resource_kind": key[1],
                    "final_occupancy_bytes": occupancy if previous is None
                    or row["sequence"] > previous["final_sequence"] else previous["final_occupancy_bytes"],
                    "peak_occupancy_bytes": max(occupancy, previous["peak_occupancy_bytes"])
                    if previous else occupancy,
                    "capacity_bytes": detail.get("capacity_bytes"),
                    "final_sequence": max(row["sequence"], previous["final_sequence"])
                    if previous else row["sequence"],
                    "status": row["status"],
                    "measurement_semantics": semantics,
                }
                continue
            if is_a0 and semantics == "subset_of_array_traffic_not_additive":
                amount = detail.get("derived_persistent_write_bytes")
                if not isinstance(amount, (int, float)) or amount < 0:
                    raise ValueError("A0 nonadditive annotation lacks derived bytes")
                annotations[(row["rank_id"], row["tensor_class"])] += amount
                continue
            if semantics != "delta_per_step":
                raise ValueError("resource totals require explicit delta_per_step rows")
            resource_ids = tuple(detail.get("resource_ids") or ())
            key = (row["rank_id"], row["resource"], row["resource_kind"],
                   row["tensor_class"], row["phase"], row["busy_time_semantics"],
                   resource_ids, row["status"] if is_a0 else None,
                   detail.get("direction_status") if is_a0 else None)
            for field in ("logical_read_bytes", "logical_write_bytes", "physical_read_bytes",
                          "physical_write_bytes", "queue_wait_s", "service_busy_s",
                          "exposed_stall_s"):
                if row[field] is not None:
                    traffic[key][field] += float(row[field])
            if is_a0 and row["status"] == "modeled_total_only":
                for field in ("logical_total_bytes", "physical_total_bytes"):
                    amount = detail.get(field)
                    if not isinstance(amount, (int, float)) or amount < 0:
                        raise ValueError(f"A0 total-only resource lacks {field}")
                    traffic[key][field] += float(amount)
        metrics["resource_totals"] = [
            {"rank_id": key[0], "resource": key[1], "resource_kind": key[2],
             "tensor_class": key[3], "phase": key[4], "busy_time_semantics": key[5],
             "resource_ids": list(key[6]), "delta_sums": dict(values),
             **({"status": key[7], "direction_status": key[8]}
                if is_a0 else {})}
            for key, values in sorted(traffic.items(), key=lambda item: str(item[0]))
        ]
        if is_a0:
            metrics["resource_state_by_rank"] = [
                state for _, state in sorted(states.items(), key=lambda item: str(item[0]))
            ]
            metrics["resource_nonadditive_annotations"] = [
                {"rank_id": key[0], "tensor_class": key[1],
                 "derived_persistent_write_bytes": value,
                 "status": "derived_subset_nonadditive"}
                for key, value in sorted(annotations.items(), key=lambda item: str(item[0]))
            ]
    counters = attempt / "counters.parquet"
    if counters.exists():
        final_snapshots: dict[tuple[int | None, str], dict[str, Any]] = {}
        for row in _rows(counters):
            if row["measurement_semantics"] != "cumulative_snapshot":
                raise ValueError("counter snapshots must be labeled cumulative_snapshot")
            key = (row["rank_id"], row["name"])
            if key not in final_snapshots or row["sequence"] > final_snapshots[key]["sequence"]:
                final_snapshots[key] = row
        metrics["counter_final_by_rank"] = [
            {"rank_id": key[0], "name": key[1], "value": row["value"],
             "unit": row["unit"], "source_id": row["source_id"]}
            for key, row in sorted(final_snapshots.items(), key=lambda item: str(item[0]))
        ]
    snapshots = metrics.get("counter_final_by_rank") or []
    dirty_values = [row.get("value") for row in snapshots
                    if row.get("name") == "dirty_writebacks"]
    dirty_total = (
        sum(dirty_values)
        if dirty_values and all(isinstance(value, (int, float))
                                and math.isfinite(value) and value >= 0
                                for value in dirty_values)
        else None
    )
    metrics["metric_qualification"] = {
        "dirty_writebacks_final_sum_across_ranks": dirty_total,
        "tensor_class_read_busy_queue": (
            "not_compared_without_off_version_attribution_review_when_dirty"
            if dirty_total is not None and dirty_total > 0
            else "no_dirty_writeback_observed" if dirty_total == 0
            else "not_modeled_missing_dirty_writeback_counter"
        ),
        "cross_version_energy": (
            "not_comparable_without_scale_byte_utilization_review"
        ),
        "component_energy": "not_modeled_without_measured_component_parameters",
        "raw_resource_events_preserved": True,
    }
    return metrics


def _reviewed(attempt: Path, case: dict[str, Any], manifest_sha: str,
              review_file: Path, *, terminal: str = "succeeded") -> bool:
    if not review_file.is_file():
        return False
    review = _read(review_file)
    check_file = attempt / "session_check.json"
    attempt_manifest_file = attempt / "manifest.json"
    status_file = attempt / "status.json"
    if not all(path.is_file() for path in (check_file, attempt_manifest_file, status_file)):
        return False
    check = _read(check_file)
    attempt_manifest = _read(attempt_manifest_file)
    status = _read(status_file)
    identity = attempt_manifest.get("identity") or {}
    common = (
        review.get("state") == "approved" and review.get("reviewer") == "manager"
        and review.get("manifest_file_sha256") == manifest_sha
        and review.get("configuration_sha256") == case["configuration_sha256"]
        and review.get("code_commit") == case["code"]["commit"]
        and review.get("selected_attempt") == attempt.name
        and review.get("session_check_sha256") == sha256_file(check_file)
        and attempt_manifest.get("mode") == "formal"
        and identity.get("manifest_file_sha256") == manifest_sha
        and (identity.get("case") or {}).get("configuration_sha256")
            == case["configuration_sha256"]
        and status.get("state") == terminal
        and status.get("session_check_valid") is True
        and check.get("valid") is True
        and check.get("terminal_status") == terminal
        and check.get("planned_requests") == case["trace"]["request_count"]
    )
    if not common:
        return False
    if terminal == "succeeded":
        return (check.get("arrived_input_tokens") == case["trace"]["input_tokens"]
                and check.get("produced_output_tokens") == case["trace"]["output_tokens"])
    if terminal == "capacity_limited":
        receipt = attempt / "capacity_preflight.json"
        return (
            case.get("expected_capacity_preflight") is not None
            and receipt.is_file()
            and review.get("capacity_preflight_sha256") == sha256_file(receipt)
            and check.get("arrived_requests") == 0
            and check.get("final_requests") == 0
            and check.get("unreached_requests") == case["trace"]["request_count"]
            and check.get("arrived_input_tokens") == 0
            and check.get("arrived_output_tokens") == 0
            and check.get("produced_output_tokens") == 0
            and check.get("step_count") == 0
            and check.get("visible_output_tokens_total") == 0
        )
    return False


def summarize_campaign(*, manifest_file: Path, results_root: Path,
                       review_dir: Path) -> dict[str, Any]:
    manifest_sha = sha256_file(manifest_file)
    manifest = _read(manifest_file)
    is_prefix_on = manifest.get("schema_version") == PREFIX_ON_SCHEMA_VERSION
    problems = (validate_prefix_on_manifest(manifest)
                if is_prefix_on else validate_manifest(manifest))
    if problems:
        raise ValueError("invalid 128-case manifest: " + "; ".join(problems[:10]))
    ready_ids = set(manifest.get("formal_ready_case_ids") or ()) if is_prefix_on else None
    cells = []
    for case in manifest["cases"]:
        cid = case["case_id"]
        key = task_run_key("formal", cid, manifest_sha,
                           case["configuration_sha256"], case["code"]["commit"])
        base = results_root / cid / key
        attempts = sorted(base.glob("attempt-*")) if base.is_dir() else []
        entry: dict[str, Any] = {
            "case_id": cid, "run_key": key, "manifest_file_sha256": manifest_sha,
            "priority": case["priority"], "model": case["model"]["id"],
            "architecture": case["architecture"]["id"], "trace": case["trace"]["id"],
            "capability_state": case["capability"]["state"],
            "attempts": [p.name for p in attempts], "metrics": None,
        }
        if not attempts:
            entry["state"] = (
                "configuration_pending"
                if case["capability"]["state"] != "supported"
                or is_prefix_on and cid not in ready_ids
                else "not_run"
            )
        else:
            review_file = review_dir / f"{key}.json"
            if len(attempts) > 1:
                selected = _read(review_file).get("selected_attempt") if review_file.is_file() else None
                matches = [path for path in attempts if path.name == selected]
                if len(matches) != 1:
                    entry["state"] = "multiple_attempts_requires_review_selection"
                    cells.append(entry)
                    continue
                attempt = matches[0]
            else:
                attempt = attempts[0]
            entry["selected_attempt"] = attempt.name
            status_file, check_file = attempt / "status.json", attempt / "session_check.json"
            status = _read(status_file) if status_file.exists() else {}
            check = _read(check_file) if check_file.exists() else {}
            entry["attempt_state"] = status.get("state", "missing_status")
            entry["attempt_reason"] = status.get("reason")
            if status.get("state") == "capacity_limited":
                receipt = attempt / "capacity_preflight.json"
                if receipt.is_file():
                    capacity = _read(receipt)
                    entry["capacity_preflight"] = {
                        "receipt_sha256": sha256_file(receipt),
                        "oversized_request_ids": [
                            row["request_id"] for row in
                            capacity.get("oversized_requests", ())
                        ],
                        "engine_event_count": capacity.get("engine_event_count"),
                    }
                if check.get("valid") is not True:
                    entry["state"] = "failed_session_check"
                elif not _reviewed(attempt, case, manifest_sha, review_file,
                                   terminal="capacity_limited"):
                    entry["state"] = "awaiting_manager_review"
                else:
                    entry["state"] = "reviewed_capacity_limited"
            elif status.get("state") != "succeeded":
                entry["state"] = status.get("state", "failed")
            elif check.get("valid") is not True:
                entry["state"] = "failed_session_check"
            elif not _reviewed(attempt, case, manifest_sha, review_file):
                entry["state"] = "awaiting_manager_review"
            else:
                entry["state"] = "reviewed_succeeded"
                entry["metrics"] = _summarize_attempt(attempt, case)
        cells.append(entry)
    by_cell = {(item["model"], item["architecture"], item["trace"]): item for item in cells}
    comparisons = []
    for model in {case["model"]["id"] for case in manifest["cases"]}:
        for trace in {case["trace"]["id"] for case in manifest["cases"]}:
            for baseline, candidate in (("A0", "A1"), ("A0", "A2"),
                                        ("A0", "A3"), ("A2", "A3")):
                first, second = by_cell[(model, baseline, trace)], by_cell[(model, candidate, trace)]
                record: dict[str, Any] = {"model": model, "trace": trace,
                                          "baseline": baseline, "candidate": candidate}
                if first["state"] == second["state"] == "reviewed_succeeded":
                    metrics = {}
                    for metric, field in (("ttft_mean", "ttft_s"), ("tpot_mean", "tpot_s"),
                                          ("e2e_mean", "e2e_s")):
                        a = first["metrics"][field]["mean"]
                        b = second["metrics"][field]["mean"]
                        metrics[metric + "_ratio"] = b / a if a and b is not None else None
                    a = first["metrics"]["output_tokens_per_overall_s"]
                    b = second["metrics"]["output_tokens_per_overall_s"]
                    metrics["output_throughput_ratio"] = b / a if a else None
                    record.update({"state": "comparable", "ratios": metrics})
                else:
                    record.update({"state": "incomplete_pair", "baseline_state": first["state"],
                                   "candidate_state": second["state"], "ratios": None})
                comparisons.append(record)
    return {"schema_version": "hbf-campaign-aggregate-v1",
            "manifest_file_sha256": manifest_sha, "case_count": len(cells),
            "status_counts": dict(Counter(item["state"] for item in cells)),
            "capacity_limited_attempt_count": sum(
                item.get("attempt_state") == "capacity_limited" for item in cells
            ),
            "cells": cells, "comparisons": comparisons,
            "evidence_scope": "reviewed simulation predictions; no transfer of A6000 real-hardware accuracy"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--review-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    summary = summarize_campaign(manifest_file=args.manifest,
                                 results_root=args.results_root,
                                 review_dir=args.review_dir)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                        encoding="utf-8")
    print(json.dumps({"manifest_file_sha256": summary["manifest_file_sha256"],
                      "case_count": summary["case_count"],
                      "status_counts": summary["status_counts"]}))


if __name__ == "__main__":
    main()
