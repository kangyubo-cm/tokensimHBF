"""Bounded Parquet event sink for the campaign core callback."""
from __future__ import annotations

import json
import os
from collections import Counter
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from .contracts.schema import EVENT_VERSION, validate_event

BASE = [
    ("sequence", pa.int64()), ("sim_time_s", pa.float64()),
    ("replica_id", pa.int32()), ("rank_id", pa.int32()),
]
SCHEMAS = {
    "request_arrival": pa.schema(BASE + [
        ("request_id", pa.int64()), ("source_arrival_s", pa.float64()),
        ("arrival_s", pa.float64()), ("requested_input_tokens", pa.int64()),
        ("requested_output_tokens", pa.int64()), ("session_root_id", pa.string()),
        ("payload_json", pa.string()),
    ]),
    "request_final": pa.schema(BASE + [
        ("request_id", pa.int64()), ("status", pa.string()), ("reason", pa.string()),
        ("source_arrival_s", pa.float64()), ("arrival_s", pa.float64()),
        ("first_scheduled_s", pa.float64()), ("first_token_s", pa.float64()),
        ("completion_s", pa.float64()), ("requested_input_tokens", pa.int64()),
        ("requested_output_tokens", pa.int64()), ("produced_output_tokens", pa.int64()),
        ("ttft_s", pa.float64()), ("tpot_s", pa.float64()), ("e2e_s", pa.float64()),
        ("recomputation_count", pa.int64()), ("recomputed_tokens", pa.int64()),
        ("session_root_id", pa.string()), ("payload_json", pa.string()),
    ]),
    "step": pa.schema(BASE + [
        ("worker", pa.int32()), ("latency_s", pa.float64()),
        ("running", pa.int32()), ("waiting", pa.int32()), ("preempted", pa.int32()),
        ("kv_blocks_used", pa.int64()), ("kv_blocks_total", pa.int64()),
        ("produced_output_tokens", pa.int64()),
        ("output_count_authoritative", pa.bool_()),
        ("payload_json", pa.string()),
    ]),
    "operator": pa.schema(BASE + [
        ("layer", pa.int32()), ("kind", pa.string()), ("operator", pa.string()),
        ("phase", pa.string()), ("status", pa.string()),
        ("shape", pa.string()), ("precision", pa.string()),
        ("source_status", pa.string()), ("source_id", pa.string()),
        ("evidence_grade", pa.string()), ("backend", pa.string()),
        ("calls", pa.int64()), ("flops", pa.float64()), ("bytes", pa.float64()),
        ("weight_bytes", pa.float64()), ("kv_bytes", pa.float64()),
        ("state_read_bytes", pa.float64()), ("state_write_bytes", pa.float64()),
        ("activation_bytes", pa.float64()), ("scale_bytes", pa.float64()),
        ("comm_bytes", pa.float64()), ("engram_bytes", pa.float64()),
        ("compressor_bytes", pa.float64()), ("indexer_bytes", pa.float64()),
        ("latency_s", pa.float64()), ("payload_json", pa.string()),
    ]),
    "resource": pa.schema(BASE + [
        ("resource", pa.string()), ("resource_kind", pa.string()),
        ("tensor_class", pa.string()),
        ("phase", pa.string()), ("source_id", pa.string()),
        ("measurement_semantics", pa.string()),
        ("busy_time_semantics", pa.string()),
        ("status", pa.string()), ("logical_read_bytes", pa.int64()),
        ("logical_write_bytes", pa.int64()), ("physical_read_bytes", pa.int64()),
        ("physical_write_bytes", pa.int64()), ("queue_wait_s", pa.float64()),
        ("service_busy_s", pa.float64()), ("exposed_stall_s", pa.float64()),
        ("occupancy_bytes", pa.int64()), ("payload_json", pa.string()),
    ]),
    "counter": pa.schema(BASE + [("name", pa.string()), ("source_id", pa.string()),
                                  ("measurement_semantics", pa.string()),
                                  ("value", pa.float64()),
                                  ("unit", pa.string()), ("status", pa.string()),
                                  ("payload_json", pa.string())]),
    "capability": pa.schema(BASE + [("component", pa.string()), ("status", pa.string()),
                                     ("source_id", pa.string()),
                                     ("reason", pa.string()), ("payload_json", pa.string())]),
    "detail": pa.schema(BASE + [("window", pa.string()), ("payload_json", pa.string())]),
}
FILENAMES = {
    "request_arrival": "arrivals.parquet",
    "request_final": "requests.parquet",
    "step": "steps.parquet",
    "operator": "operators.parquet",
    "resource": "memory_and_links.parquet",
    "counter": "counters.parquet",
    "capability": "capability.parquet",
    "detail": "detailed_events.parquet",
}
OPERATOR_ADDITIVE = (
    "calls", "flops", "bytes", "weight_bytes", "kv_bytes", "state_read_bytes",
    "state_write_bytes", "activation_bytes", "scale_bytes", "comm_bytes",
    "engram_bytes", "compressor_bytes", "indexer_bytes", "latency_s",
)


class CampaignWriter:
    def __init__(self, output_dir: Path, *, expected_requests: int,
                 batch_rows: int = 2048, counter_min_interval_s: float = 0.0) -> None:
        if batch_rows <= 0:
            raise ValueError("batch_rows must be positive")
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        for name in (*FILENAMES.values(), "event_counts.json", "unreached_plan.parquet"):
            if (self.output_dir / name).exists() or (self.output_dir / (name + ".partial")).exists():
                raise FileExistsError(f"campaign output already exists: {self.output_dir / name}")
        self.expected_requests = expected_requests
        self.batch_rows = batch_rows
        self.buffers: dict[str, list[dict[str, Any]]] = {kind: [] for kind in SCHEMAS}
        self.operator_groups: dict[tuple[Any, ...], dict[str, Any]] = {}
        self.writers: dict[str, pq.ParquetWriter] = {}
        self.counts: Counter[str] = Counter()
        self.final_status_counts: Counter[str] = Counter()
        self.arrivals: dict[int, dict[str, Any]] = {}
        self.final_ids: set[int] = set()
        self.arrived_input_tokens = 0
        self.arrived_output_tokens = 0
        self.completed_output_tokens = 0
        self.last_sequence = -1
        self.closed = False
        # Counter snapshots are cumulative. With a positive interval only one
        # snapshot per (replica, rank) is kept per interval of simulated time,
        # plus each rank's last snapshot at close; differences between kept
        # snapshots stay exact, per-step deltas remain in the resource stream.
        if counter_min_interval_s < 0:
            raise ValueError("counter_min_interval_s must be nonnegative")
        self.counter_min_interval_s = float(counter_min_interval_s)
        self.counter_last_kept_s: dict[tuple[Any, Any], float] = {}
        self.counter_pending: dict[tuple[Any, Any], dict[str, Any]] = {}
        self.counter_snapshots_skipped = 0

    def __call__(self, event: dict[str, Any]) -> None:
        if self.closed:
            raise RuntimeError("writer already closed")
        errors = validate_event(event)
        if errors:
            raise ValueError("invalid campaign event: " + "; ".join(errors))
        seq = event["sequence"]
        if seq <= self.last_sequence:
            raise ValueError("event sequences must strictly increase")
        self.last_sequence = seq
        kind = event["event_type"]
        payload = event["payload"]
        if kind == "request_arrival":
            rid = int(payload["id"])
            if rid in self.arrivals:
                raise ValueError(f"duplicate request arrival {rid}")
            self.arrivals[rid] = {
                "arrival_s": payload.get("arrival_s"),
                "source_arrival_s": payload.get("source_arrival_s"),
                "requested_input_tokens": payload.get("requested_input_tokens"),
                "requested_output_tokens": payload.get("requested_output_tokens"),
                "session_root_id": payload.get("session_root_id"),
            }
            self.arrived_input_tokens += int(payload["requested_input_tokens"])
            self.arrived_output_tokens += int(payload["requested_output_tokens"])
        elif kind == "request_final":
            rid = int(payload["id"])
            if rid not in self.arrivals:
                raise ValueError(f"request_final {rid} has no observed arrival")
            if rid in self.final_ids:
                raise ValueError(f"duplicate request_final {rid}")
            # The core's final payload can omit immutable arrival details; the
            # arrival event is authoritative for them.
            for key, value in self.arrivals[rid].items():
                if key in payload and payload[key] is not None and payload[key] != value:
                    raise ValueError(f"request_final {rid} conflicts with arrival field {key}")
                payload[key] = value
            produced = payload.get("produced_output_tokens")
            if payload.get("status") == "succeeded" and produced != self.arrivals[rid]["requested_output_tokens"]:
                raise ValueError(f"request_final {rid} produced {produced} of "
                                 f"{self.arrivals[rid]['requested_output_tokens']} requested tokens")
            if produced is not None and (int(produced) < 0 or int(produced) > self.arrivals[rid]["requested_output_tokens"]):
                raise ValueError(f"request_final {rid} has impossible produced token count")
            self.final_ids.add(rid)
            self.final_status_counts[str(payload.get("status"))] += 1
            if payload.get("status") == "succeeded":
                self.completed_output_tokens += int(produced)
        if kind == "operator":
            self._aggregate_operator(event)
            self.counts[kind] += 1
            return
        if (kind == "counter" and self.counter_min_interval_s > 0
                and isinstance(payload.get("counters"), dict)):
            owner = (event.get("replica_id"), event.get("rank_id"))
            last = self.counter_last_kept_s.get(owner)
            if last is not None and event["sim_time_s"] - last < self.counter_min_interval_s:
                self.counter_pending[owner] = event
                self.counter_snapshots_skipped += 1
                self.counts[kind] += 1
                return
            self.counter_last_kept_s[owner] = event["sim_time_s"]
            self.counter_pending.pop(owner, None)
        if kind == "counter" and isinstance(payload.get("counters"), dict):
            self._expand_counter(event)
            self.counts[kind] += 1
            return
        row = self._row(kind, event)
        self.buffers[kind].append(row)
        self.counts[kind] += 1
        if len(self.buffers[kind]) >= self.batch_rows:
            self._flush(kind)

    def _expand_counter(self, event: dict[str, Any]) -> None:
        kind = "counter"
        payload = event["payload"]
        if True:
            snapshot_json = json.dumps(payload, ensure_ascii=False,
                                       separators=(",", ":"), allow_nan=False)
            for name, value in payload["counters"].items():
                unit = ("bytes" if "bytes" in name else "seconds" if name.endswith("_s")
                        else "count")
                expanded = {**event, "payload": {**payload, "name": name,
                                                   "value": value, "unit": unit}}
                # Every expanded row keeps the identical original snapshot bytes.
                row = self._row(kind, expanded, payload_json=snapshot_json)
                self.buffers[kind].append(row)
                if len(self.buffers[kind]) >= self.batch_rows:
                    self._flush(kind)

    def _aggregate_operator(self, event: dict[str, Any]) -> None:
        payload = event["payload"]
        # Every non-additive field participates in the key. Unknown future
        # provenance/phase metadata cannot be silently discarded or merged.
        metadata = {name: value for name, value in payload.items()
                    if name not in OPERATOR_ADDITIVE}
        key = (event.get("replica_id"), event.get("rank_id"),
               json.dumps(metadata, sort_keys=True, separators=(",", ":"), allow_nan=False))
        group = self.operator_groups.get(key)
        if group is None:
            group = {"schema_version": EVENT_VERSION, "event_type": "operator",
                     "sequence": event["sequence"], "sim_time_s": event["sim_time_s"],
                     "replica_id": event.get("replica_id"), "rank_id": event.get("rank_id"),
                     "payload": {**metadata, **{field: 0 for field in OPERATOR_ADDITIVE}}}
            self.operator_groups[key] = group
        group["sequence"] = event["sequence"]
        group["sim_time_s"] = event["sim_time_s"]
        sums = group["payload"]
        for field in OPERATOR_ADDITIVE:
            value = payload.get(field)
            if value is None:
                sums[field] = None
            elif sums[field] is not None:
                sums[field] += value
        if len(self.operator_groups) >= 4096:
            self._flush_operator_groups()

    def _flush_operator_groups(self) -> None:
        for event in self.operator_groups.values():
            self.buffers["operator"].append(self._row("operator", event))
            if len(self.buffers["operator"]) >= self.batch_rows:
                self._flush("operator")
        self.operator_groups.clear()

    @staticmethod
    def _row(kind: str, event: dict[str, Any],
             *, payload_json: str | None = None) -> dict[str, Any]:
        payload = event["payload"]
        row: dict[str, Any] = {
            "sequence": event["sequence"], "sim_time_s": event["sim_time_s"],
            "replica_id": event.get("replica_id"), "rank_id": event.get("rank_id"),
            "payload_json": (payload_json if payload_json is not None else
                             json.dumps(payload, ensure_ascii=False,
                                        separators=(",", ":"), allow_nan=False)),
        }
        if kind in ("request_arrival", "request_final"):
            row["request_id"] = int(payload["id"])
            for key in ("arrival_s", "source_arrival_s", "requested_input_tokens",
                        "requested_output_tokens"):
                row[key] = payload.get(key)
            root = payload.get("session_root_id")
            row["session_root_id"] = None if root is None else str(root)
            if kind == "request_final":
                for key in ("status", "reason", "first_scheduled_s", "first_token_s",
                            "completion_s", "produced_output_tokens", "ttft_s", "tpot_s",
                            "e2e_s", "recomputation_count", "recomputed_tokens"):
                    row[key] = payload.get(key)
        elif kind == "step":
            row.update({"worker": payload.get("worker"), "latency_s": payload.get("latency"),
                        "running": payload.get("running"), "waiting": payload.get("waiting"),
                        "preempted": payload.get("preempted"),
                        "kv_blocks_used": payload.get("kv_blocks_used"),
                        "kv_blocks_total": payload.get("kv_blocks_total"),
                        "produced_output_tokens": payload.get("produced_output_tokens"),
                        "output_count_authoritative": payload.get("output_count_authoritative")})
        else:
            for name in SCHEMAS[kind].names:
                if name not in row:
                    row[name] = payload.get(name)
            if kind == "operator":
                row["kind"] = row["kind"] or row["operator"]
                row["operator"] = row["operator"] or row["kind"]
            if kind == "operator" and isinstance(row.get("shape"), (list, tuple, dict)):
                row["shape"] = json.dumps(row["shape"], separators=(",", ":"))
        return row

    def _flush(self, kind: str) -> None:
        rows = self.buffers[kind]
        if not rows:
            return
        writer = self.writers.get(kind)
        if writer is None:
            partial = self.output_dir / (FILENAMES[kind] + ".partial")
            writer = pq.ParquetWriter(partial, SCHEMAS[kind], compression="zstd")
            self.writers[kind] = writer
        # Arrow rejects Python integers above 2**53 when a summary column is
        # float64, even when a particular value is exactly representable.
        # Keep the original integer unchanged in payload_json; explicitly
        # convert only the already-floating summary projection.
        for field in SCHEMAS[kind]:
            if pa.types.is_floating(field.type):
                for row in rows:
                    value = row.get(field.name)
                    if isinstance(value, int):
                        row[field.name] = float(value)
        table = pa.Table.from_pylist(rows, schema=SCHEMAS[kind])
        writer.write_table(table)
        rows.clear()

    def close(self, *, terminal_status: str, reason: str | None = None,
              sim_time_s: float | None = None, plan_file: Path | None = None) -> dict[str, Any]:
        if self.closed:
            raise RuntimeError("writer already closed")
        if terminal_status == "succeeded" and (
            len(self.arrivals) != self.expected_requests or len(self.final_ids) != len(self.arrivals)
            or self.final_status_counts != {"succeeded": self.expected_requests}
        ):
            raise ValueError("cannot mark a case succeeded with missing arrivals or final records")
        # Only observed arrivals are censored. Future plan rows are counted as
        # not reached; assigning them an arrival event would falsify the run.
        for rid, arrival in self.arrivals.items():
            if rid in self.final_ids:
                continue
            self({"schema_version": EVENT_VERSION, "event_type": "request_final",
                  "sequence": self.last_sequence + 1,
                  "sim_time_s": sim_time_s if sim_time_s is not None else float(arrival["arrival_s"] or 0),
                  "replica_id": None, "rank_id": None,
                  "payload": {"id": rid, "status": terminal_status, "reason": reason,
                              "produced_output_tokens": None,
                              "first_scheduled_s": None, "first_token_s": None,
                              "completion_s": None, "ttft_s": None, "tpot_s": None,
                              "e2e_s": None}})
        self._flush_operator_groups()
        # Each rank's latest cumulative snapshot is always kept.
        for event in sorted(self.counter_pending.values(), key=lambda item: item["sequence"]):
            self._expand_counter(event)
        self.counter_pending.clear()
        for kind in SCHEMAS:
            self._flush(kind)
        for kind, writer in self.writers.items():
            writer.close()
            os.replace(self.output_dir / (FILENAMES[kind] + ".partial"),
                       self.output_dir / FILENAMES[kind])
        self.closed = True
        summary = {"expected_requests": self.expected_requests,
                   "observed_arrivals": len(self.arrivals),
                   "final_records": len(self.final_ids),
                   "not_arrived": self.expected_requests - len(self.arrivals),
                   "event_counts": dict(self.counts), "terminal_status": terminal_status,
                   "final_status_counts": dict(self.final_status_counts),
                   "arrived_input_tokens": self.arrived_input_tokens,
                   "arrived_output_tokens": self.arrived_output_tokens,
                   "completed_output_tokens": self.completed_output_tokens,
                   "reason": reason, "last_sequence": self.last_sequence,
                   "counter_min_interval_s": self.counter_min_interval_s,
                   "counter_snapshots_skipped": self.counter_snapshots_skipped}
        if summary["not_arrived"] < 0:
            raise ValueError("observed more arrivals than planned")
        if plan_file is not None:
            summary["unreached_plan_rows"] = self._write_unreached_plan(plan_file)
            if summary["unreached_plan_rows"] != summary["not_arrived"]:
                raise ValueError("unreached plan row count differs from expected-arrived")
        (self.output_dir / "event_counts.json").write_text(json.dumps(summary, indent=2) + "\n",
                                                              encoding="utf-8")
        return summary

    def _write_unreached_plan(self, plan_file: Path) -> int:
        """Record plans beyond a timeout without inventing arrival events."""
        schema = pa.schema([
            ("request_id", pa.int64()), ("planned_arrival_s", pa.float64()),
            ("source_arrival_s", pa.float64()),
            ("requested_input_tokens", pa.int64()),
            ("requested_output_tokens", pa.int64()),
            ("status", pa.string()),
        ])
        writer = None
        buffer: list[dict[str, Any]] = []
        count = total = 0
        partial = self.output_dir / "unreached_plan.parquet.partial"
        with Path(plan_file).open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                total += 1
                rid = int(row["request_id"])
                if rid in self.arrivals:
                    continue
                buffer.append({"request_id": rid, "planned_arrival_s": row["timestamp"],
                               "source_arrival_s": row["source_timestamp"],
                               "requested_input_tokens": row["input_length"],
                               "requested_output_tokens": row["output_length"],
                               "status": "not_arrived_before_termination"})
                count += 1
                if len(buffer) >= self.batch_rows:
                    if writer is None:
                        writer = pq.ParquetWriter(partial, schema, compression="zstd")
                    writer.write_table(pa.Table.from_pylist(buffer, schema=schema))
                    buffer.clear()
        if total != self.expected_requests:
            raise ValueError("plan row count differs from case expected_requests")
        if buffer:
            if writer is None:
                writer = pq.ParquetWriter(partial, schema, compression="zstd")
            writer.write_table(pa.Table.from_pylist(buffer, schema=schema))
        if writer is not None:
            writer.close()
            os.replace(partial, self.output_dir / "unreached_plan.parquet")
        return count
