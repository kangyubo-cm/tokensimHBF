"""A0 finite HBM residency and shared-array service for analytical steps."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from TokenSim.config.cache_config import CacheConfig
from TokenSim.errors import ConfigurationError, WorkspaceInfeasibleError
from TokenSim.hardware.device import PRIMARY_TIER, DeviceSpec, dtype_bytes
from TokenSim.hardware.memory_fabric import SerialResource
from TokenSim.hardware.prefix_state import (
    PrefixSnapshotStore, requires_prefix_snapshot, snapshot_layout,
)


@dataclass(frozen=True)
class HBMResidentProfile:
    architecture_id: str
    mode: str
    device_id: str
    source_id: str
    capacity_bytes: int
    array_read_bytes_per_s: float
    array_write_bytes_per_s: float
    initial_weights: str
    prefix_snapshot_capacity_bytes_per_rank: int = 0
    notes: str = ""

    @classmethod
    def from_file(cls, path: str | Path) -> "HBMResidentProfile":
        raw = json.loads(Path(path).read_text())
        if raw.pop("schema_version", None) != 1:
            raise ConfigurationError("HBM resident profile needs schema_version=1")
        unknown = set(raw) - set(cls.__dataclass_fields__)
        if unknown:
            raise ConfigurationError(f"unknown HBM resident fields {sorted(unknown)}")
        profile = cls(**raw)
        profile.validate()
        return profile

    def validate(self) -> None:
        if (self.mode != "hbm_resident" or self.initial_weights != "resident_hbm"
                or self.capacity_bytes <= 0 or self.array_read_bytes_per_s <= 0
                or self.array_write_bytes_per_s <= 0):
            raise ConfigurationError("A0 requires positive resident HBM capacity/read/write service")
        if self.prefix_snapshot_capacity_bytes_per_rank < 0:
            raise ConfigurationError("A0 prefix snapshot quota cannot be negative")
        if self.array_read_bytes_per_s != self.array_write_bytes_per_s:
            raise ConfigurationError("A0 first round has one shared HBM read/write array cap")


class HBMResidentMemorySystem:
    def __init__(self, profile: HBMResidentProfile, model, device: DeviceSpec,
                 cache_config: CacheConfig) -> None:
        profile.validate()
        if (device.device_id != profile.device_id
                or device.memory_capacity_bytes.value != profile.capacity_bytes
                or device.memory_bandwidth_bytes_per_s.value != profile.array_read_bytes_per_s
                or any(device.tier_for(kind) != PRIMARY_TIER
                       for kind in ("weights", "kv_cache", "linear_state"))):
            raise ConfigurationError("A0 device, HBM profile and tensor placement disagree")
        self.profile = profile
        self.model = model
        self.device = device
        self.cache_config = cache_config
        self.prefix_snapshot_required = requires_prefix_snapshot(model, cache_config)
        quota = cache_config.prefix_snapshot_capacity_bytes
        if cache_config.prefix_caching and self.prefix_snapshot_required and quota <= 0:
            raise ConfigurationError("A0 prefix-on needs a finite non-KV state snapshot quota")
        self.prefix_store = PrefixSnapshotStore(quota)
        self.prefix_active_requests: set[int] = set()
        self.prefix_pins_by_request: dict[int, tuple] = {}
        self.capacity_bytes = profile.capacity_bytes - device.memory_reserved_bytes.value
        self.weight_bytes = math.ceil(cache_config.model_param_size)
        if self.weight_bytes >= self.capacity_bytes:
            raise WorkspaceInfeasibleError("A0 resident weights leave no HBM for request state")
        self.array = SerialResource("hbm-array-shared-bus", profile.array_read_bytes_per_s)
        self.block_manager = None
        self.request_tokens: dict[int, int] = {}
        self.stats = {"steps": 0, "hbm_logical_read_bytes": 0,
                      "hbm_logical_write_bytes": 0,
                      "kv_persistent_write_bytes": 0,
                      "prefix_snapshot_write_bytes": 0,
                      "prefix_snapshot_padding_write_bytes": 0,
                      "prefix_snapshot_restores": 0,
                      "prefix_snapshot_publish_rejected": 0,
                      "peak_resident_bytes": self.weight_bytes,
                      "exposed_stall_s": 0.0}
        c = cache_config
        model = self.model
        tp = c.parallel_config.tensor_parallel_size
        local_inter = math.ceil(model.intermediate_size / tp)
        ffn_temporary = model.ffn_projection_count * local_inter + model.hidden_size
        mixer_temporary = model.hidden_size
        if model.linear_attention is not None:
            mixer_temporary = max(mixer_temporary,
                                  model.linear_attention.input_projection_features(tp))
        elif model.sparse_attention is not None:
            sparse = model.sparse_attention
            mixer_temporary = (
                sparse.hyperconnection_streams * model.hidden_size
                + math.ceil(model.num_attention_heads / tp) * model.head_dim
                + math.ceil(sparse.indexer_dim * model.num_attention_heads / tp)
            )
        intermediate = max(ffn_temporary, mixer_temporary)
        self.activation_workspace_bytes_per_token = math.ceil(
            (2 * model.hidden_size + intermediate)
            * dtype_bytes(model.activation_dtype)
        )
        self.fixed_workspace_bytes = 0
        self.dequant_workspace_bytes = (
            int(device.analytical.get("w4a16_dequant_workspace_bytes_per_stack", 0))
            if model.module_dtype("routed_expert") in {"nvfp4_a8", "int4_wo"}
            and ("nvfp4" not in device.peak_compute
                 or model.module_dtype("routed_expert") == "int4_wo") else 0
        )
        self.fixed_workspace_bytes += self.dequant_workspace_bytes
        self.stats["w4a16_dequant_workspace_reserved_bytes"] = (
            self.dequant_workspace_bytes
        )
        if model.sparse_attention is not None:
            sparse = model.sparse_attention
            self.fixed_workspace_bytes += sparse.score_workspace_bytes_per_stack * 8
            self.activation_workspace_bytes_per_token += 4 * (
                sparse.indexer_topk + sparse.candidate_topk_blocks
            )
        if model.engram is not None:
            self.activation_workspace_bytes_per_token += (
                model.engram.allreduce_bf16_bytes_per_token_per_layer()
            )

    def _request_state_bytes(self, request_id: int, tokens: int) -> int:
        c = self.cache_config
        state = tokens * c.size_per_token
        if c.sliding_bytes_per_token:
            state += c.sliding_bytes_per_token * min(tokens,
                                                     c.sliding_window + c.block_size)
        state += c.linear_state_bytes + c.sparse_compressor_state_bytes
        if self.model.sparse_attention is not None:
            state += self.model.sparse_attention.compressed_history_bytes(
                tokens, self.model.kv_cache_dtype, c.stage_layers
            )
        return math.ceil(state)

    def bind_block_manager(self, manager) -> None:
        self.block_manager = manager

    def has_prefix_snapshot(self, key) -> bool:
        return not self.prefix_snapshot_required or self.prefix_store.has(key)

    def drop_prefix_snapshot(self, key) -> bool:
        return self.prefix_store.drop(key)

    def restore_prefix(self, req, key, tokens: int, *, keys=(),
                       ready_s: float = 0.0) -> tuple[float, list[dict]]:
        if req.id in self.request_tokens:
            raise ConfigurationError("A0 prefix restore must begin a new request residency")
        if self.prefix_snapshot_required:
            record = self.prefix_store.get(key)
            if record is None or record.tokens != tokens:
                raise ConfigurationError("A0 prefix hit lacks matching state snapshot")
            if not keys or keys[-1] != key or req.id in self.prefix_pins_by_request:
                raise ConfigurationError("A0 prefix restore requires a new complete block lineage")
            pinned = []
            for ancestor in keys:
                if not self.prefix_store.pin(ancestor):
                    for earlier in pinned:
                        self.prefix_store.unpin(earlier)
                    raise ConfigurationError("A0 prefix lineage lost its backing snapshot")
                pinned.append(ancestor)
            self.prefix_pins_by_request[req.id] = tuple(pinned)
        # The A0 snapshot resides in HBM. The analytical next-step state
        # read already traverses the shared HBM array; a separate preload
        # would charge those same bytes twice.
        self.request_tokens[req.id] = tokens
        self.prefix_active_requests.add(req.id)
        self.stats["prefix_snapshot_restores"] += 1
        return ready_s, []

    def publish_prefix_step(self, boundaries: list[tuple],
                            ready_s: float) -> tuple[float, list[dict]]:
        if not self.prefix_snapshot_required:
            return ready_s, []
        cursor = ready_s
        written = 0
        busy = wait = 0.0
        for key, tokens, previous_tokens, _ in boundaries:
            if self.prefix_store.has(key):
                self.prefix_store.get(key)
                continue
            layout = snapshot_layout(self.model, self.cache_config,
                                     tokens, previous_tokens)
            accepted, _ = self.prefix_store.publish(key, layout)
            if not accepted:
                self.stats["prefix_snapshot_publish_rejected"] += 1
                continue
            reservation = self.array.reserve(
                cursor, logical_bytes=layout.stored_bytes, direction="write"
            )
            cursor = reservation.end_s
            written += layout.stored_bytes
            busy += reservation.busy_s
            wait += reservation.queue_wait_s
        self.stats["prefix_snapshot_write_bytes"] += written
        if not written:
            return cursor, []
        return cursor, [{
            "resource": self.array.name, "resource_kind": "hbm_array",
            "tensor_class": "prefix_state_snapshot", "phase": "snapshot_commit",
            "source_id": self.profile.source_id, "status": "modeled",
            "evidence_grade": "D", "measurement_semantics": "delta_per_step",
            "busy_time_semantics": "per_resource",
            "logical_read_bytes": 0, "logical_write_bytes": written,
            "physical_read_bytes": 0, "physical_write_bytes": written,
            "queue_wait_s": wait, "service_busy_s": busy,
            "exposed_stall_s": None, "occupancy_bytes": self.prefix_store.used_bytes,
            "capacity_bytes": self.prefix_store.capacity_bytes,
        }]

    def _known_kv_writes(self, transitions: list[tuple[int, int]]) -> dict[str, int]:
        c = self.cache_config
        writes = {"full_kv": 0, "window_kv": 0,
                  "compressed_main": 0, "compressed_index_key": 0}
        sparse = self.model.sparse_attention
        for start, through in transitions:
            count = through - start
            writes["full_kv"] += count * c.size_per_token
            writes["window_kv"] += count * c.sliding_bytes_per_token
            if sparse is None:
                continue
            element_bytes = dtype_bytes(self.model.kv_cache_dtype)
            main_bytes = sparse.compressed_entry_bytes or sparse.compressed_dim * element_bytes
            index_bytes = sparse.indexer_entry_bytes or sparse.indexer_dim * element_bytes
            for layer in sparse.actual_kv_source_layers:
                ratio = sparse.compress_ratios[layer]
                writes["compressed_main"] += (
                    through // ratio - start // ratio
                ) * main_bytes
            for layer in sparse.actual_index_cache_source_layers:
                ratio = sparse.compress_ratios[layer]
                writes["compressed_index_key"] += (
                    through // ratio - start // ratio
                ) * index_bytes
        return writes

    def process_step(self, requests: list[Any], start_s: float,
                     baseline_latency_s: float, *, lm_head_latency_s: float = 0.0,
                     step_report: dict[str, Any] | None = None) -> dict[str, Any]:
        if not requests:
            return {"exposed_stall_s": 0.0, "resource_events": [], "counter": {}}
        if step_report is None or baseline_latency_s < 0:
            raise ConfigurationError("A0 needs a nonnegative analytical step with work counters")
        prefill = int(step_report.get("prefill_tokens", 0))
        decode = int(step_report.get("decode_tokens", 0))
        phase = "mixed" if prefill and decode else "prefill" if prefill else "decode"
        transitions = []
        for req in requests:
            start = int(req.num_computed_tokens)
            before = self.request_tokens.get(req.id)
            if before is None and start:
                raise ConfigurationError(
                    f"A0 request {req.id} skipped {start} tokens without a resident snapshot"
                )
            if before is not None and start != before:
                raise ConfigurationError(
                    f"A0 request {req.id} non-causal step: resident={before}, scheduled={start}"
                )
            through = int(req.num_computed_tokens) + int(req.step_tokens)
            self.request_tokens[req.id] = through
            self.prefix_active_requests.add(req.id)
            transitions.append((start, through))
        token_tile = sum(int(req.step_tokens) for req in requests)
        if self.block_manager is None:
            kv_resident = sum(tokens * self.cache_config.size_per_token
                              for tokens in self.request_tokens.values())
        else:
            kv_resident = (self.block_manager.unique_resident_kv_blocks()
                           * self.cache_config.block_size
                           * self.cache_config.size_per_token)
        nonblock_state = sum(
            self._request_state_bytes(req_id, tokens)
            - tokens * self.cache_config.size_per_token
            for req_id, tokens in self.request_tokens.items()
        )
        request_state = kv_resident + nonblock_state
        workspace = (self.fixed_workspace_bytes
                     + token_tile * self.activation_workspace_bytes_per_token)
        resident = self.weight_bytes + request_state + workspace + self.prefix_store.used_bytes
        if resident > self.capacity_bytes:
            raise WorkspaceInfeasibleError(
                f"A0 resident set {resident} B exceeds usable HBM {self.capacity_bytes} B"
            )
        self.stats["peak_resident_bytes"] = max(self.stats["peak_resident_bytes"], resident)
        writes = self._known_kv_writes(transitions)
        structural_kv_write = sum(writes.values())
        self.stats["kv_persistent_write_bytes"] += structural_kv_write
        kv_total = max(structural_kv_write,
                       max(0, round(float(step_report.get("kv_bytes", 0.0)))))
        state_total = max(0, round(float(step_report.get("state_bytes", 0.0))))
        known = [
            ("weights", max(0, round(float(step_report.get("weight_bytes", 0.0)))), 0),
            ("engram_table", max(0, round(float(step_report.get("engram_weight_bytes", 0.0)))), 0),
            ("quant_scale", max(0, round(float(step_report.get("scale_bytes", 0.0)))), 0),
        ]
        total_only = []
        if self.model.sparse_attention is None and not self.cache_config.sliding_bytes_per_token:
            known.append(("kv_full", max(0, kv_total - writes["full_kv"]),
                          writes["full_kv"]))
        elif kv_total:
            total_only.append(("kv_mixed_or_sparse_total", kv_total))
        if state_total:
            total_only.append(("recurrent_or_compressor_state_total", state_total))
        activation_total = max(0, round(float(step_report.get("activation_bytes", 0.0))))
        if activation_total:
            total_only.append(("activation_total", activation_total))
        cursor = start_s
        resources = []
        for kind, read, write in known:
            for direction, bytes_ in (("read", read), ("write", write)):
                if not bytes_:
                    continue
                reservation = self.array.reserve(
                    cursor, logical_bytes=bytes_, direction=direction
                )
                cursor = reservation.end_s
                resources.append({
                    "resource": self.array.name, "resource_kind": "hbm_array",
                    "tensor_class": kind, "phase": phase,
                    "source_id": self.profile.source_id, "status": "modeled",
                    "evidence_grade": "D", "measurement_semantics": "delta_per_step",
                    "busy_time_semantics": "per_resource",
                    "logical_read_bytes": bytes_ if direction == "read" else 0,
                    "logical_write_bytes": bytes_ if direction == "write" else 0,
                    "physical_read_bytes": bytes_ if direction == "read" else 0,
                    "physical_write_bytes": bytes_ if direction == "write" else 0,
                    "queue_wait_s": reservation.queue_wait_s,
                    "service_busy_s": reservation.busy_s,
                    "exposed_stall_s": None, "occupancy_bytes": None,
                })
                self.stats[f"hbm_logical_{direction}_bytes"] += bytes_
        for kind, bytes_ in total_only:
            reservation = self.array.reserve(
                cursor, logical_bytes=bytes_, direction="read"
            )
            cursor = reservation.end_s
            resources.append({
                "resource": self.array.name, "resource_kind": "hbm_array",
                "tensor_class": kind, "phase": phase,
                "source_id": self.profile.source_id, "status": "modeled_total_only",
                "evidence_grade": "D", "measurement_semantics": "delta_per_step",
                "busy_time_semantics": "per_resource",
                "logical_read_bytes": None, "logical_write_bytes": None,
                "physical_read_bytes": None, "physical_write_bytes": None,
                "logical_total_bytes": bytes_, "physical_total_bytes": bytes_,
                "direction_status": "not_modeled",
                "queue_wait_s": reservation.queue_wait_s,
                "service_busy_s": reservation.busy_s,
                "exposed_stall_s": None, "occupancy_bytes": None,
            })
            self.stats["hbm_total_only_bytes"] = (
                self.stats.get("hbm_total_only_bytes", 0) + bytes_
            )
        exposed = max(0.0, cursor - start_s - baseline_latency_s)
        self.stats["steps"] += 1
        self.stats["exposed_stall_s"] += exposed
        resources.append({
            "resource": "hbm-residency", "resource_kind": "hbm_capacity",
            "tensor_class": "resident_weights_request_state_workspace",
            "phase": phase, "source_id": self.profile.source_id,
            "status": "modeled", "evidence_grade": "D",
            "measurement_semantics": "state_at_step_end",
            "logical_read_bytes": 0, "logical_write_bytes": 0,
            "physical_read_bytes": 0, "physical_write_bytes": 0,
            "queue_wait_s": 0.0, "service_busy_s": 0.0,
            "exposed_stall_s": None, "occupancy_bytes": resident,
            "capacity_bytes": self.capacity_bytes,
        })
        for tensor_class, amount in writes.items():
            if amount:
                resources.append({
                    "resource": "hbm-structural-kv", "resource_kind": "hbm_kv_annotation",
                    "tensor_class": tensor_class, "phase": phase,
                    "source_id": self.profile.source_id,
                    "status": "derived_subset_nonadditive", "evidence_grade": "D",
                    "measurement_semantics": "subset_of_array_traffic_not_additive",
                    "logical_read_bytes": 0, "logical_write_bytes": 0,
                    "physical_read_bytes": 0, "physical_write_bytes": 0,
                    "derived_persistent_write_bytes": amount,
                    "queue_wait_s": 0.0, "service_busy_s": 0.0,
                    "exposed_stall_s": None, "occupancy_bytes": None,
                })
        resources.append({
            "resource": "critical_path", "resource_kind": "critical_path",
            "tensor_class": "all", "phase": phase,
            "source_id": self.profile.source_id, "status": "modeled",
            "evidence_grade": "D", "measurement_semantics": "delta_per_step",
            "logical_read_bytes": 0, "logical_write_bytes": 0,
            "physical_read_bytes": 0, "physical_write_bytes": 0,
            "queue_wait_s": None, "service_busy_s": None,
            "exposed_stall_s": exposed, "occupancy_bytes": None,
        })
        return {"exposed_stall_s": exposed, "resource_events": resources,
                "counter": {"phase": phase, "status": "modeled",
                            "source_id": self.profile.source_id,
                            "measurement_semantics": "cumulative_snapshot",
                            "counters": {**self.stats,
                                         "prefix_snapshot_used_bytes": self.prefix_store.used_bytes,
                                         "prefix_snapshot_capacity_bytes": self.prefix_store.capacity_bytes,
                                         "prefix_snapshot_evictions": self.prefix_store.evictions,
                                         "unique_full_kv_resident_bytes": kv_resident,
                                         "hbm_resident_bytes": resident,
                                         "hbm_capacity_bytes": self.capacity_bytes}},
                "kv_structural_write_bytes": writes,
                "workspace_peak_bytes_per_stack": workspace,
                "hbm_resident_weight_bytes": self.weight_bytes}

    def release_request(self, request_id: int) -> None:
        self.request_tokens.pop(request_id, None)
        self.prefix_active_requests.discard(request_id)
        for key in self.prefix_pins_by_request.pop(request_id, ()):
            self.prefix_store.unpin(key)

    def snapshot(self) -> dict[str, Any]:
        """Cumulative, JSON-safe A0 rank state for final result export."""
        active_state = sum(
            self._request_state_bytes(req_id, tokens)
            - (tokens * self.cache_config.size_per_token
               if self.block_manager is not None else 0)
            for req_id, tokens in self.request_tokens.items()
        )
        cached_or_active_kv = (
            self.block_manager.unique_resident_kv_blocks()
            * self.cache_config.block_size * self.cache_config.size_per_token
            if self.block_manager is not None else 0
        )
        return {
            **self.stats,
            "source_id": self.profile.source_id,
            "architecture_id": self.profile.architecture_id,
            "backing_tier": "hbm",
            "near_cache_tier": "hbm",
            "hbm_capacity_bytes": self.capacity_bytes,
            "hbm_resident_weight_bytes": self.weight_bytes,
            "hbm_active_request_state_bytes": active_state,
            "hbm_cached_or_active_full_kv_bytes": cached_or_active_kv,
            "prefix_snapshot_used_bytes": self.prefix_store.used_bytes,
            "prefix_snapshot_capacity_bytes": self.prefix_store.capacity_bytes,
            "prefix_snapshot_evictions": self.prefix_store.evictions,
            "prefix_snapshot_read_bytes": (
                None if self.cache_config.prefix_caching and self.prefix_snapshot_required
                else 0
            ),
            "prefix_snapshot_read_status": (
                "not_modeled_included_in_analytical_state_work"
                if self.cache_config.prefix_caching and self.prefix_snapshot_required
                else "not_applicable_kv_only"
                if self.cache_config.prefix_caching else "disabled_prefix_off"
            ),
            "hbm_current_resident_bytes": (
                self.weight_bytes + active_state + cached_or_active_kv
                + self.prefix_store.used_bytes
            ),
            "hbm_array_busy_s": self.array.busy_s,
            "hbm_array_queue_wait_s": self.array.queue_wait_s,
            "hbm_array_total_service_bytes": self.array.logical_bytes,
            "direction_status": "known_read_write_plus_total_only_state_activation_sparse",
            "gc_status": "not_applicable_hbm",
            "component_energy_status": "not_modeled",
        }
