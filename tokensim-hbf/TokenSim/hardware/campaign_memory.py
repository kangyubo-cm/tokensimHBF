"""Explicit HBF/SRAM execution path for a pure recurrent text model.

This first campaign path is intentionally capability-gated: every layer is
GDN2, TP=PP=1, and all weight components name their execution access pattern.
A2 uses stack-local SRAM as the finite near cache; A3 uses finite HBM while
the HBF controller SRAM still has a separate finite staging reservation.
Dirty evictions use HBF page/link/shared-entry resources. The result is an
analytical prediction with a disclosed synthetic embedding access stream.
"""

from __future__ import annotations

import json
import hashlib
import math
import os
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterable

from TokenSim.config.layers import FULL, LINEAR
from TokenSim.config.model_config import ModelSpec
from TokenSim.errors import ConfigurationError, WorkspaceInfeasibleError
from TokenSim.hardware.device import DeviceSpec, dtype_bytes
from TokenSim.hardware.memory_fabric import CacheEntry, FiniteLRUCache, MemoryFabric, PagedMedia
from TokenSim.hardware.ssd_media import SSDMedia
from TokenSim.hardware.prefix_state import (
    PrefixSnapshotStore, requires_prefix_snapshot, snapshot_layout, snapshot_pieces,
)


@dataclass(frozen=True)
class MemorySystemProfile:
    architecture_id: str
    mode: str
    device_id: str
    source_id: str
    stacks: int
    media_capacity_bytes_per_stack: int
    controller_sram_bytes_per_stack: int
    weight_tile_bytes: int
    staging_reserved_bytes_per_stack: int
    pipeline_chunk_bytes: int
    staging_slots_per_stack: int
    staging_buffer_bytes_per_slot: int
    page_bytes: int
    planes_per_stack: int
    media_read_bytes_per_s_per_stack: float
    media_write_bytes_per_s_per_stack: float
    read_page_latency_s: float
    write_page_latency_s: float
    h2f_read_bytes_per_s_per_stack: float
    h2f_write_bytes_per_s_per_stack: float
    h2f_latency_s: float
    gpu_shared_entry_bytes_per_s: float
    primary_shared_bus_bytes_per_s: float
    share_primary_entry: bool
    cache_policy: str
    activation_schedule: str
    prefetch_policy: str
    overlap_policy: str
    plane_mapping: str
    initial_weights: str
    initial_request_state: str
    embedding_access_model: str
    embedding_cache_policy: str
    embedding_seed: int
    extra_gc_write_amplification: float
    gc_status: str
    hbm_cache_bytes_per_stack: int | None = None
    hbm_runtime_reserved_bytes_per_stack: int = 0
    hbm_array_read_bytes_per_s: float | None = None
    hbm_array_write_bytes_per_s: float | None = None
    ssd_read_iops_per_stack: float | None = None
    ssd_write_iops_per_stack: float | None = None
    ssd_mixed_iops_per_stack: float | None = None
    ssd_io_coalesce_bytes: int | None = None
    ssd_small_io_curve: tuple[dict[str, Any], ...] | None = None
    ssd_small_io_curve_status: str | None = None
    prefix_snapshot_capacity_bytes_per_rank: int = 0
    notes: str = ""

    @classmethod
    def from_file(cls, path: str | Path) -> "MemorySystemProfile":
        raw = json.loads(Path(path).read_text())
        if raw.pop("schema_version", None) != 1:
            raise ConfigurationError("memory system profile needs schema_version=1")
        known = set(cls.__dataclass_fields__)
        unknown = sorted(set(raw) - known)
        if unknown:
            raise ConfigurationError(f"unknown memory system fields {unknown}")
        try:
            profile = cls(**raw)
        except TypeError as exc:
            raise ConfigurationError(f"incomplete memory system profile: {exc}") from exc
        profile.validate()
        return profile

    def validate(self) -> None:
        if self.mode not in {"hbf_sram", "h3_hbm_hbf", "hbm_ssd"} or self.cache_policy != "lru":
            raise ConfigurationError("this memory path needs hbf_sram, h3_hbm_hbf or hbm_ssd with lru")
        if self.activation_schedule != "token_tile_through_all_layers":
            raise ConfigurationError("activation schedule would need a different live-workspace ledger")
        if self.mode in {"h3_hbm_hbf", "hbm_ssd"}:
            if (self.hbm_cache_bytes_per_stack is None or self.hbm_cache_bytes_per_stack <= 0
                    or self.hbm_array_read_bytes_per_s is None or self.hbm_array_read_bytes_per_s <= 0
                    or self.hbm_array_write_bytes_per_s is None or self.hbm_array_write_bytes_per_s <= 0):
                raise ConfigurationError("H3 needs positive independent HBM capacity/read/write limits")
        if self.mode == "hbm_ssd" and (
            self.ssd_read_iops_per_stack is None or self.ssd_read_iops_per_stack <= 0
            or self.ssd_write_iops_per_stack is None or self.ssd_write_iops_per_stack <= 0
            or self.ssd_mixed_iops_per_stack is None or self.ssd_mixed_iops_per_stack <= 0
            or self.ssd_io_coalesce_bytes is None or self.ssd_io_coalesce_bytes < self.page_bytes
            or self.ssd_io_coalesce_bytes % self.page_bytes
            or not self.ssd_small_io_curve
        ):
            raise ConfigurationError("A1 SSD needs positive IOPS and page-aligned coalescing assumptions")
        if self.mode == "hbm_ssd":
            sizes = [int(row.get("size_bytes", 0)) for row in self.ssd_small_io_curve]
            if (self.ssd_small_io_curve_status != "derived_reference_not_direct_lookup"
                    or sizes != sorted(set(sizes)) or sizes[0] != self.page_bytes
                    or sizes[-1] < 131072
                    or any(row.get("grade") != "D"
                           or float(row.get("qd1_read_latency_us_candidate", 0)) <= 0
                           or float(row.get("qd1_write_latency_us_candidate", 0)) <= 0
                           for row in self.ssd_small_io_curve)):
                raise ConfigurationError("A1 small-IO curve must be ordered and explicitly grade D")
            for row in self.ssd_small_io_curve:
                size = int(row["size_bytes"])
                commands = math.ceil(size / self.ssd_io_coalesce_bytes)
                for direction in ("read", "write"):
                    latency = (self.read_page_latency_s if direction == "read"
                               else self.write_page_latency_s)
                    bandwidth = (self.media_read_bytes_per_s_per_stack
                                 if direction == "read" else self.media_write_bytes_per_s_per_stack)
                    iops = (self.ssd_read_iops_per_stack if direction == "read"
                            else self.ssd_write_iops_per_stack)
                    expected_us = (latency + max(size / bandwidth, commands / iops)) * 1e6
                    recorded_us = float(row[f"qd1_{direction}_latency_us_candidate"])
                    if abs(recorded_us - expected_us) > 0.005:
                        raise ConfigurationError(
                            f"A1 derived {direction} curve at {size} B disagrees with service formula"
                        )
        if (self.prefetch_policy, self.overlap_policy) != (
            "none", "current_layer_fetch_before_compute"
        ):
            raise ConfigurationError("unsupported memory prefetch/overlap policy")
        if self.plane_mapping != "synthetic_round_robin":
            raise ConfigurationError("unsupported HBF plane mapping")
        expected_initial = "backing_ssd" if self.mode == "hbm_ssd" else "backing_hbf"
        if self.initial_weights != expected_initial or self.initial_request_state != "zero_initialized":
            raise ConfigurationError("initial weight placement differs from the backing medium")
        if (self.embedding_access_model, self.embedding_cache_policy) != (
            "deterministic_hash_rows_from_block_ids", "none"
        ):
            raise ConfigurationError("unsupported embedding access model")
        if self.gc_status != "not_modeled" or self.extra_gc_write_amplification != 1.0:
            raise ConfigurationError("GC sensitivity needs a separately versioned profile")
        if self.stacks <= 0 or self.weight_tile_bytes <= 0:
            raise ConfigurationError("memory system stacks and tile bytes must be positive")
        if self.staging_buffer_bytes_per_slot < self.pipeline_chunk_bytes:
            raise ConfigurationError("staging slot cannot be smaller than a pipeline chunk")
        if self.prefix_snapshot_capacity_bytes_per_rank < 0:
            raise ConfigurationError("prefix snapshot quota cannot be negative")
        if self.hbm_runtime_reserved_bytes_per_stack < 0:
            raise ConfigurationError("A1 HBM runtime reserve cannot be negative")
        if self.hbm_runtime_reserved_bytes_per_stack and self.mode != "hbm_ssd":
            raise ConfigurationError("A1-only runtime reserve needs the SSD/HBM profile")
        if (self.staging_reserved_bytes_per_stack < 2 * self.weight_tile_bytes
                + self.staging_slots_per_stack * self.staging_buffer_bytes_per_slot):
            raise ConfigurationError("SRAM reserve must cover double weight tiles and all pipeline chunks")
        if (self.mode == "hbf_sram" and self.staging_reserved_bytes_per_stack
                + self.weight_tile_bytes >= self.controller_sram_bytes_per_stack):
            raise WorkspaceInfeasibleError("no room for even one weight tile beyond staging reserve")
        if (self.mode == "hbm_ssd" and self.staging_reserved_bytes_per_stack
                + self.weight_tile_bytes + self.hbm_runtime_reserved_bytes_per_stack
                >= self.hbm_cache_bytes_per_stack):
            raise WorkspaceInfeasibleError("A1 HBM has no room beyond DMA and weight staging")
        if self.pipeline_chunk_bytes > self.planes_per_stack * self.page_bytes:
            raise ConfigurationError("pipeline chunk exceeds one plane wave")


class HbfSramMemorySystem:
    """One rank's bounded HBF execution state and cumulative resource counters."""

    def __init__(self, profile: MemorySystemProfile, model: ModelSpec, device: DeviceSpec,
                 *, tensor_parallel_size: int = 1, pipeline_parallel_size: int = 1,
                 _hybrid_moe_path: bool = False, _sparse_moe_path: bool = False,
                 _mla_moe_path: bool = False,
                 _dense_attention_path: bool = False) -> None:
        profile.validate()
        if device.device_id != profile.device_id:
            raise ConfigurationError("memory profile device_id does not match worker device")
        backing_tier = "ssd" if profile.mode == "hbm_ssd" else "hbf"
        near_bytes_per_stack = (
            profile.controller_sram_bytes_per_stack if profile.mode == "hbf_sram"
            else profile.hbm_cache_bytes_per_stack
        )
        if device.memory_capacity_bytes.value != profile.stacks * near_bytes_per_stack:
            raise ConfigurationError("device near-memory capacity differs from memory profile")
        if (profile.mode == "h3_hbm_hbf"
                and (device.memory_bandwidth_bytes_per_s.value != profile.hbm_array_read_bytes_per_s
                     or profile.hbm_array_read_bytes_per_s != profile.hbm_array_write_bytes_per_s
                     or profile.hbm_array_read_bytes_per_s != profile.gpu_shared_entry_bytes_per_s)):
            raise ConfigurationError("H3 shared-entry alias requires matching HBM read/write and entry caps")
        if device.tier_capacity(backing_tier) != profile.stacks * profile.media_capacity_bytes_per_stack:
            raise ConfigurationError("device backing capacity differs from memory profile")
        if device.tier_bandwidth(backing_tier) != profile.stacks * profile.media_read_bytes_per_s_per_stack:
            raise ConfigurationError("device backing read ceiling differs from memory profile")
        if (device.tier_for("weights"), device.tier_for("kv_cache"),
                device.tier_for("linear_state")) != (backing_tier,) * 3:
            raise ConfigurationError("finite path needs weights/KV/state on its backing tier")
        if _sparse_moe_path:
            if (pipeline_parallel_size != 1 or not model.is_moe
                    or model.sparse_attention is None):
                raise ConfigurationError("sparse HBF path needs PP=1 and compressed sparse MoE")
        elif _hybrid_moe_path:
            if (pipeline_parallel_size != 1 or not model.is_moe or not model.is_hybrid
                    or model.linear_attention is None
                    or model.linear_attention.kind not in {"gdn", "kda"}):
                raise ConfigurationError("hybrid HBF path needs PP=1, GDN/KDA and full mixers with MoE")
        elif _mla_moe_path:
            if (pipeline_parallel_size != 1 or not model.is_moe or not model.is_mla
                    or any(mixer != FULL for mixer in model.layer_mixers)):
                raise ConfigurationError("MLA+MoE HBF path needs PP=1 and all-full MLA mixers")
        elif _dense_attention_path:
            if (pipeline_parallel_size != 1 or model.is_moe or model.is_mla
                    or any(mixer != FULL for mixer in model.layer_mixers)):
                raise ConfigurationError("dense HBF path needs PP=1 and all-full attention without MoE")
        else:
            if (tensor_parallel_size, pipeline_parallel_size) != (1, 1):
                raise ConfigurationError("this HBF path currently needs TP=PP=1")
            if model.is_moe or model.linear_attention is None or model.linear_attention.kind != "gdn2":
                raise ConfigurationError("this HBF path currently supports pure GDN2 without MoE")
            if any(mixer != LINEAR for mixer in model.layer_mixers):
                raise ConfigurationError("this HBF path needs every layer to be recurrent")
        if not model.weight_components or any(c.access_pattern == "unclassified" for c in model.weight_components):
            raise ConfigurationError("all loaded weight components need an access pattern")
        self.profile = profile
        self.backing_tier = backing_tier
        self.model = model
        self.device = device
        self.tp = tensor_parallel_size
        if (profile.mode == "hbm_ssd" and profile.hbm_runtime_reserved_bytes_per_stack
                and profile.hbm_runtime_reserved_bytes_per_stack * profile.stacks
                != device.memory_reserved_bytes.value):
            raise ConfigurationError("A1 HBM runtime reserve differs from the device catalog")
        self.near_bytes_per_stack = (
            near_bytes_per_stack - profile.hbm_runtime_reserved_bytes_per_stack
        )
        media = [
            SSDMedia(
                f"ssd-drive-{i}", profile.page_bytes, profile.planes_per_stack,
                profile.media_read_bytes_per_s_per_stack,
                profile.media_write_bytes_per_s_per_stack,
                profile.read_page_latency_s, profile.write_page_latency_s,
                read_iops=profile.ssd_read_iops_per_stack,
                write_iops=profile.ssd_write_iops_per_stack,
                mixed_iops=profile.ssd_mixed_iops_per_stack,
                io_coalesce_bytes=profile.ssd_io_coalesce_bytes,
            ) if profile.mode == "hbm_ssd" else PagedMedia(
                f"hbf-stack-{i}", profile.page_bytes, profile.planes_per_stack,
                profile.media_read_bytes_per_s_per_stack,
                profile.media_write_bytes_per_s_per_stack,
                profile.read_page_latency_s, profile.write_page_latency_s,
            ) for i in range(profile.stacks)
        ]
        self.fabric = MemoryFabric(
            media=media,
            link_read_bytes_per_s=profile.h2f_read_bytes_per_s_per_stack,
            link_write_bytes_per_s=profile.h2f_write_bytes_per_s_per_stack,
            link_latency_s=profile.h2f_latency_s,
            shared_entry_bytes_per_s=profile.gpu_shared_entry_bytes_per_s,
            primary_bus_bytes_per_s=profile.primary_shared_bus_bytes_per_s,
            share_primary_entry=profile.share_primary_entry,
            pipeline_chunk_bytes=profile.pipeline_chunk_bytes,
            staging_slots_per_stack=profile.staging_slots_per_stack,
            staging_buffer_bytes_per_slot=profile.staging_buffer_bytes_per_slot,
        )
        if profile.mode == "hbm_ssd":
            # SSD controller direction state is not part of the generic idle
            # template snapshot, so never replay an HBF page-wave template.
            self.fabric.enable_idle_templates = False
        initial_capacity = (
            profile.controller_sram_bytes_per_stack - profile.staging_reserved_bytes_per_stack
            if profile.mode == "hbf_sram" else
            self.near_bytes_per_stack - profile.staging_reserved_bytes_per_stack
            if profile.mode == "hbm_ssd" else self.near_bytes_per_stack
        )
        self.caches = [FiniteLRUCache(initial_capacity) for _ in range(profile.stacks)]
        self.initialized_states: set[tuple[str, int, int]] = set()
        spec = model.linear_attention
        if spec is not None:
            _, local_value_heads = spec.local(tensor_parallel_size)
            self.matrix_state_bytes_per_layer = math.ceil(
                local_value_heads * spec.head_k_dim * spec.head_v_dim * dtype_bytes(spec.state_dtype)
            )
            self.conv_state_bytes_per_layer = math.ceil(
                spec.conv_channel_count(tensor_parallel_size) * max(0, spec.conv_kernel - 1)
                * dtype_bytes(model.activation_dtype)
            )
        else:
            self.matrix_state_bytes_per_layer = 0
            self.conv_state_bytes_per_layer = 0
        self.state_bytes_per_layer = self.matrix_state_bytes_per_layer + self.conv_state_bytes_per_layer
        # Two hidden buffers persist while this token tile crosses all layers.
        # GDN2 projections and SwiGLU FFN temporaries have disjoint lifetimes;
        # reserve the larger live phase, including the FFN down-output tile.
        if spec is not None:
            linear_temporaries = spec.input_projection_features(tensor_parallel_size)
        elif model.sparse_attention is not None:
            sparse = model.sparse_attention
            linear_temporaries = (
                sparse.hyperconnection_streams * model.hidden_size
                + math.ceil(model.num_attention_heads / tensor_parallel_size) * model.head_dim
                + math.ceil(sparse.indexer_dim * model.num_attention_heads / tensor_parallel_size)
            )
        else:
            linear_temporaries = 0
        ffn_temporaries = (
            model.ffn_projection_count * model.intermediate_size + model.hidden_size
        )
        self.activation_workspace_bytes_per_token = math.ceil(
            ((2 + (math.ceil(model.num_layers / model.attn_res_block_size) if model.attn_res_block_size else 0)) * model.hidden_size + max(linear_temporaries, ffn_temporaries))
            * dtype_bytes(model.activation_dtype)
        )

        # Real serving keeps the static model resident in HBM whenever the
        # per-rank model fits.  The backing tier remains the persistent source
        # for tensors that do not fit, but a resident model must not be
        # re-fetched from SSD/HBF on the decode critical path.  Reserve the
        # resident bytes outside the evictable KV/state LRU so dynamic objects
        # cannot evict weights or the embedding table.
        self.model_resident_bytes = sum(
            int(round(component.rank_stored_bytes(tensor_parallel_size, pipeline_parallel_size)))
            for component in model.weight_components if component.access_pattern != "inactive_checkpoint"
        )
        self.pinned_model_bytes_per_stack = [0] * profile.stacks
        self.pin_model_weights_in_hbm = False
        if (profile.mode in {"h3_hbm_hbf", "hbm_ssd"}
                and model.linear_attention is not None and self.model_resident_bytes):
            base, remainder = divmod(self.model_resident_bytes, profile.stacks)
            candidate = [base + int(stack < remainder) for stack in range(profile.stacks)]
            staging = profile.staging_reserved_bytes_per_stack if profile.mode == "hbm_ssd" else 0
            one_token_workspace = math.ceil(
                self.activation_workspace_bytes_per_token / profile.stacks
            )
            # Keep one ordinary cache object of slack so a configuration that
            # merely squeezes the static model into HBM does not silently make
            # the dynamic state/KV path infeasible.
            minimum_dynamic_slack = staging + one_token_workspace + profile.weight_tile_bytes
            if all(candidate[stack] + minimum_dynamic_slack <= self.near_bytes_per_stack
                   for stack in range(profile.stacks)):
                self.pin_model_weights_in_hbm = True
                self.pinned_model_bytes_per_stack = candidate
                for stack, cache in enumerate(self.caches):
                    cache.capacity_bytes -= candidate[stack]

        self.pin_embedding_in_hbm = self.pin_model_weights_in_hbm
        if (not self.pin_model_weights_in_hbm and profile.mode in {"hbm_ssd", "h3_hbm_hbf"}
                and model.attn_res_block_size):
            embedding_bytes = sum(int(round(c.rank_stored_bytes(tensor_parallel_size, pipeline_parallel_size)))
                                  for c in model.weight_components if c.access_pattern == "token_embedding")
            base, remainder = divmod(embedding_bytes, profile.stacks)
            candidate = [base + int(i < remainder) for i in range(profile.stacks)]
            if all(candidate[i] + profile.weight_tile_bytes <= self.caches[i].capacity_bytes for i in range(profile.stacks)):
                self.pin_embedding_in_hbm = True
                self.pinned_model_bytes_per_stack = candidate
                for i, cache in enumerate(self.caches):
                    cache.capacity_bytes -= candidate[i]
        self.weight_tiles = self._weight_tiles()
        self.output_tiles = self._output_tiles()
        self.embedding_row_bytes = math.ceil(model.hidden_size * dtype_bytes(model.module_dtype("embedding")))
        self.stats = {
            "logical_weight_read_bytes": 0, "logical_state_read_bytes": 0,
            "logical_expert_weight_read_bytes": 0,
            "logical_state_write_bytes": 0, "logical_embedding_read_bytes": 0,
            "logical_conv_state_read_bytes": 0, "logical_conv_state_write_bytes": 0,
            "physical_page_read_bytes": 0, "physical_page_write_bytes": 0,
            "h2f_read_bytes": 0, "h2f_write_bytes": 0,
            "cache_hits": 0, "cache_misses": 0, "dirty_writebacks": 0,
            "exposed_stall_s": 0.0, "workspace_peak_bytes_per_stack": 0,
            "internal_token_tiles": 0, "steps": 0,
            "synthetic_embedding_unique_rows": 0,
            "model_pinned_bytes": sum(self.pinned_model_bytes_per_stack),
            "pinned_weight_read_bytes": 0,
            "pinned_embedding_read_bytes": 0,
            "prefix_snapshot_write_bytes": 0,
            "prefix_snapshot_padding_write_bytes": 0,
            "prefix_snapshot_read_bytes": 0,
            "prefix_snapshot_restores": 0,
            "prefix_snapshot_publish_rejected": 0,
        }
        self.prefix_store = PrefixSnapshotStore(
            profile.prefix_snapshot_capacity_bytes_per_rank
        )
        self.prefix_cache_config = None
        self.prefix_snapshot_required = False
        self.prefix_active_requests: set[int] = set()
        self.prefix_restored_state_keys: set[tuple] = set()
        self.prefix_pins_by_request: dict[int, tuple] = {}
        self.prefix_restore_origin: dict[tuple, tuple[object, int]] = {}
        self.prefix_request_root: dict[int, object] = {}
        self.prefix_request_owner: dict[tuple[int, int], int] = {}
        self.prefix_snapshot_owner: dict[tuple[object, int], int] = {}
        self.prefix_snapshot_piece_locations: dict[tuple[object, str, int], tuple] = {}
        self.prefix_snapshot_piece_index: dict[object, tuple[tuple[str, int], ...]] = {}
        self.prefix_history_delta: dict[tuple[object, str, int], tuple[int, int, int]] = {}
        # One output row per (resource kind, tensor class), accumulated in
        # first-touch order; member resource ids keep first-touch order too.
        self._step_resources: dict[tuple[str, str], dict[str, Any]] = {}
        self._step_resource_seen: dict[tuple[str, str], set[str]] = {}
        self._resource_kind_cache: dict[str, str] = {}
        self._step_phase = "unknown"
        self.dequant_workspace_bytes_per_stack = (
            int(device.analytical.get("w4a16_dequant_workspace_bytes_per_stack", 0))
            if model.module_dtype("routed_expert") in {"nvfp4_a8", "int4_wo"}
            and ("nvfp4" not in device.peak_compute
                 or model.module_dtype("routed_expert") == "int4_wo") else 0
        )
        self._current_workspace_bytes_per_stack = (
            profile.staging_reserved_bytes_per_stack
            + self.dequant_workspace_bytes_per_stack
        )
        self.stats["w4a16_dequant_workspace_reserved_bytes_per_stack"] = (
            self.dequant_workspace_bytes_per_stack
        )
        self._extra_workspace_bytes_per_stack = 0
        self.near_occupancy_peak_bytes_per_stack = [0] * profile.stacks
        # Lazy fabric effects and closed-form repetition of identical
        # idle-start wave units (see MemoryFabric lazy mode). Either can be
        # disabled for equivalence checks with TOKENSIM_LAZY_FABRIC=0 or
        # TOKENSIM_PERIODIC_UNITS=0.
        if os.environ.get("TOKENSIM_LAZY_FABRIC", "1") != "0":
            self.fabric.enable_lazy()
        self._periodic_enabled = (
            self.fabric.lazy and os.environ.get("TOKENSIM_PERIODIC_UNITS", "1") != "0"
        )
        self._cpu_layouts_enabled = bool((_hybrid_moe_path or _sparse_moe_path) and os.environ.get("TOKENSIM_CPU_LAYOUTS", "0") == "1")
        self._cpu_kernels = None
        if (_hybrid_moe_path or _sparse_moe_path) and os.environ.get("TOKENSIM_CPU_KERNELS", "0") == "1":
            try:
                from TokenSim.hardware import _cpu_kernels
            except ImportError as exc:
                raise ConfigurationError("native CPU helpers requested; run build_cpu_kernels.py for this Python ABI") from exc
            self._cpu_kernels = _cpu_kernels
        self._cpu_cache_batches = 0
        self._cpu_kv_batches = 0
        self._cpu_record_calls = 0
        self._compiled_waves = None
        self._compiled_frame = None
        self._compiled_defer_rows = False
        self._compiled_wave_plans = {}
        self._compiled_wave_hits = self._compiled_wave_misses = 0
        if self._cpu_kernels is not None and os.environ.get("TOKENSIM_COMPILED_WAVES", "0") == "1":
            from TokenSim.hardware import _wave_executor
            self._compiled_waves = _wave_executor
            from TokenSim.hardware.compiled_waves import configure
            configure(self)
        self._service_packets = None
        if self._cpu_kernels is not None and os.environ.get("TOKENSIM_CPU_SERVICE_PACKETS", "0") == "1":
            from TokenSim.hardware.cpu_service_packets import ServicePackets
            self._service_packets = ServicePackets(self)


    def _record_near_occupancy(self, changed_stack: int | None = None) -> None:
        stacks = range(len(self.caches)) if changed_stack is None else (changed_stack,)
        for stack in stacks:
            cache = self.caches[stack]
            occupied = (self.pinned_model_bytes_per_stack[stack]
                        + cache.occupancy_bytes + self._current_workspace_bytes_per_stack)
            if occupied > self.near_bytes_per_stack:
                raise WorkspaceInfeasibleError(
                    f"stack {stack} near occupancy {occupied} B exceeds {self.near_bytes_per_stack} B"
                )
            self.near_occupancy_peak_bytes_per_stack[stack] = max(
                self.near_occupancy_peak_bytes_per_stack[stack], occupied
            )

    def configure_prefix(self, cache_config) -> None:
        self.prefix_cache_config = cache_config
        self.prefix_snapshot_required = requires_prefix_snapshot(self.model, cache_config)
        if (cache_config.prefix_caching and self.prefix_snapshot_required
                and self.prefix_store.capacity_bytes <= 0):
            raise ConfigurationError("finite prefix-on needs a non-KV snapshot quota")

    def bind_prefix_request(self, req, root_key) -> None:
        """Content-shard non-KV state before its first step, including cold work."""
        previous = self.prefix_request_root.get(req.id)
        if previous is not None and previous != root_key:
            raise ConfigurationError("request prefix root changed after state placement")
        self.prefix_request_root[req.id] = root_key
        for layer in self.prefix_cache_config.stage_layers:
            digest = hashlib.sha256(repr((root_key, layer)).encode()).digest()
            self.prefix_request_owner[(req.id, layer)] = (
                int.from_bytes(digest[:8], "big") % self.profile.stacks
            )

    def _state_stack(self, request_id: int, layer: int) -> int:
        return self.prefix_request_owner.get(
            (request_id, layer), (request_id + layer) % self.profile.stacks,
        )

    def _drop_prefix_metadata(self, key) -> None:
        if self.prefix_cache_config is not None:
            for layer in self.prefix_cache_config.stage_layers:
                self.prefix_snapshot_owner.pop((key, layer), None)
        for kind, layer in self.prefix_snapshot_piece_index.pop(key, ()):
            identity = (key, kind, layer)
            self.prefix_snapshot_piece_locations.pop(identity, None)
            self.prefix_history_delta.pop(identity, None)

    def has_prefix_snapshot(self, key) -> bool:
        return (not self.prefix_snapshot_required
                or (self.prefix_store.has(key) and self.prefix_cache_config is not None
                    and all((key, layer) in self.prefix_snapshot_owner
                            for layer in self.prefix_cache_config.stage_layers)))

    def drop_prefix_snapshot(self, key) -> bool:
        if not self.prefix_snapshot_required:
            return True
        if self.prefix_store.pins.get(key, 0):
            return False
        self.prefix_store.drop(key)
        self._drop_prefix_metadata(key)
        return True

    def restore_prefix(self, req, key, tokens: int, *, keys=(),
                       ready_s: float = 0.0) -> tuple[float, list[dict]]:
        cursor = ready_s
        events: list[dict] = []
        if self.prefix_snapshot_required:
            record = self.prefix_store.get(key)
            if record is None or record.tokens != tokens or not self.has_prefix_snapshot(key):
                raise ConfigurationError("finite prefix hit lacks matching non-KV state snapshot")
            for layer in self.prefix_cache_config.stage_layers:
                if self.prefix_snapshot_owner[(key, layer)] != self._state_stack(req.id, layer):
                    raise ConfigurationError("prefix state backing owner differs from request placement")
            # Recurrent, window, and compressor objects are fetched lazily by
            # the normal per-layer path. Preloading the whole checkpoint here
            # would charge the same backing read twice. The tiny Engram hash
            # lookback has no per-layer _fetch path, so restore it now.
            lookback_reads: list[tuple] = []
            for kind, layer in self.prefix_snapshot_piece_index.get(key, ()):
                if kind == "engram_context":
                    location = self.prefix_snapshot_piece_locations[(key, kind, layer)]
                    stack, offset, size, _, _ = location
                    if offset % self.profile.page_bytes:
                        raise ConfigurationError("Engram snapshot piece is not page-aligned")
                    lookback_reads.append((stack, "read", size, cursor))
            transfers = self.fabric.transfer_many(
                lookback_reads, aggregate=True,
            ) if lookback_reads else []
            if transfers:
                cursor = max(transfer.completion_s for transfer in transfers)
            for transfer in transfers:
                self.stats["prefix_snapshot_read_bytes"] += transfer.logical_bytes
                self.stats["physical_page_read_bytes"] += transfer.physical_media_bytes
                self.stats["h2f_read_bytes"] += transfer.logical_bytes
                for reservation in transfer.reservations:
                    events.append({
                        "resource": reservation.resource,
                        "resource_kind": self._resource_kind(reservation.resource),
                        "tensor_class": "prefix_state_snapshot",
                        "phase": "snapshot_restore", "source_id": self.profile.source_id,
                        "status": "modeled", "evidence_grade": "D",
                        "measurement_semantics": "delta_per_step",
                        "busy_time_semantics": "per_resource",
                        "logical_read_bytes": reservation.logical_bytes,
                        "logical_write_bytes": 0,
                        "physical_read_bytes": reservation.physical_bytes,
                        "physical_write_bytes": 0,
                        "queue_wait_s": reservation.queue_wait_s,
                        "service_busy_s": reservation.busy_s,
                        "exposed_stall_s": None, "occupancy_bytes": None,
                    })
        if self.model.linear_attention is not None:
            for layer, mixer in enumerate(self.model.layer_mixers):
                if mixer != LINEAR:
                    continue
                if self.matrix_state_bytes_per_layer:
                    identity = ("linear_state", req.id, layer)
                    location = self.prefix_snapshot_piece_locations.get(
                        (key, "linear_state", layer)
                    )
                    if location is None or location[0] != self._state_stack(req.id, layer):
                        raise ConfigurationError("linear prefix state lacks matching backing piece")
                    self.initialized_states.add(identity)
                    self.prefix_restored_state_keys.add(identity)
                    self.prefix_restore_origin[identity] = (key, location[0])
                if self.conv_state_bytes_per_layer:
                    identity = ("convolution_state", req.id, layer)
                    location = self.prefix_snapshot_piece_locations.get(
                        (key, "convolution_state", layer)
                    )
                    if location is None or location[0] != self._state_stack(req.id, layer):
                        raise ConfigurationError("convolution prefix state lacks matching backing piece")
                    self.initialized_states.add(identity)
                    self.prefix_restored_state_keys.add(identity)
                    self.prefix_restore_origin[identity] = (key, location[0])
        if self.prefix_snapshot_required:
            if not keys or keys[-1] != key or req.id in self.prefix_pins_by_request:
                raise ConfigurationError("prefix restore requires one new complete block lineage")
            pinned = []
            for ancestor in keys:
                if not self.has_prefix_snapshot(ancestor) or not self.prefix_store.pin(ancestor):
                    for earlier in pinned:
                        self.prefix_store.unpin(earlier)
                    raise ConfigurationError("prefix restore lineage lost its backing snapshot")
                pinned.append(ancestor)
            self.prefix_pins_by_request[req.id] = tuple(pinned)
        self.prefix_active_requests.add(req.id)
        self.stats["prefix_snapshot_restores"] += 1
        return cursor, events

    def publish_prefix_step(self, boundaries: list[tuple],
                            ready_s: float) -> tuple[float, list[dict]]:
        if not self.prefix_snapshot_required:
            return ready_s, []
        if self.prefix_cache_config is None:
            raise ConfigurationError("finite prefix store was not bound to CacheConfig")
        cursor = ready_s
        grouped: dict[str, dict] = {}
        for key, tokens, previous_tokens, request_id in boundaries:
            if self.prefix_store.has(key):
                self.prefix_store.get(key)
                continue
            layout = snapshot_layout(self.model, self.prefix_cache_config,
                                     tokens, previous_tokens)
            pieces = snapshot_pieces(self.model, self.prefix_cache_config,
                                     tokens, previous_tokens)
            bytes_by_stack: dict[int, int] = {}
            placements: dict[tuple[str, int], tuple] = {}
            for piece in pieces:
                stack = self._state_stack(request_id, piece.layer)
                offset = bytes_by_stack.get(stack, 0)
                if offset % self.profile.page_bytes:
                    raise ConfigurationError("prefix snapshot piece offset is not page-aligned")
                allocated = math.ceil(piece.stored_bytes / self.profile.page_bytes) * self.profile.page_bytes
                bytes_by_stack[stack] = offset + allocated
                placements[(piece.kind, piece.layer)] = (
                    stack, offset, piece.stored_bytes,
                    piece.start_group, piece.end_group,
                )
            if sum(piece.stored_bytes for piece in pieces) != layout.stored_bytes:
                raise ConfigurationError("prefix snapshot pieces do not conserve payload bytes")
            allocated_total = sum(bytes_by_stack.values())
            layout = replace(layout, allocated_bytes=allocated_total)
            accepted, evicted = self.prefix_store.publish(key, layout)
            if not accepted:
                self.stats["prefix_snapshot_publish_rejected"] += 1
                continue
            for old_key in evicted:
                self._drop_prefix_metadata(old_key)
            for layer in self.prefix_cache_config.stage_layers:
                self.prefix_snapshot_owner[(key, layer)] = self._state_stack(
                    request_id, layer
                )
            self.prefix_snapshot_piece_index[key] = tuple(
                (piece.kind, piece.layer) for piece in pieces
            )
            for piece in pieces:
                location = placements[(piece.kind, piece.layer)]
                self.prefix_snapshot_piece_locations[(key, piece.kind, piece.layer)] = location
                if piece.start_group is not None:
                    self.prefix_history_delta[(key, piece.kind, piece.layer)] = (
                        location[0], piece.start_group, piece.end_group,
                    )
            transfers = self.fabric.transfer_many([
                (stack, "write", size, cursor)
                for stack, size in sorted(bytes_by_stack.items()) if size
            ], aggregate=True)
            if transfers:
                cursor = max(transfer.completion_s for transfer in transfers)
            self.stats["prefix_snapshot_write_bytes"] += layout.stored_bytes
            self.stats["prefix_snapshot_padding_write_bytes"] += (
                allocated_total - layout.stored_bytes
            )
            for transfer in transfers:
                self.stats["physical_page_write_bytes"] += transfer.physical_media_bytes
                self.stats["h2f_write_bytes"] += transfer.logical_bytes
                for reservation in transfer.reservations:
                    kind = self._resource_kind(reservation.resource)
                    row = grouped.setdefault(reservation.resource, {
                        "resource": reservation.resource, "resource_kind": kind,
                        "tensor_class": "prefix_state_snapshot", "phase": "snapshot_commit",
                        "source_id": self.profile.source_id, "status": "modeled",
                        "evidence_grade": "D", "measurement_semantics": "delta_per_step",
                        "busy_time_semantics": "per_resource",
                        "logical_read_bytes": 0, "logical_write_bytes": 0,
                        "physical_read_bytes": 0, "physical_write_bytes": 0,
                        "queue_wait_s": 0.0, "service_busy_s": 0.0,
                        "exposed_stall_s": None, "occupancy_bytes": None,
                    })
                    row["logical_write_bytes"] += reservation.logical_bytes
                    row["physical_write_bytes"] += reservation.physical_bytes
                    row["queue_wait_s"] += reservation.queue_wait_s
                    row["service_busy_s"] += reservation.busy_s
        return cursor, list(grouped.values())

    def _resource_kind(self, resource: str) -> str:
        if self.profile.mode == "hbm_ssd":
            if resource.endswith(":planes"):
                return "ssd_controller_ops"
            if resource.endswith(":bus"):
                return "ssd_media_bus"
            if resource.startswith("link-read-"):
                return "pcie5_read"
            if resource.startswith("link-write-"):
                return "pcie5_write"
            if resource == "gpu-shared-entry":
                return "pcie5_x16_upstream"
            if resource == "primary-shared-bus":
                return "hbm_array"
        if resource.endswith(":planes"):
            return "hbf_planes"
        if resource.endswith(":bus"):
            return "hbf_media_bus"
        if resource.startswith("link-read-"):
            return "h2f_read"
        if resource.startswith("link-write-"):
            return "h2f_write"
        return "gpu_shared_entry" if resource == "gpu-shared-entry" else resource

    def _new_resource_row(self, kind: str, tensor_class: str) -> dict[str, Any]:
        return {
            "resource": f"{kind}:all_stacks",
            "resource_kind": kind,
            "tensor_class": tensor_class,
            "phase": self._step_phase,
            "source_id": self.profile.source_id,
            "status": "modeled",
            "measurement_semantics": "delta_per_step",
            "evidence_grade": "D",
            "logical_read_bytes": 0,
            "logical_write_bytes": 0,
            "physical_read_bytes": 0,
            "physical_write_bytes": 0,
            "queue_wait_s": 0.0,
            "service_busy_s": 0.0,
            "exposed_stall_s": None,
            "occupancy_bytes": None,
            "resource_ids": [],
            "busy_time_semantics": "sum_across_resources",
        }

    def _reset_step_resources(self) -> None:
        if getattr(self, "_compiled_waves", None) is not None:
            self._compiled_waves.flush(self, True)
        packets = getattr(self, "_service_packets", None)
        if packets is not None:
            packets.flush()
        self._step_resources = {}
        self._step_resource_seen = {}

    def _record_reservations(self, reservations, tensor_class: str) -> None:
        if self._cpu_kernels is not None:
            self._cpu_record_calls += 1
            return self._cpu_kernels.record_reservations(self, reservations, tensor_class)
        rows = self._step_resources
        for reservation in reservations:
            resource = reservation.resource
            kind = self._resource_kind_cache.get(resource)
            if kind is None:
                kind = self._resource_kind_cache[resource] = self._resource_kind(resource)
            key = kind, tensor_class
            row = rows.get(key)
            if row is None:
                row = rows[key] = self._new_resource_row(kind, tensor_class)
                seen = self._step_resource_seen[key] = set()
            else:
                seen = self._step_resource_seen[key]
            if resource not in seen:
                seen.add(resource)
                row["resource_ids"].append(resource)
            if reservation.direction == "read":
                row["logical_read_bytes"] += reservation.logical_bytes
                row["physical_read_bytes"] += reservation.physical_bytes
            else:
                row["logical_write_bytes"] += reservation.logical_bytes
                row["physical_write_bytes"] += reservation.physical_bytes
            row["queue_wait_s"] += reservation.queue_wait_s
            row["service_busy_s"] += reservation.busy_s

    def _split_tiles(self, prefix: tuple, bytes_: int) -> tuple[tuple[int, tuple, int], ...]:
        result = []
        tile = self.profile.weight_tile_bytes
        for index in range(math.ceil(bytes_ / tile)):
            size = min(tile, bytes_ - index * tile)
            stack = index % self.profile.stacks
            result.append((stack, (*prefix, index), size))
        return tuple(result)

    @staticmethod
    def _splitmix64(value: int) -> int:
        mask = (1 << 64) - 1
        value = (value + 0x9E3779B97F4A7C15) & mask
        value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & mask
        value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & mask
        return value ^ (value >> 31)

    def _synthetic_embedding_row(self, req: Any, token_position: int) -> int:
        block_index, offset = divmod(token_position, req.block_size)
        if token_position < req.prefill_len and req.hash_ids and block_index < len(req.hash_ids):
            block_identity = f"prompt:{req.hash_ids[block_index]}"
        elif (token_position >= req.prefill_len and req.output_hash_ids
              and (token_position - req.prefill_len) // req.block_size < len(req.output_hash_ids)):
            out_index = (token_position - req.prefill_len) // req.block_size
            block_identity = f"output:{req.output_hash_ids[out_index]}"
        else:
            block_identity = f"request:{req.id}:block:{block_index}"
        if self._cpu_layouts_enabled:
            from TokenSim.hardware.cpu_layouts import embedding_seed
            if block_identity.startswith("prompt:"):
                seed = embedding_seed("prompt", block_identity[7:])
            elif block_identity.startswith("output:"):
                seed = embedding_seed("output", block_identity[7:])
            else:
                seed = embedding_seed("request", str(req.id), block_index)
        else:
            seed = int.from_bytes(hashlib.sha256(block_identity.encode()).digest()[:8], "big")
        return self._splitmix64(seed ^ offset ^ self.profile.embedding_seed) % self.model.vocab_size

    def _embedding_accesses(
        self, members: list[tuple[Any, int, int]]
    ) -> tuple[list[tuple[int, int, int]], int]:
        """(stack, unique-row logical bytes, unique physical page bytes)."""
        rows: set[int] = set()
        requested = 0
        for req, count, start in members:
            for position in range(start, start + count):
                rows.add(self._synthetic_embedding_row(req, position))
                requested += 1
        page = self.profile.page_bytes
        pages_by_stack = [set() for _ in range(self.profile.stacks)]
        logical_by_stack = [0] * self.profile.stacks
        for row in rows:
            start = row * self.embedding_row_bytes
            end = start + self.embedding_row_bytes
            first_page = start // page
            last_page = (end - 1) // page
            for page_id in range(first_page, last_page + 1):
                stack = page_id % self.profile.stacks
                pages_by_stack[stack].add(page_id)
                logical_by_stack[stack] += min(end, (page_id + 1) * page) - max(start, page_id * page)
        accesses = [
            (stack, logical_by_stack[stack], len(pages_by_stack[stack]) * page)
            for stack in range(self.profile.stacks) if pages_by_stack[stack]
        ]
        self.stats["synthetic_embedding_unique_rows"] += len(rows)
        self.stats["logical_embedding_read_bytes"] += requested * self.embedding_row_bytes
        return accesses, requested * self.embedding_row_bytes

    def _weight_tiles(self) -> tuple[tuple[tuple[int, tuple, int], ...], ...]:
        components = [c for c in self.model.weight_components if c.access_pattern == "per_layer"]
        total = sum(c.global_stored_bytes for c in components)
        count = self.model.num_layers
        return tuple(self._split_tiles(("weight", layer), total // count + (layer < total % count))
                     for layer in range(count))

    def _output_tiles(self) -> tuple[tuple[int, tuple, int], ...]:
        total = sum(c.global_stored_bytes for c in self.model.weight_components
                    if c.access_pattern == "output")
        return self._split_tiles(("output",), total)

    def _max_token_tile(self) -> int:
        p = self.profile
        remaining_per_stack = (
            p.controller_sram_bytes_per_stack - p.staging_reserved_bytes_per_stack - p.weight_tile_bytes
            if p.mode == "hbf_sram" else
            min(self.near_bytes_per_stack - self.pinned_model_bytes_per_stack[stack]
                for stack in range(p.stacks)) - p.staging_reserved_bytes_per_stack - p.weight_tile_bytes
            if p.mode == "hbm_ssd" else
            min(self.near_bytes_per_stack - self.pinned_model_bytes_per_stack[stack]
                for stack in range(p.stacks)) - p.weight_tile_bytes
        )
        remaining_per_stack -= (self._extra_workspace_bytes_per_stack
                                + self.dequant_workspace_bytes_per_stack)
        limit = remaining_per_stack * p.stacks // self.activation_workspace_bytes_per_token
        if limit < 1:
            raise WorkspaceInfeasibleError(
                f"minimum one-token working set needs staging={p.staging_reserved_bytes_per_stack}, "
                f"weight_tile={p.weight_tile_bytes}, activation_per_token="
                f"{self.activation_workspace_bytes_per_token} across {p.stacks} stacks; "
                f"per-stack near memory={self.near_bytes_per_stack}"
            )
        return limit

    @staticmethod
    def _token_bins(requests: Iterable[Any], limit: int) -> list[tuple[list[tuple[Any, int, int]], int]]:
        bins = []
        current: list[tuple[Any, int, int]] = []
        used = 0
        for req in requests:
            remaining = int(req.step_tokens)
            position = int(req.num_computed_tokens)
            while remaining:
                take = min(remaining, limit - used)
                current.append((req, take, position))
                used += take
                remaining -= take
                position += take
                if used == limit:
                    bins.append((current, used))
                    current, used = [], 0
        if current:
            bins.append((current, used))
        return bins

    def _transfer(self, stack: int, direction: str, bytes_: int, ready_s: float,
                  tensor_class: str, physical_media_bytes: int | None = None) -> float:
        if bytes_ == 0:
            return ready_s
        if self._service_packets is not None:
            end = self._service_packets.replay(
                ((stack, direction, bytes_, None, physical_media_bytes),), (tensor_class,), ready_s)
            if end is not None:
                return end
        transfer = self.fabric.transfer(stack=stack, direction=direction,
                                        logical_bytes=bytes_, ready_s=ready_s,
                                        physical_media_bytes=physical_media_bytes,
                                        aggregate=True)
        self._record_reservations(transfer.reservations, tensor_class)
        self.stats[f"physical_page_{'read' if direction == 'read' else 'write'}_bytes"] += transfer.physical_media_bytes
        self.stats[f"h2f_{'read' if direction == 'read' else 'write'}_bytes"] += bytes_
        return transfer.completion_s

    def _transfer_embedding_batch(
        self, members: list[tuple[Any, int, int]], ready_s: float
    ) -> tuple[float, int]:
        accesses, local_logical = self._embedding_accesses(members)
        if self.pin_embedding_in_hbm:
            self.stats["pinned_embedding_read_bytes"] += local_logical
            return ready_s, local_logical
        if not accesses:
            return ready_s, local_logical
        transfers = self.fabric.transfer_many([
            (stack, "read", logical, ready_s, None, physical, "scatter_pages")
            if self.profile.mode == "hbm_ssd" else
            (stack, "read", logical, ready_s, None, physical)
            for stack, logical, physical in accesses
        ], aggregate=True)
        for transfer in transfers:
            self._record_reservations(transfer.reservations, "token_embedding")
            self.stats["physical_page_read_bytes"] += transfer.physical_media_bytes
            self.stats["h2f_read_bytes"] += transfer.logical_bytes
        return max(transfer.completion_s for transfer in transfers), local_logical

    def _writeback(self, stack: int, evicted: Iterable[CacheEntry], ready_s: float) -> float:
        cursor = ready_s
        for entry in evicted:
            if entry.dirty:
                cursor = self._transfer(stack, "write", entry.bytes, cursor, str(entry.key[0]))
                self.stats["dirty_writebacks"] += 1
        return cursor

    def _fetch(self, stack: int, key: tuple, bytes_: int, ready_s: float,
               *, zero_fill: bool = False) -> float:
        cache = self.caches[stack]
        if cache.touch(key):
            self.prefix_restored_state_keys.discard(key)
            self.prefix_restore_origin.pop(key, None)
            self.stats["cache_hits"] += 1
            return ready_s
        self.stats["cache_misses"] += 1
        evicted = cache.insert(key, bytes_)
        self._record_near_occupancy(stack)
        cursor = self._writeback(stack, evicted, ready_s)
        tensor_class = (
            key[0] if key[0] in {
                "linear_state", "convolution_state", "kv_cache", "expert_weights",
                "window_kv", "compressed_kv", "indexer_cache",
                "compressor_state", "indexer_compressor_state",
                "hash_table",
            }
            else "weights"
        )
        if zero_fill:
            if key in self.prefix_restored_state_keys:
                raise ConfigurationError("restored prefix state cannot be zero-filled")
            return cursor
        restored = key in self.prefix_restored_state_keys
        self.prefix_restored_state_keys.discard(key)
        if restored:
            origin = self.prefix_restore_origin.pop(key, None)
            location = (self.prefix_snapshot_piece_locations.get(
                (origin[0], key[0], key[2])
            ) if origin is not None else None)
            if (origin is None or origin[1] != stack or location is None
                    or location[0] != stack or location[2] != bytes_
                    or location[1] % self.profile.page_bytes):
                raise ConfigurationError("restored state read lacks its original backing stack")
            self.stats["prefix_snapshot_read_bytes"] += bytes_
        return self._transfer(
            stack, "read", bytes_, cursor,
            "prefix_state_snapshot" if restored else tensor_class,
        )

    def _wave_cache_phase(
        self, tiles: tuple[tuple[int, tuple, int], ...], tensor_class: str,
        *, count_weights: bool = True,
    ) -> tuple[list[tuple[int, str, int]], list[tuple[int, str, int]], list[str]]:
        """Cache admission and logical counters of one weight wave."""
        writes: list[tuple[int, str, int]] = []
        write_classes: list[str] = []
        reads: list[tuple[int, str, int]] = []
        stats = self.stats
        for stack, key, bytes_ in tiles:
            if count_weights:
                stats["logical_weight_read_bytes"] += bytes_
            if count_weights and tensor_class == "expert_weights":
                stats["logical_expert_weight_read_bytes"] += bytes_
            if count_weights and self._weight_is_hbm_pinned(stack,key):
                stats["pinned_weight_read_bytes"] += bytes_
                continue
            cache = self.caches[stack]
            if cache.touch(key):
                stats["cache_hits"] += 1
                continue
            stats["cache_misses"] += 1
            evicted = cache.insert(key, bytes_)
            self._record_near_occupancy(stack)
            for entry in evicted:
                if entry.dirty:
                    writes.append((stack, "write", entry.bytes))
                    write_classes.append(str(entry.key[0]))
                    stats["dirty_writebacks"] += 1
            reads.append((stack, "read", bytes_))
        return reads, writes, write_classes

    def _wave_fabric_phase(
        self, reads, writes, write_classes, ready_s: float, tensor_class: str,
    ) -> float:
        """Read one tile per stack concurrently through independent HBF media.

        The shared GPU entry remains one resource in transfer_many, so eight
        media stacks cannot each claim an independent 8 TB/s GPU feed.
        """
        cursor = ready_s
        if self._service_packets is not None:
            if writes:
                end = self._service_packets.replay(writes, write_classes, cursor)
                if end is not None:
                    cursor = end
                    writes = ()
            if not writes and reads:
                end = self._service_packets.replay(reads, (tensor_class,) * len(reads), cursor)
                if end is not None:
                    return end
        if writes:
            transfers = self.fabric.transfer_many(
                [(stack, direction, amount, ready_s) for stack, direction, amount in writes],
                aggregate=True,
            )
            for transfer, write_class in zip(transfers, write_classes):
                self._record_reservations(transfer.reservations, write_class)
                self.stats["physical_page_write_bytes"] += transfer.physical_media_bytes
                self.stats["h2f_write_bytes"] += transfer.logical_bytes
            cursor = max(cursor, *(transfer.completion_s for transfer in transfers))
        if reads:
            if self._service_packets is not None:
                end = self._service_packets.replay(reads, (tensor_class,) * len(reads), cursor)
                if end is not None:
                    return end
            transfers = self.fabric.transfer_many([
                (stack, direction, amount, cursor) for stack, direction, amount in reads
            ], aggregate=True)
            for transfer in transfers:
                self._record_reservations(transfer.reservations, tensor_class)
                self.stats["physical_page_read_bytes"] += transfer.physical_media_bytes
                self.stats["h2f_read_bytes"] += transfer.logical_bytes
            cursor = max(cursor, *(transfer.completion_s for transfer in transfers))
        return cursor

    def _fetch_weight_wave(
        self, tiles: tuple[tuple[int, tuple, int], ...], ready_s: float,
        *, tensor_class: str = "weights",
    ) -> float:
        reads, writes, write_classes = self._wave_cache_phase(tiles, tensor_class)
        return self._wave_fabric_phase(reads, writes, write_classes, ready_s, tensor_class)

    def _consume_phase(
        self, cursor: float, budget_s: float, tensor_class: str,
        *, read_bytes: int = 0, write_bytes: int = 0,
    ) -> float:
        """Consume a resident wave before the next wave may evict its tiles."""
        bus = self.fabric.primary_access(
            cursor, read_bytes=int(read_bytes), write_bytes=int(write_bytes)
        ) if read_bytes or write_bytes else ()
        self._record_reservations(bus, tensor_class)
        return max(cursor + budget_s, max((reservation.end_s for reservation in bus), default=cursor))

    def _execute_wave_unit(self, reads, tensor_class: str, consume, cursor: float) -> float:
        cursor = self._wave_fabric_phase(reads, (), (), cursor, tensor_class)
        if consume is not None:
            budget_s, consume_class, read_bytes = consume
            cursor = self._consume_phase(cursor, budget_s, consume_class, read_bytes=read_bytes)
        return cursor

    _UNIT_ROW_FIELDS = ("logical_read_bytes", "logical_write_bytes", "physical_read_bytes",
                        "physical_write_bytes", "queue_wait_s", "service_busy_s")

    def _merge_unit_row(self, key, ids, deltas, count: int) -> None:
        row = self._step_resources.get(key)
        if row is None:
            row = self._step_resources[key] = self._new_resource_row(*key)
            seen = self._step_resource_seen[key] = set()
        else:
            seen = self._step_resource_seen[key]
        for resource in ids:
            if resource not in seen:
                seen.add(resource)
                row["resource_ids"].append(resource)
        for field, value in zip(self._UNIT_ROW_FIELDS, deltas):
            row[field] += count * value

    def _flush_wave_run(self, signature, unit, count: int, cursor: float) -> float:
        """Evaluate ``count`` identical units; repeat the first in closed form.

        The first unit runs through the (lazy) fabric while its fabric
        effects, rows and counters are journaled. It starts and ends on an
        idle fabric, so every repetition has the same duration and adds the
        same counters; only the start time advances by one period.
        """
        if not count:
            return cursor
        reads, tensor_class, consume = unit
        if count == 1 or not self._periodic_enabled:
            for _ in range(count):
                cursor = self._execute_wave_unit(reads, tensor_class, consume, cursor)
            return cursor
        fabric = self.fabric
        if self._service_packets is not None:
            self._service_packets.flush()
        start = cursor
        stats_before = dict(self.stats)
        step_rows, step_seen = self._step_resources, self._step_resource_seen
        self._reset_step_resources()
        fabric._journal = []
        try:
            end = self._execute_wave_unit(reads, tensor_class, consume, cursor)
        finally:
            if self._service_packets is not None:
                self._service_packets.flush()
            journal = fabric._journal
            fabric._journal = None
            unit_rows = self._step_resources
            self._step_resources, self._step_resource_seen = step_rows, step_seen
        rows = []
        for key, row in unit_rows.items():
            deltas = tuple(row[field] for field in self._UNIT_ROW_FIELDS)
            ids = tuple(row["resource_ids"])
            self._merge_unit_row(key, ids, deltas, 1)
            rows.append((key, ids, deltas))
        rest = count - 1
        period = end - start
        if not fabric.idle_at(end) or period < 0:
            for _ in range(rest):
                end = self._execute_wave_unit(reads, tensor_class, consume, end)
            return end
        last_start = end + (rest - 1) * period
        fabric.repeat_journal([(effect, ready - start) for effect, ready in journal],
                              last_start, rest)
        for key, ids, deltas in rows:
            self._merge_unit_row(key, ids, deltas, rest)
        stats = self.stats
        for name, value in tuple(stats.items()):
            if (isinstance(value, (int, float)) and not isinstance(value, bool)
                    and name in stats_before and value != stats_before[name]):
                stats[name] = value + rest * (value - stats_before[name])
        return end + rest * period

    def _weight_is_hbm_pinned(self,stack,key):
        if not hasattr(self, '_hbm_weight_keys'):
            return self.pin_model_weights_in_hbm
        return (key[0] in self._static_weight_prefixes
                and (self.pin_model_weights_in_hbm
                     or (stack, key) in self._hbm_weight_keys))

    def _run_wave_units(self, units, cursor: float, *, count_weights: bool = True,
                        serial_writebacks: bool = False) -> float:
        """Fetch-and-consume weight waves in order.

        Each unit is (tiles, fetch tensor class, consume) with consume either
        None or (compute budget, consume class, near-memory read bytes). The
        LRU and all logical counters are updated tile by tile exactly as the
        per-wave path. Only the fabric work of consecutive identical,
        writeback-free units starting on an idle fabric is aggregated.
        """
        if count_weights and hasattr(self,'_hbm_weight_keys') and __import__('os').environ.get('TOKENSIM_HBM_PINNED_HOST_FAST','1')=='1':
            if self._compiled_frame is not None:self._compiled_waves.flush(self,True)
            filtered=[]
            for tiles,kind,consume in units:
                remote=[]
                for stack,key,amount in tiles:
                    self.stats['logical_weight_read_bytes']+=amount
                    if kind=='expert_weights':self.stats['logical_expert_weight_read_bytes']+=amount
                    if self._weight_is_hbm_pinned(stack,key):self.stats['pinned_weight_read_bytes']+=amount
                    else:remote.append((stack,key,amount))
                filtered.append((tuple(remote),kind,consume))
            units=filtered;count_weights=False
        empty_units=all(not u[0] for u in units)
        if (self._compiled_waves is not None and self._service_packets is None and self._periodic_enabled
                and (not count_weights or (not self.pin_model_weights_in_hbm and not getattr(self,"_hbm_weight_keys",())))
                and self.fabric.lazy and self.fabric.static_queue0
                and self.fabric._journal is None and self.fabric.idle_at(cursor)
                and (empty_units or all(cache.on_entry_change is None for cache in self.caches))):
            return self._compiled_waves.execute(self, units, cursor, count_weights, serial_writebacks)
        if self._compiled_frame is not None:
            # A reference fallback may journal/reset rows; publish preceding
            # compiled deltas before that observation boundary.
            self._compiled_waves.flush(self, True)
        if not self._periodic_enabled:
            for tiles, tensor_class, consume in units:
                reads, writes, classes = self._wave_cache_phase(tiles, tensor_class, count_weights=count_weights)
                if serial_writebacks:
                    for item, cls in zip(writes, classes):
                        cursor = self._wave_fabric_phase((), (item,), (cls,), cursor, tensor_class)
                    writes = ()
                cursor = self._wave_fabric_phase(reads, writes, classes, cursor, tensor_class)
                if consume is not None:
                    budget_s, consume_class, read_bytes = consume
                    cursor = self._consume_phase(
                        cursor, budget_s, consume_class, read_bytes=read_bytes
                    )
            return cursor
        phases = None
        if (self._cpu_kernels is not None and len(units) >= 4
                and (not count_weights or (not self.pin_model_weights_in_hbm and not getattr(self,"_hbm_weight_keys",())))
                and all(cache.on_entry_change is None for cache in self.caches)):
            phases = self._cpu_kernels.cache_phases(self, units, count_weights)
            self._cpu_cache_batches += 1
        run_signature = None
        run_unit = None
        run_count = 0
        for unit_index, (tiles, tensor_class, consume) in enumerate(units):
            reads, writes, write_classes = (phases[unit_index] if phases is not None
                                           else self._wave_cache_phase(tiles, tensor_class, count_weights=count_weights))
            if not writes:
                signature = (tuple((stack, amount) for stack, _, amount in reads),
                             tensor_class, consume)
                if run_count and signature == run_signature:
                    run_count += 1
                    continue
                cursor = self._flush_wave_run(run_signature, run_unit, run_count, cursor)
                run_signature, run_unit, run_count = signature, (reads, tensor_class, consume), 1
                continue
            cursor = self._flush_wave_run(run_signature, run_unit, run_count, cursor)
            run_signature, run_unit, run_count = None, None, 0
            if serial_writebacks:
                for item, cls in zip(writes, write_classes):
                    cursor = self._wave_fabric_phase((), (item,), (cls,), cursor, tensor_class)
                writes = ()
            cursor = self._wave_fabric_phase(reads, writes, write_classes, cursor, tensor_class)
            if consume is not None:
                budget_s, consume_class, read_bytes = consume
                cursor = self._consume_phase(cursor, budget_s, consume_class, read_bytes=read_bytes)
        return self._flush_wave_run(run_signature, run_unit, run_count, cursor)

    def _shrink_for_tile(self, token_count: int, ready_s: float) -> float:
        p = self.profile
        activation_workspace = math.ceil(
            token_count * self.activation_workspace_bytes_per_token / p.stacks
        )
        workspace = (
            p.staging_reserved_bytes_per_stack + activation_workspace
            if p.mode in {"hbf_sram", "hbm_ssd"} else activation_workspace
        )
        workspace += (self._extra_workspace_bytes_per_stack
                      + self.dequant_workspace_bytes_per_stack)
        cache_capacities = [
            self.near_bytes_per_stack - self.pinned_model_bytes_per_stack[stack] - workspace
            for stack in range(p.stacks)
        ]
        if min(cache_capacities) < p.weight_tile_bytes:
            raise WorkspaceInfeasibleError(
                f"token tile {token_count} needs {workspace} B/stack workspace plus pinned model, "
                f"leaving min {min(cache_capacities)} B for {p.weight_tile_bytes} B cache object "
                f"in {p.mode}"
            )
        self.stats["workspace_peak_bytes_per_stack"] = max(
            self.stats["workspace_peak_bytes_per_stack"], workspace
        )
        self._current_workspace_bytes_per_stack = workspace
        cursor = ready_s
        for stack, cache in enumerate(self.caches):
            cursor = self._writeback(stack, cache.shrink(cache_capacities[stack]), cursor)
        self._record_near_occupancy()
        return cursor

    def process_step(
        self, requests: list[Any], start_s: float, baseline_latency_s: float,
        *, lm_head_latency_s: float = 0.0,
    ) -> dict[str, Any]:
        if not requests:
            return {"exposed_stall_s": 0.0}
        if lm_head_latency_s < 0 or lm_head_latency_s > baseline_latency_s + 1e-12:
            raise ConfigurationError("LM-head compute budget must fit the baseline step")
        total_tokens = sum(int(req.step_tokens) for req in requests)
        kinds = {"prefill" if req.is_prefill else "decode" for req in requests}
        self._step_phase = next(iter(kinds)) if len(kinds) == 1 else "mixed"
        self._reset_step_resources()
        bins = self._token_bins(requests, self._max_token_tile())
        sample_bins = [any(
            not req.is_prefill or position + count >= req.context_len
            for req, count, position in members
        ) for members, _ in bins]
        head_budget = lm_head_latency_s if any(sample_bins) else 0.0
        head_per_output_bin = head_budget / sum(sample_bins) if head_budget else 0.0
        layer_budget = baseline_latency_s - head_budget
        cursor = start_s
        local_read_bytes = 0
        local_write_bytes = 0
        step_remote_read_before = self.stats["physical_page_read_bytes"]
        step_remote_write_before = self.stats["physical_page_write_bytes"]
        self.stats["steps"] += 1
        self.stats["internal_token_tiles"] += len(bins)
        # A token tile traverses the *whole* model before the next tile is
        # admitted. Thus its input/output hidden buffer can be reused in place
        # and no other bin's activations are silently parked in host/HBF.
        for (members, token_count), samples in zip(bins, sample_bins):
            cursor = self._shrink_for_tile(token_count, cursor)
            cursor, embedding_bytes = self._transfer_embedding_batch(members, cursor)
            local_read_bytes += embedding_bytes
            for layer, weight_tiles in enumerate(self.weight_tiles):
                cursor = self._shrink_for_tile(token_count, cursor)
                cursor = self._run_wave_units([
                    (weight_tiles[offset: offset + self.profile.stacks], "weights", None)
                    for offset in range(0, len(weight_tiles), self.profile.stacks)
                ], cursor)
                local_read_bytes += sum(bytes_ for _, _, bytes_ in weight_tiles)
                for req, _, _ in members:
                    stack = self._state_stack(req.id, layer)
                    for tensor_class, size, counter_prefix in (
                        ("linear_state", self.matrix_state_bytes_per_layer, "state"),
                        ("convolution_state", self.conv_state_bytes_per_layer, "conv_state"),
                    ):
                        if size == 0:
                            continue
                        state_key = (tensor_class, req.id, layer)
                        initialized = state_key in self.initialized_states
                        cursor = self._fetch(stack, state_key, size,
                                             cursor, zero_fill=not initialized)
                        self.initialized_states.add(state_key)
                        self.caches[stack].touch(state_key, dirty=True)
                        if initialized:
                            self.stats[f"logical_{counter_prefix}_read_bytes"] += size
                            local_read_bytes += size
                        self.stats[f"logical_{counter_prefix}_write_bytes"] += size
                        local_write_bytes += size
                # Baseline kernel cost is paid exactly once across all layer
                # and token tiles; near-memory bus demand may expose more.
                kernel_s = layer_budget * token_count / total_tokens / self.model.num_layers
                bus = self.fabric.primary_access(
                    cursor, read_bytes=local_read_bytes, write_bytes=local_write_bytes
                )
                self._record_reservations(bus, "mixed_near_tensor")
                cursor = max(cursor + kernel_s, max((r.end_s for r in bus), default=cursor))
                local_read_bytes = 0
                local_write_bytes = 0
            if samples:
                cursor = self._run_wave_units([
                    (self.output_tiles[offset: offset + self.profile.stacks], "weights", None)
                    for offset in range(0, len(self.output_tiles), self.profile.stacks)
                ], cursor)
                output_read = sum(bytes_ for _, _, bytes_ in self.output_tiles)
                bus = self.fabric.primary_access(cursor, read_bytes=output_read)
                self._record_reservations(bus, "weights")
                cursor = max(
                    cursor + head_per_output_bin,
                    max((r.end_s for r in bus), default=cursor),
                )
        return self._finish_step(
            cursor, start_s, baseline_latency_s, head_budget, len(bins),
            step_remote_read_before, step_remote_write_before,
        )

    def _finish_step(
        self, cursor: float, start_s: float, baseline_latency_s: float,
        head_budget: float, tile_count: int,
        step_remote_read_before: int, step_remote_write_before: int,
    ) -> dict[str, Any]:
        if self._compiled_waves is not None:
            self._compiled_waves.flush(self, True)
        if self._service_packets is not None:
            self._service_packets.flush()

        self.fabric.materialize()
        exposed = max(0.0, cursor - start_s - baseline_latency_s)
        self.stats["exposed_stall_s"] += exposed
        # Full cumulative per-stack counters remain in snapshot(); the regular
        # event stream keeps one row per resource kind and tensor class, so
        # million-step traces do not emit one row for every stack and page.
        resource_events = list(self._step_resources.values())
        if self.profile.mode != "hbm_ssd":
            sram_occupancy = sum(
                cache.occupancy_bytes + self._current_workspace_bytes_per_stack
                if self.profile.mode == "hbf_sram" else self.profile.staging_reserved_bytes_per_stack
                for cache in self.caches
            )
            resource_events.append({
                "resource": "sram:all_stacks", "resource_kind": "sram",
                "tensor_class": "activation_workspace", "phase": self._step_phase,
                "source_id": self.profile.source_id, "status": "modeled", "evidence_grade": "D",
                "measurement_semantics": "delta_per_step",
                "logical_read_bytes": 0, "logical_write_bytes": 0,
                "physical_read_bytes": 0, "physical_write_bytes": 0,
                "queue_wait_s": 0.0, "service_busy_s": 0.0,
                "exposed_stall_s": None,
                "occupancy_bytes": sram_occupancy,
                "maximum_stack_occupancy_bytes": max(
                    cache.occupancy_bytes + self._current_workspace_bytes_per_stack
                    if self.profile.mode == "hbf_sram" else self.profile.staging_reserved_bytes_per_stack
                    for cache in self.caches
                ),
                "stack_count": self.profile.stacks,
            })
        if self.profile.mode in {"h3_hbm_hbf", "hbm_ssd"}:
            hbm_occupancies = [
                self.pinned_model_bytes_per_stack[stack]
                + cache.occupancy_bytes + self._current_workspace_bytes_per_stack
                for stack, cache in enumerate(self.caches)
            ]
            resource_events.append({
                "resource": "hbm_cache:all_stacks", "resource_kind": "hbm_cache",
                "tensor_class": "weights_and_state", "phase": self._step_phase,
                "source_id": self.profile.source_id, "status": "modeled", "evidence_grade": "D",
                "measurement_semantics": "delta_per_step",
                "logical_read_bytes": 0, "logical_write_bytes": 0,
                "physical_read_bytes": 0, "physical_write_bytes": 0,
                "queue_wait_s": 0.0, "service_busy_s": 0.0,
                "exposed_stall_s": None,
                "occupancy_bytes": sum(hbm_occupancies),
                "maximum_stack_occupancy_bytes": max(hbm_occupancies),
                "stack_count": self.profile.stacks,
            })
        resource_events.append({
            "resource": "critical_path", "resource_kind": "critical_path",
            "tensor_class": "all", "phase": self._step_phase,
            "source_id": self.profile.source_id, "status": "modeled", "evidence_grade": "D",
            "measurement_semantics": "delta_per_step",
            "logical_read_bytes": 0, "logical_write_bytes": 0,
            "physical_read_bytes": 0, "physical_write_bytes": 0,
            "queue_wait_s": None, "service_busy_s": None,
            "exposed_stall_s": exposed, "occupancy_bytes": None,
        })
        return {
            "source_id": self.profile.source_id,
            "architecture_id": self.profile.architecture_id,
            "backing_tier": self.backing_tier,
            "lm_head_compute_budget_s": head_budget,
            "cost_status": "analytical_prediction",
            "embedding_page_status": "deterministic_synthetic_hash_rows",
            "internal_token_tiles": tile_count,
            "physical_page_read_bytes": self.stats["physical_page_read_bytes"] - step_remote_read_before,
            "physical_page_write_bytes": self.stats["physical_page_write_bytes"] - step_remote_write_before,
            "exposed_stall_s": exposed,
            "workspace_peak_bytes_per_stack": self.stats["workspace_peak_bytes_per_stack"],
            "cache_occupancy_bytes_per_stack": [cache.occupancy_bytes for cache in self.caches],
            **({"ssd_to_hbm_read_bytes_cumulative": self.stats["h2f_read_bytes"],
                "hbm_to_ssd_write_bytes_cumulative": self.stats["h2f_write_bytes"]}
               if self.profile.mode == "hbm_ssd" else {}),
            "resource_events": resource_events,
            "counter": {"phase": self._step_phase, "status": "modeled",
                        "source_id": self.profile.source_id,
                        "measurement_semantics": "cumulative_snapshot",
                        "counters": {
                            key: value for key, value in self.snapshot().items()
                            if isinstance(value, (int, float)) and not isinstance(value, bool)
                        }},
        }


    def release_request(self, request_id: int) -> None:
        # Prefix-off: final recurrent state has no future reader. Dirty near
        # state can be discarded on completion; only intermediate spills paid
        # HBF writeback.
        for layer in range(self.model.num_layers):
            stack = self._state_stack(request_id, layer)
            for tensor_class in ("linear_state", "convolution_state"):
                key = (tensor_class, request_id, layer)
                if key in self.initialized_states:
                    self.stats["logical_state_objects_invalidated"] = self.stats.get("logical_state_objects_invalidated", 0) + 1
                self.caches[stack].remove(key)
                self.initialized_states.discard(key)
        self.prefix_active_requests.discard(request_id)
        self.prefix_restored_state_keys = {
            key for key in self.prefix_restored_state_keys
            if len(key) < 2 or key[1] != request_id
        }
        for identity in tuple(self.prefix_restore_origin):
            if identity[1] == request_id:
                del self.prefix_restore_origin[identity]
        for key in self.prefix_pins_by_request.pop(request_id, ()):
            self.prefix_store.unpin(key)
        for identity in tuple(self.prefix_request_owner):
            if identity[0] == request_id:
                del self.prefix_request_owner[identity]
        self.prefix_request_root.pop(request_id, None)

    def snapshot(self) -> dict[str, Any]:
        if self._compiled_waves is not None:
            self._compiled_waves.flush(self)
        self.fabric.materialize()
        return {
            "hbm_weight_deployment": getattr(self,"hbm_weight_deployment",None),
            **self.stats,
            "prefix_snapshot_used_bytes": self.prefix_store.used_bytes,
            "prefix_snapshot_capacity_bytes": self.prefix_store.capacity_bytes,
            "prefix_snapshot_evictions": self.prefix_store.evictions,
            "prefix_snapshot_status": (
                "disabled" if self.prefix_cache_config is None
                or not self.prefix_cache_config.prefix_caching
                else "finite_non_kv_state" if self.prefix_snapshot_required
                else "ordinary_full_kv_only"
            ),
            "cache_occupancy_bytes_per_stack": [cache.occupancy_bytes for cache in self.caches],
            "cache_peak_bytes_per_stack": [cache.peak_bytes for cache in self.caches],
            "pinned_model_bytes_per_stack": list(self.pinned_model_bytes_per_stack),
            "model_weight_residency": ("hbm_pinned" if self.pin_model_weights_in_hbm else "backing_cached"),
            "near_occupancy_peak_bytes_per_stack": list(self.near_occupancy_peak_bytes_per_stack),
            "near_cache_tier": "hbm" if self.profile.mode in {"h3_hbm_hbf", "hbm_ssd"} else "controller_sram",
            "controller_sram_reserved_bytes_per_stack": (
                0 if self.profile.mode == "hbm_ssd"
                else self.profile.staging_reserved_bytes_per_stack
            ),
            "hbm_staging_reserved_bytes_per_stack": (
                self.profile.staging_reserved_bytes_per_stack
                if self.profile.mode == "hbm_ssd" else 0
            ),
            "backing_tier": self.backing_tier,
            "media_bus_busy_s_per_stack": [item.shared_read_write_channel.busy_s for item in self.fabric.media],
            "media_plane_busy_s_per_stack": [
                float(sum(item.plane_busy_s)) + item.lazy_plane_busy_s for item in self.fabric.media
            ],
            "gpu_shared_entry_busy_s": self.fabric.shared_entry.busy_s,
            "resource_wave_template_hits": self.fabric.template_hit_count,
            "resource_wave_template_misses": self.fabric.template_miss_count,
            "resource_wave_busy_fallbacks": self.fabric.template_busy_fallback_count,
            "gc_status": self.profile.gc_status,
            "energy_status": "not_modeled: backing media, near memory and link lack component power parameters",
            "prefetch_policy": self.profile.prefetch_policy,
            "overlap_policy": self.profile.overlap_policy,
            "activation_schedule": self.profile.activation_schedule,
        }

    def _dequant_workspace_ledger_rows(self, rank_id: int) -> list[dict[str, Any]]:
        if not self.dequant_workspace_bytes_per_stack:
            return []
        return [{
            "rank_id": rank_id, "tensor_class": "weight_only_dequant_workspace",
            "tensor": f"stack_{stack}_fused_W4A16_fragment",
            "global_stored_bytes": None,
            "rank_reserved_bytes_per_stack": self.dequant_workspace_bytes_per_stack,
            "multiplicity": "one_per_backing_device",
            "tp_rule": "local", "pp_rule": "local",
            "backing_tier": None,
            "cache_tier": ("hbm_workspace" if self.profile.mode in {"h3_hbm_hbf", "hbm_ssd"}
                           else "controller_sram_stack"),
            "live_interval": "one_expert_weight_fragment_before_tensor_core_use",
            "source_id": "w4a16-fragment-research-assumption", "evidence_grade": "D",
        } for stack in range(self.profile.stacks)]

    def residency_ledger(self, rank_id: int) -> dict[str, Any]:
        """Machine-readable tensor placement and minimum live working set."""
        rows: list[dict[str, Any]] = []
        for component in self.model.weight_components:
            rows.append({
                "rank_id": rank_id,
                "tensor_class": "token_embedding" if component.access_pattern == "token_embedding" else "weights",
                "tensor": component.name,
                "logical_parameters": component.parameters,
                "global_stored_bytes": component.global_stored_bytes,
                "rank_stored_bytes": int(component.rank_stored_bytes(1, 1)),
                "multiplicity": "one_model_copy_per_DP_replica",
                "tp_rule": component.tp_partition,
                "pp_rule": component.pp_partition,
                "backing_tier": self.backing_tier,
                "cache_tier": (
                    "hbm_pinned" if self.pin_model_weights_in_hbm
                    else ("hbm_staging_only" if self.profile.mode == "hbm_ssd"
                          else "controller_sram_staging_only")
                    if component.access_pattern == "token_embedding"
                    else "hbm_cache" if self.profile.mode in {"h3_hbm_hbf", "hbm_ssd"}
                    else "controller_sram_per_stack"
                ),
                "cache_object_bytes_max": (
                    None if component.access_pattern == "token_embedding" else self.profile.weight_tile_bytes
                ),
                "minimum_tile_bytes": (
                    self.embedding_row_bytes if component.access_pattern == "token_embedding"
                    else min(self.profile.weight_tile_bytes, component.global_stored_bytes)
                ),
                "live_interval": ("model_service_lifetime; pinned in HBM"
                                  if self.pin_model_weights_in_hbm
                                  else "service_lifetime; tile only during current layer/output access"),
                "dirty_writeback": "never_read_only",
                "access_pattern": component.access_pattern,
                "source_id": component.source_id,
                "evidence_grade": (self.model.sources.get(component.source_id) or {}).get("grade", "D"),
            })
        for layer in range(self.model.num_layers):
            for tensor_class, bytes_, storage_dtype in (
                ("linear_state", self.matrix_state_bytes_per_layer, self.model.linear_attention.state_dtype),
                ("convolution_state", self.conv_state_bytes_per_layer, self.model.activation_dtype),
            ):
                rows.append({
                    "rank_id": rank_id, "tensor_class": tensor_class,
                    "tensor": f"layer_{layer}_{tensor_class}",
                    "layer": layer, "logical_parameters": None,
                    "global_stored_bytes": bytes_, "rank_stored_bytes": bytes_,
                    "storage_dtype": storage_dtype,
                    "multiplicity": "per_active_request",
                    "tp_rule": "value_head_shard", "pp_rule": "owned_layer",
                    "backing_tier": self.backing_tier, "cache_tier": (
                        "hbm_cache" if self.profile.mode in {"h3_hbm_hbf", "hbm_ssd"} else "controller_sram_per_stack"
                    ),
                    "cache_object_bytes_max": bytes_, "minimum_tile_bytes": bytes_,
                    "live_interval": "request_arrival_to_completion",
                    "dirty_writeback": "on_LRU_eviction; final_state_discarded_when_prefix_off",
                    "source_id": "nv-gdn2-op", "evidence_grade": "B",
                })
        rows.append({
            "rank_id": rank_id, "tensor_class": "activation_workspace",
            "tensor": "internal_token_tile_activations",
            "logical_parameters": None,
            "global_stored_bytes": None, "rank_stored_bytes": None,
            "bytes_per_token": self.activation_workspace_bytes_per_token,
            "multiplicity": "per_internal_token_tile",
            "tp_rule": "local", "pp_rule": "local",
            "backing_tier": None, "cache_tier": (
                "hbm_workspace" if self.profile.mode in {"h3_hbm_hbf", "hbm_ssd"} else "controller_sram_per_stack"
            ),
            "cache_object_bytes_max": None,
            "minimum_tile_bytes": self.activation_workspace_bytes_per_token,
            "live_interval": "one_token_tile_across_all_model_layers; hidden_ping_pong_plus_max_layer_temporary",
            "dirty_writeback": "none",
            "source_id": "analytical:gdn2-activation-geometry", "evidence_grade": "D",
        })
        for stack in range(self.profile.stacks):
            rows.append({
                "rank_id": rank_id, "tensor_class": "dma_and_weight_staging",
                "tensor": f"stack_{stack}_double_weight_and_dma_buffers",
                "logical_parameters": None,
                "global_stored_bytes": self.profile.staging_reserved_bytes_per_stack,
                "rank_stored_bytes": self.profile.staging_reserved_bytes_per_stack,
                "multiplicity": "one_per_backing_device",
                "tp_rule": "local", "pp_rule": "local",
                "backing_tier": None,
                "cache_tier": ("hbm_staging" if self.profile.mode == "hbm_ssd"
                               else "controller_sram_stack"),
                "cache_object_bytes_max": self.profile.staging_buffer_bytes_per_slot,
                "minimum_tile_bytes": self.profile.staging_reserved_bytes_per_stack,
                "live_interval": "service_lifetime_reserved",
                "dirty_writeback": "none",
                "source_id": self.profile.source_id, "evidence_grade": "D",
            })
        rows.extend(self._dequant_workspace_ledger_rows(rank_id))
        return {
            "schema_version": "hbf-residency-v1",
            "model_id": self.model.model_id,
            "device_id": self.device.device_id,
            "architecture_id": self.profile.architecture_id,
            "rank_id": rank_id,
            "near_capacity_bytes_per_stack": self.near_bytes_per_stack,
            "raw_near_capacity_bytes_per_stack": (
                self.profile.controller_sram_bytes_per_stack
                if self.profile.mode == "hbf_sram" else self.profile.hbm_cache_bytes_per_stack
            ),
            "hbm_runtime_reserved_bytes_per_stack": self.profile.hbm_runtime_reserved_bytes_per_stack,
            "controller_sram_capacity_bytes_per_stack": self.profile.controller_sram_bytes_per_stack,
            "near_cache_tier": "hbm" if self.profile.mode in {"h3_hbm_hbf", "hbm_ssd"} else "controller_sram",
            "backing_tier": self.backing_tier,
            "near_cache_capacity_bytes_per_stack": self.near_bytes_per_stack,
            "backing_capacity_bytes_per_stack": self.profile.media_capacity_bytes_per_stack,
            "weight_tile_bytes": self.profile.weight_tile_bytes,
            "staging_reserved_bytes_per_stack": self.profile.staging_reserved_bytes_per_stack,
            "w4a16_dequant_workspace_bytes_per_stack": self.dequant_workspace_bytes_per_stack,
            "minimum_token_tile": 1,
            "maximum_token_tile": self._max_token_tile(),
            "access_assumptions": {
                "embedding": self.profile.embedding_access_model,
                "embedding_cache": self.profile.embedding_cache_policy,
                "plane_mapping": self.profile.plane_mapping,
                "prefetch": self.profile.prefetch_policy,
                "overlap": self.profile.overlap_policy,
                "activation_schedule": self.profile.activation_schedule,
                "gc": self.profile.gc_status,
            },
            "rows": rows,
        }
