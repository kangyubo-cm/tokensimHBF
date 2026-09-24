"""Finite HBF path for hybrid GDN + full attention + MoE text inference.

The first supported mapping is TP-sharded experts with EP=1. This module
reuses the page/link/cache resources of the pure GDN2 path, but accesses
per-layer fixed weights, the actual synthetic expert union, recurrent and
convolution state, and context-growing full-attention KV separately.
"""

from __future__ import annotations

import math
from collections import defaultdict, deque
from typing import Any

from TokenSim.config.layers import FULL, LINEAR
from TokenSim.config.cache_config import local_kv_heads
from TokenSim.errors import ConfigurationError
from TokenSim.hardware.device import dtype_bytes
from TokenSim.hardware.campaign_memory import HbfSramMemorySystem, MemorySystemProfile
from TokenSim.moe.routing import ExpertRouting


class HybridMoeMemorySystem(HbfSramMemorySystem):
    def __init__(
        self, profile: MemorySystemProfile, model, device, *,
        tensor_parallel_size: int, tp_rank: int,
    ) -> None:
        if model.moe.routing.synthetic_mode != "token_layer_uniform":
            raise ConfigurationError("hybrid HBF path needs token_layer_uniform routing")
        if tp_rank < 0 or tp_rank >= tensor_parallel_size:
            raise ConfigurationError("invalid hybrid TP rank")
        self.tp_rank = tp_rank
        super().__init__(
            profile, model, device, tensor_parallel_size=tensor_parallel_size,
            pipeline_parallel_size=1, _hybrid_moe_path=True,
        )
        self.router = ExpertRouting(model.moe)
        self.kv_bytes_per_token_layer = (
            local_kv_heads(model.num_key_value_heads, tensor_parallel_size)
            * model.head_dim * model.kv_cache_tensors * dtype_bytes(model.kv_cache_dtype)
        )
        self.kv_tile_tokens = model.kv_cache_tile_tokens
        if self.kv_tile_tokens % 16:
            raise ConfigurationError("hybrid KV tile tokens must preserve 16-token blocks")
        self.kv_tile_bytes = int(self.kv_tile_tokens * self.kv_bytes_per_token_layer)
        if self.kv_tile_bytes > profile.weight_tile_bytes:
            raise ConfigurationError("hybrid KV tile exceeds near-cache object capacity")
        self.initialized_kv: set[tuple] = set()
        self.kv_valid_tokens: dict[tuple, int] = {}
        self.kv_keys_by_request: dict[int, set[tuple[int, tuple]]] = defaultdict(set)
        routed = next(
            (component for component in model.weight_components
             if component.access_pattern == "routed_expert"), None
        )
        if routed is None:
            raise ConfigurationError("hybrid model lacks routed expert weight component")
        expert_count = model.num_layers * model.moe.num_experts
        routed_rank_bytes = int(round(routed.rank_stored_bytes(tensor_parallel_size, 1)))
        self.expert_base_bytes, self.expert_extra_bytes = divmod(routed_rank_bytes, expert_count)
        moe_temp = (
            2 * model.hidden_size
            + model.moe.num_experts_per_tok
            * (model.hidden_size + model.ffn_projection_count * math.ceil(model.moe_intermediate_size / tensor_parallel_size))
        )
        self.activation_workspace_bytes_per_token = max(
            self.activation_workspace_bytes_per_token,
            math.ceil(moe_temp * dtype_bytes(model.activation_dtype)),
        )
        self.stats.update({
            "logical_kv_read_bytes": 0, "logical_kv_write_bytes": 0,
            "active_expert_union_sum": 0,
        })

    def _weight_tiles(self):
        groups: list[list[tuple[str, tuple[tuple[int, tuple, int], ...]]]] = [
            [] for _ in range(self.model.num_layers)
        ]
        for component in self.model.weight_components:
            if component.access_pattern not in {
                "attention_layers", "linear_layers", "shared_expert", "router", "normalization",
            }:
                continue
            layers = component.layer_indices
            if not layers:
                raise ConfigurationError(f"component {component.name} needs layer indices")
            total = int(round(component.rank_stored_bytes(self.tp, 1)))
            base, extra = divmod(total, len(layers))
            for position, layer in enumerate(layers):
                amount = base + int(position < extra)
                tensor_class = {
                    "shared_expert": "shared_expert_weights",
                    "router": "router_weights",
                }.get(component.access_pattern, "weights")
                groups[layer].append((
                    tensor_class, self._split_tiles((component.name, layer), amount)
                ))
        self.fixed_weight_groups = tuple(tuple(group) for group in groups)
        return tuple(
            tuple(tile for _, group in groups[layer] for tile in group)
            for layer in range(self.model.num_layers)
        )

    def _output_tiles(self):
        amount = sum(
            int(round(component.rank_stored_bytes(self.tp, 1)))
            for component in self.model.weight_components
            if component.access_pattern == "output"
        )
        return self._split_tiles(("output",), amount)

    def _embedding_accesses(self, members):
        """Read only the vocab-parallel rows owned by this TP rank."""
        row_bytes = self.embedding_row_bytes
        page = self.profile.page_bytes
        shard_rows = math.ceil(self.model.vocab_size / self.tp)
        rows = set()
        for req, count, start in members:
            for position in range(start, start + count):
                row = self._synthetic_embedding_row(req, position)
                if row // shard_rows == self.tp_rank:
                    rows.add(row)
        pages_by_stack = [set() for _ in range(self.profile.stacks)]
        logical_by_stack = [0] * self.profile.stacks
        for row in rows:
            start = row * row_bytes
            end = start + row_bytes
            for page_id in range(start // page, (end - 1) // page + 1):
                stack = page_id % self.profile.stacks
                pages_by_stack[stack].add(page_id)
                logical_by_stack[stack] += min(end, (page_id + 1) * page) - max(start, page_id * page)
        accesses = [
            (stack, logical_by_stack[stack], len(pages_by_stack[stack]) * page)
            for stack in range(self.profile.stacks) if pages_by_stack[stack]
        ]
        local_logical = len(rows) * row_bytes
        self.stats["synthetic_embedding_unique_rows"] += len(rows)
        self.stats["logical_embedding_read_bytes"] += local_logical
        return accesses, local_logical

    def _expert_waves(self, layer: int, active_ids: list[int]):
        stacks = [deque() for _ in range(self.profile.stacks)]
        count = self.model.moe.num_experts
        for expert in active_ids:
            if expert < 0 or expert >= count:
                raise ConfigurationError("expert route outside model expert range")
            ordinal = layer * count + expert
            bytes_ = self.expert_base_bytes + int(ordinal < self.expert_extra_bytes)
            stack = expert % self.profile.stacks
            stacks[stack].append((stack, ("expert_weights", layer, expert), bytes_))
        while any(stacks):
            yield tuple(queue.popleft() for queue in stacks if queue)

    def _touch_linear_state(self, req: Any, layer: int, cursor: float):
        stack = (req.id + layer) % self.profile.stacks
        reads: dict[str, int] = {}
        writes: dict[str, int] = {}
        for tensor_class, size, counter_prefix in (
            ("linear_state", self.matrix_state_bytes_per_layer, "state"),
            ("convolution_state", self.conv_state_bytes_per_layer, "conv_state"),
        ):
            if size == 0:
                continue
            key = (tensor_class, req.id, layer)
            initialized = key in self.initialized_states
            cursor = self._fetch(stack, key, size, cursor, zero_fill=not initialized)
            self.initialized_states.add(key)
            self.caches[stack].touch(key, dirty=True)
            if initialized:
                self.stats[f"logical_{counter_prefix}_read_bytes"] += size
                reads[tensor_class] = size
            self.stats[f"logical_{counter_prefix}_write_bytes"] += size
            writes[tensor_class] = size
        return cursor, reads, writes

    def _touch_attention_kv(
        self, req: Any, layer: int, first_token: int, token_count: int, cursor: float,
    ) -> tuple[float, int, int]:
        stack = (req.id + layer) % self.profile.stacks
        read_bytes = first_token * self.kv_bytes_per_token_layer
        write_bytes = token_count * self.kv_bytes_per_token_layer
        for tile in range(math.ceil(first_token / self.kv_tile_tokens)):
            key = ("kv_cache", req.id, layer, tile)
            valid = self.kv_valid_tokens.get(key, 0)
            if valid <= 0:
                raise ConfigurationError(f"missing prior KV for request {req.id} layer {layer} tile {tile}")
            cursor = self._fetch(stack, key, int(valid * self.kv_bytes_per_token_layer), cursor)
            self.kv_keys_by_request[req.id].add((stack, key))
        first_new = first_token // self.kv_tile_tokens
        last_new = (first_token + token_count - 1) // self.kv_tile_tokens
        for tile in range(first_new, last_new + 1):
            key = ("kv_cache", req.id, layer, tile)
            before_tokens = self.kv_valid_tokens.get(key, 0)
            after_tokens = min(
                self.kv_tile_tokens,
                first_token + token_count - tile * self.kv_tile_tokens,
            )
            target_bytes = int(after_tokens * self.kv_bytes_per_token_layer)
            cursor = self._fetch(
                stack, key,
                int(before_tokens * self.kv_bytes_per_token_layer) if before_tokens else target_bytes,
                cursor, zero_fill=not before_tokens,
            )
            entry = self.caches[stack].entries[key]
            if entry.bytes < target_bytes:
                evicted = self.caches[stack].insert(key, target_bytes, dirty=True)
                self._record_near_occupancy()
                cursor = self._writeback(stack, evicted, cursor)
            self.kv_valid_tokens[key] = after_tokens
            self.initialized_kv.add(key)
            self.kv_keys_by_request[req.id].add((stack, key))
            self.caches[stack].touch(key, dirty=True)
        self.stats["logical_kv_read_bytes"] += read_bytes
        self.stats["logical_kv_write_bytes"] += write_bytes
        return cursor, read_bytes, write_bytes

    def process_step(
        self, requests: list[Any], start_s: float, baseline_latency_s: float,
        *, lm_head_latency_s: float = 0.0,
        expert_ids_by_layer: dict[int, tuple[int, ...]] | None = None,
    ) -> dict[str, Any]:
        if not requests:
            return {"exposed_stall_s": 0.0}
        if lm_head_latency_s < 0 or lm_head_latency_s > baseline_latency_s + 1e-12:
            raise ConfigurationError("LM-head compute budget must fit the baseline step")
        total_tokens = sum(int(req.step_tokens) for req in requests)
        kinds = {"prefill" if req.is_prefill else "decode" for req in requests}
        self._step_phase = next(iter(kinds)) if len(kinds) == 1 else "mixed"
        self._step_resources = {}
        bins = self._token_bins(requests, self._max_token_tile())
        sample_bins = [any(
            not req.is_prefill or position + count >= req.context_len
            for req, count, position in members
        ) for members, _ in bins]
        head_budget = lm_head_latency_s if any(sample_bins) else 0.0
        head_per_bin = head_budget / sum(sample_bins) if head_budget else 0.0
        layer_budget = baseline_latency_s - head_budget
        cursor = start_s
        before_read = self.stats["physical_page_read_bytes"]
        before_write = self.stats["physical_page_write_bytes"]
        self.stats["steps"] += 1
        self.stats["internal_token_tiles"] += len(bins)
        observed_experts: dict[int, set[int]] = defaultdict(set)
        for (members, token_count), samples in zip(bins, sample_bins):
            cursor = self._shrink_for_tile(token_count, cursor)
            cursor, embedding_bytes = self._transfer_embedding_batch(members, cursor)
            local_read: dict[str, int] = {"token_embedding": embedding_bytes}
            local_write: dict[str, int] = {}
            for layer, mixer in enumerate(self.model.layer_mixers):
                cursor = self._shrink_for_tile(token_count, cursor)
                for tensor_class, group in self.fixed_weight_groups[layer]:
                    for offset in range(0, len(group), self.profile.stacks):
                        wave = group[offset: offset + self.profile.stacks]
                        cursor = self._fetch_weight_wave(wave, cursor, tensor_class=tensor_class)
                        local_read[tensor_class] = local_read.get(tensor_class, 0) + sum(
                            size for _, _, size in wave
                        )
                if self.model.layer_ffns[layer] == "moe":
                    histogram: dict[int, int] = {}
                    for req, count, position in members:
                        routed = self.router.synthetic_histogram_range(req.id, position, count, layer)
                        for expert, routes in routed.items():
                            histogram[expert] = histogram.get(expert, 0) + routes
                    active = sorted(histogram)
                    observed_experts[layer].update(active)
                    self.stats["active_expert_union_sum"] += len(active)
                    for wave in self._expert_waves(layer, active):
                        cursor = self._fetch_weight_wave(wave, cursor, tensor_class="expert_weights")
                        local_read["expert_weights"] = local_read.get("expert_weights", 0) + sum(
                            size for _, _, size in wave
                        )
                for req, count, position in members:
                    if mixer == LINEAR:
                        cursor, reads, writes = self._touch_linear_state(req, layer, cursor)
                    elif mixer == FULL:
                        cursor, read, written = self._touch_attention_kv(
                            req, layer, position, count, cursor
                        )
                        reads, writes = {"kv_cache": read}, {"kv_cache": written}
                    else:
                        raise ConfigurationError(f"unsupported hybrid mixer {mixer!r}")
                    for kind, amount in reads.items():
                        local_read[kind] = local_read.get(kind, 0) + amount
                    for kind, amount in writes.items():
                        local_write[kind] = local_write.get(kind, 0) + amount
                kernel_s = layer_budget * token_count / total_tokens / self.model.num_layers
                compute_end = cursor + kernel_s
                for tensor_class in sorted(set(local_read) | set(local_write)):
                    bus = self.fabric.primary_access(
                        cursor,
                        read_bytes=int(local_read.get(tensor_class, 0)),
                        write_bytes=int(local_write.get(tensor_class, 0)),
                    )
                    self._record_reservations(bus, tensor_class)
                    compute_end = max(compute_end, max((r.end_s for r in bus), default=cursor))
                cursor = compute_end
                local_read = {}
                local_write = {}
            if samples:
                output_read = 0
                for offset in range(0, len(self.output_tiles), self.profile.stacks):
                    wave = self.output_tiles[offset: offset + self.profile.stacks]
                    cursor = self._fetch_weight_wave(wave, cursor)
                    output_read += sum(size for _, _, size in wave)
                bus = self.fabric.primary_access(cursor, read_bytes=output_read)
                self._record_reservations(bus, "weights")
                cursor = max(cursor + head_per_bin,
                             max((r.end_s for r in bus), default=cursor))
        if expert_ids_by_layer is not None:
            for layer, ids in expert_ids_by_layer.items():
                if observed_experts[layer] != set(ids):
                    raise ConfigurationError(
                        f"layer {layer} backend/memory expert union differs: "
                        f"{len(observed_experts[layer])} vs {len(ids)}"
                    )
        result = self._finish_step(
            cursor, start_s, baseline_latency_s, head_budget, len(bins), before_read, before_write
        )
        result["moe_expert_union_per_layer"] = {
            str(layer): len(ids) for layer, ids in observed_experts.items()
        }
        result["kv_cache_tile_tokens"] = self.kv_tile_tokens
        return result

    def release_request(self, request_id: int) -> None:
        super().release_request(request_id)
        for stack, key in self.kv_keys_by_request.pop(request_id, set()):
            self.caches[stack].remove(key)
            self.initialized_kv.discard(key)
            self.kv_valid_tokens.pop(key, None)

    def residency_ledger(self, rank_id: int) -> dict[str, Any]:
        rows = []
        for component in self.model.weight_components:
            rank_bytes = int(round(component.rank_stored_bytes(self.tp, 1)))
            tensor_class = {
                "routed_expert": "expert_weights",
                "shared_expert": "shared_expert_weights",
                "token_embedding": "token_embedding",
            }.get(component.access_pattern, "weights")
            rows.append({
                "rank_id": rank_id, "tp_rank": self.tp_rank,
                "tensor_class": tensor_class, "tensor": component.name,
                "logical_parameters": component.parameters,
                "global_stored_bytes": component.global_stored_bytes,
                "rank_stored_bytes": rank_bytes,
                "scale_bytes_global": component.scale_bytes,
                "tp_rule": component.tp_partition,
                "tp_units": component.tp_units,
                "pp_rule": component.pp_partition,
                "layer_indices": list(component.layer_indices),
                "backing_tier": "hbf",
                "cache_tier": "hbm_cache" if self.profile.mode == "h3_hbm_hbf" else "controller_sram",
                "cache_object_bytes_max": (
                    self.expert_base_bytes + 1 if component.access_pattern == "routed_expert"
                    else self.profile.weight_tile_bytes
                ),
                "live_interval": "model_service_lifetime; tiles resident only while cache retains them",
                "dirty_writeback": "never_read_only",
                "access_pattern": component.access_pattern,
                "source_id": component.source_id,
                "evidence_grade": (self.model.sources.get(component.source_id) or {}).get("grade", "D"),
            })
        for layer, mixer in enumerate(self.model.layer_mixers):
            if mixer == LINEAR:
                for tensor_class, size, dtype in (
                    ("linear_state", self.matrix_state_bytes_per_layer,
                     self.model.linear_attention.state_dtype),
                    ("convolution_state", self.conv_state_bytes_per_layer,
                     self.model.activation_dtype),
                ):
                    rows.append({
                        "rank_id": rank_id, "tp_rank": self.tp_rank,
                        "tensor_class": tensor_class,
                        "tensor": f"layer_{layer}_{tensor_class}", "layer": layer,
                        "rank_stored_bytes_per_request": size,
                        "storage_dtype": dtype, "tp_rule": "value_head_shard",
                        "backing_tier": "hbf",
                        "cache_tier": "hbm_cache" if self.profile.mode == "h3_hbm_hbf" else "controller_sram",
                        "cache_object_bytes_max": size,
                        "live_interval": "request_arrival_to_completion",
                        "dirty_writeback": "on_LRU_eviction; final_state_discarded_when_prefix_off",
                        "source_id": "official-fp8-config", "evidence_grade": "B",
                    })
            elif mixer == FULL:
                rows.append({
                    "rank_id": rank_id, "tp_rank": self.tp_rank,
                    "tensor_class": "kv_cache", "tensor": f"layer_{layer}_full_attention_kv",
                    "layer": layer, "rank_bytes_per_token": int(self.kv_bytes_per_token_layer),
                    "storage_dtype": self.model.kv_cache_dtype,
                    "tp_rule": (
                        "kv_heads_replicated" if self.tp > self.model.num_key_value_heads
                        else "kv_heads_sharded"
                    ),
                    "backing_tier": "hbf",
                    "cache_tier": "hbm_cache" if self.profile.mode == "h3_hbm_hbf" else "controller_sram",
                    "cache_object_tokens": self.kv_tile_tokens,
                    "cache_object_bytes_max": self.kv_tile_bytes,
                    "live_interval": "request_arrival_to_completion; grows_with_context",
                    "dirty_writeback": "on_LRU_eviction; final_KV_discarded_when_prefix_off",
                    "source_id": "official-fp8-config", "evidence_grade": "B",
                })
        rows.append({
            "rank_id": rank_id, "tp_rank": self.tp_rank,
            "tensor_class": "activation_workspace", "tensor": "token_tile_hidden_and_max_operator_temporary",
            "bytes_per_token": self.activation_workspace_bytes_per_token,
            "cache_tier": "hbm_workspace" if self.profile.mode == "h3_hbm_hbf" else "controller_sram",
            "live_interval": "one_token_tile_across_all_model_layers",
            "dirty_writeback": "none", "source_id": "analytic-shape", "evidence_grade": "D",
        })
        for stack in range(self.profile.stacks):
            rows.append({
                "rank_id": rank_id, "tp_rank": self.tp_rank,
                "tensor_class": "dma_and_weight_staging",
                "tensor": f"hbf_stack_{stack}_double_tile_and_dma",
                "rank_stored_bytes": self.profile.staging_reserved_bytes_per_stack,
                "cache_tier": "hbf_controller_sram", "live_interval": "service_lifetime_reserved",
                "dirty_writeback": "none", "source_id": self.profile.source_id,
                "evidence_grade": "D",
            })
        return {
            "schema_version": "hbf-residency-v1",
            "model_id": self.model.model_id,
            "architecture_id": self.profile.architecture_id,
            "device_id": self.device.device_id,
            "rank_id": rank_id,
            "tp_rank": self.tp_rank,
            "near_cache_tier": "hbm" if self.profile.mode == "h3_hbm_hbf" else "controller_sram",
            "near_cache_capacity_bytes_per_stack": self.near_bytes_per_stack,
            "hbf_controller_sram_capacity_bytes_per_stack": self.profile.controller_sram_bytes_per_stack,
            "hbf_staging_reserved_bytes_per_stack": self.profile.staging_reserved_bytes_per_stack,
            "maximum_internal_token_tile": self._max_token_tile(),
            "routing": {"mode": self.model.moe.routing.synthetic_mode,
                        "seed": self.model.moe.routing.seed,
                        "source_status": "synthetic_uniform_not_real_route"},
            "rows": rows,
        }
