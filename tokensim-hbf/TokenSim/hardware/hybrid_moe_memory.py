"""Finite HBF path for hybrid GDN/KDA + full attention + MoE text inference.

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
    @staticmethod
    def _component_tensor_class(component) -> str:
        if component.access_pattern == "routed_expert":
            return "expert_weights"
        if component.access_pattern == "shared_expert":
            return "shared_expert_weights"
        if component.access_pattern == "router":
            return "router_weights"
        if component.access_pattern == "hash_table":
            return "hash_table"
        if component.access_pattern == "engram_table":
            return "engram_table"
        if component.access_pattern == "engram_projection":
            return "engram_projection_weights"
        if component.access_pattern == "quant_scale":
            return "quant_scale"
        if component.access_pattern == "token_embedding":
            return "token_embedding"
        if component.access_stage == "compressor":
            return "compressor_weights"
        if component.access_stage in {"indexer", "indexer_key"}:
            return "indexer_weights"
        if component.name.startswith("hc_"):
            return "hyperconnection_weights"
        return "weights"

    def __init__(
        self, profile: MemorySystemProfile, model, device, *,
        tensor_parallel_size: int, tp_rank: int, _mla_moe_path: bool = False,
        _dense_attention_path: bool = False,
    ) -> None:
        expected_route = (
            "token_hash_then_uniform"
            if model.sparse_attention is not None
            and not model.sparse_attention.kv_source_layers
            else "token_layer_uniform"
        )
        if not _dense_attention_path and model.moe.routing.synthetic_mode != expected_route:
            raise ConfigurationError(f"hybrid HBF path needs {expected_route} routing")
        if tp_rank < 0 or tp_rank >= tensor_parallel_size:
            raise ConfigurationError("invalid hybrid TP rank")
        self.tp_rank = tp_rank
        super().__init__(
            profile, model, device, tensor_parallel_size=tensor_parallel_size,
            pipeline_parallel_size=1,
            _sparse_moe_path=model.sparse_attention is not None,
            _hybrid_moe_path=(model.sparse_attention is None and not _mla_moe_path
                              and not _dense_attention_path),
            _mla_moe_path=_mla_moe_path,
            _dense_attention_path=_dense_attention_path,
        )
        self.router = ExpertRouting(model.moe)
        self.kv_bytes_per_token_layer = (
            model.kv_cache_head_dim * dtype_bytes(model.kv_cache_dtype)
            if model.is_mla else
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
        self.prefix_block_location: dict[tuple[object, int], int] = {}
        self.prefix_tile_aliases: dict[tuple[int, int, int], tuple[int, tuple]] = {}
        routed_components = tuple(
            component for component in model.weight_components
            if component.access_pattern == "routed_expert"
        )
        if not routed_components and not _dense_attention_path:
            raise ConfigurationError("hybrid model lacks routed expert weight component")
        self.expert_layer_ordinals = {
            layer: ordinal
            for ordinal, layer in enumerate(model.moe.moe_layer_indices(model.num_layers))
        }
        expert_count = len(self.expert_layer_ordinals) * model.moe.num_experts
        routed_rank_bytes = sum(
            int(round(component.rank_stored_bytes(tensor_parallel_size, 1)))
            for component in routed_components
        )
        self.expert_base_bytes, self.expert_extra_bytes = (
            divmod(routed_rank_bytes, expert_count) if expert_count else (0, 0)
        )
        if expert_count:
            moe_temp = (
                2 * model.hidden_size
                + model.moe.num_experts_per_tok
                * (model.hidden_size + model.ffn_projection_count
                   * math.ceil(model.moe_intermediate_size / tensor_parallel_size))
            )
            self.activation_workspace_bytes_per_token = max(
                self.activation_workspace_bytes_per_token,
                math.ceil(moe_temp * dtype_bytes(model.activation_dtype)),
            )
        self.stats.update({
            "logical_kv_read_bytes": 0, "logical_kv_write_bytes": 0,
            "active_expert_union_sum": 0,
            "int4_w4a16_dequant_fragment_consumptions": 0,
        })
        self._fixed_cpu_layout = None
        from TokenSim.hardware.hbm_residency import initialize_hbm_first
        initialize_hbm_first(self)
        self._expert_cpu_layout = None
        if self._cpu_layouts_enabled:
            from TokenSim.hardware.cpu_layouts import fixed_layout, expert_layout
            signature = tuple(tuple(groups.items()) for groups in self.fixed_weight_groups)
            self._fixed_cpu_layout = fixed_layout(signature, self.profile.stacks)
            self._expert_cpu_layout = expert_layout(
                tuple(self.expert_layer_ordinals.items()), self.model.moe.num_experts,
                self.expert_base_bytes, self.expert_extra_bytes, self.profile.stacks,
            )


    def _attn_res_phase(self, layer, after_mixer, tokens, cursor, budget_s):
        # Fused analytical reduction: each candidate read twice (norm/score and
        # weighted sum), one reduced hidden output plus FP32 score vector.
        b = self.model.attn_res_block_size
        candidates = layer // b + 2 if after_mixer else (math.ceil(layer / b) + 1 if layer else 0)
        stage = "attn_res_post" if after_mixer else "attn_res_pre"
        cursor = self._run_fixed_stage(layer, stage, cursor, 0.0)
        read = tokens * self.model.hidden_size * candidates * dtype_bytes(self.model.activation_dtype) * 2
        write = tokens * (self.model.hidden_size * dtype_bytes(self.model.activation_dtype) + candidates * 4) if candidates else 0
        return self._consume_phase(cursor, budget_s, "attention_residual", read_bytes=int(read), write_bytes=int(write))

    def _weight_tiles(self):
        groups: list[dict[str, list[tuple[str, tuple[tuple[int, tuple, int], ...]]]]] = [
            defaultdict(list) for _ in range(self.model.num_layers)
        ]
        for component in self.model.weight_components:
            if component.access_pattern not in {
                "attention_layers", "linear_layers", "shared_expert", "router", "normalization",
                "per_layer", "engram_projection", "quant_scale",
            }:
                continue
            if not component.access_stage:
                raise ConfigurationError(
                    f"hybrid component {component.name} needs an explicit access_stage"
                )
            layers = component.layer_indices
            if not layers:
                raise ConfigurationError(f"component {component.name} needs layer indices")
            total = int(round(component.rank_stored_bytes(self.tp, 1)))
            base, extra = divmod(total, len(layers))
            for position, layer in enumerate(layers):
                amount = base + int(position < extra)
                tensor_class = self._component_tensor_class(component)
                groups[layer][component.access_stage].append((
                    tensor_class, self._split_tiles((component.name, layer), amount)
                ))
        self.fixed_weight_groups = tuple(
            {stage: tuple(entries) for stage, entries in layer_groups.items()}
            for layer_groups in groups
        )
        return tuple(
            tuple(tile for stage_groups in groups[layer].values()
                  for _, group in stage_groups for tile in group)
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
        if layer not in self.expert_layer_ordinals:
            raise ConfigurationError(f"layer {layer} has no routed experts")
        stacks = [deque() for _ in range(self.profile.stacks)]
        count = self.model.moe.num_experts
        for expert in active_ids:
            if expert < 0 or expert >= count:
                raise ConfigurationError("expert route outside model expert range")
            ordinal = self.expert_layer_ordinals[layer] * count + expert
            bytes_ = self.expert_base_bytes + int(ordinal < self.expert_extra_bytes)
            stack = expert % self.profile.stacks
            stacks[stack].append((stack, ("expert_weights", layer, expert), bytes_))
        while any(stacks):
            yield tuple(queue.popleft() for queue in stacks if queue)

    def _consume_phase(
        self, cursor: float, budget_s: float, tensor_class: str,
        *, read_bytes: int = 0, write_bytes: int = 0,
    ) -> float:
        """Consume a resident wave before the next wave may evict its tiles."""
        if self._service_packets is not None and self.fabric.lazy:
            fast = self._cpu_kernels.direct_primary(
                self, self._service_packets.primary_spec, cursor, budget_s,
                tensor_class, int(read_bytes), int(write_bytes))
            if fast is not None:
                return fast
        if self._cpu_kernels is not None:
            fast = self._cpu_kernels.consume_primary(
                self, cursor, budget_s, tensor_class, int(read_bytes), int(write_bytes)
            )
            if fast is not None:
                return fast
        bus = self.fabric.primary_access(
            cursor, read_bytes=int(read_bytes), write_bytes=int(write_bytes)
        ) if read_bytes or write_bytes else ()
        self._record_reservations(bus, tensor_class)
        return max(cursor + budget_s, max((reservation.end_s for reservation in bus), default=cursor))

    def _run_fixed_stage(self, layer: int, stage: str, cursor: float, budget_s: float) -> float:
        if self._fixed_cpu_layout is not None:
            total, waves = self._fixed_cpu_layout[layer].get(stage, (0, ()))
            if not total:
                return self._consume_phase(cursor, budget_s, stage)
            # Host-only: preclassify immutable whole-model resident weights.
            # Keep original wave order, per-wave budgets and every primary read.
            fast_pinned = (self.pin_model_weights_in_hbm
                           and hasattr(self, '_hbm_weight_keys')
                           and __import__('os').environ.get('TOKENSIM_HBM_PINNED_HOST_FAST', '1') == '1')
            if fast_pinned:
                cache = getattr(self, '_pinned_fixed_layouts', None)
                if cache is None:
                    cache = self._pinned_fixed_layouts = {}
                layout_key = (layer, stage)
                if layout_key not in cache:
                    eligible = all(key[0] in self._static_weight_prefixes
                                   for _, wave, _ in waves for _, key, _ in wave)
                    cache[layout_key] = (tuple((kind, (), amount) for kind, _, amount in waves)
                                         if eligible else None)
                empty = cache[layout_key]
                fast_pinned = empty is not None
                if fast_pinned:
                    if self._compiled_frame is not None:
                        self._compiled_waves.flush(self, True)
                    self.stats['logical_weight_read_bytes'] += total
                    self.stats['pinned_weight_read_bytes'] += total
                    expert_bytes = sum(amount for kind, _, amount in waves if kind == 'expert_weights')
                    if expert_bytes:
                        self.stats['logical_expert_weight_read_bytes'] += expert_bytes
                    waves = empty
            charged = 0.0
            consumed = 0
            units = []
            for tensor_class, wave, amount in waves:
                consumed += amount
                part = budget_s - charged if consumed == total else budget_s * amount / total
                units.append((wave, tensor_class, (part, tensor_class, amount)))
                charged += part
            return self._run_wave_units(units, cursor, count_weights=not fast_pinned)
        groups = self.fixed_weight_groups[layer].get(stage, ())
        total_bytes = sum(size for _, tiles in groups for _, _, size in tiles)
        if not total_bytes:
            return self._consume_phase(cursor, budget_s, stage)
        charged_s = 0.0
        consumed_bytes = 0
        units = []
        for tensor_class, tiles in groups:
            for offset in range(0, len(tiles), self.profile.stacks):
                wave = tiles[offset: offset + self.profile.stacks]
                wave_bytes = sum(size for _, _, size in wave)
                consumed_bytes += wave_bytes
                wave_budget_s = (
                    budget_s - charged_s if consumed_bytes == total_bytes
                    else budget_s * wave_bytes / total_bytes
                )
                units.append((wave, tensor_class, (wave_budget_s, tensor_class, wave_bytes)))
                charged_s += wave_budget_s
        return self._run_wave_units(units, cursor)

    def _run_experts(self, layer: int, active: list[int], cursor: float, budget_s: float) -> float:
        if self._expert_cpu_layout is not None:
            layout = self._expert_cpu_layout.get(layer)
            if layout is None:
                raise ConfigurationError(f"layer {layer} has no routed experts")
            if self._cpu_kernels is not None:
                try:
                    total, waves = self._cpu_kernels.expert_waves(layout, active, self.profile.stacks)
                except (ValueError, IndexError) as exc:
                    raise ConfigurationError("expert route outside model expert range") from exc
            else:
                groups = [deque() for _ in range(self.profile.stacks)]
                total = 0
                for expert in active:
                    if expert < 0 or expert >= len(layout):
                        raise ConfigurationError("expert route outside model expert range")
                    tile = layout[expert]
                    groups[tile[0]].append(tile)
                    total += tile[2]
                waves = []
                while any(groups):
                    wave = tuple(group.popleft() for group in groups if group)
                    waves.append((wave, sum(tile[2] for tile in wave)))
            if not total:
                return self._consume_phase(cursor, budget_s, "expert_weights")
            charged = 0.0
            consumed = 0
            units = []
            for wave, amount in waves:
                consumed += amount
                part = budget_s - charged if consumed == total else budget_s * amount / total
                units.append((wave, "expert_weights", (part, "expert_weights", amount)))
                charged += part
            return self._run_wave_units(units, cursor)
        total_bytes = sum(
            self.expert_base_bytes
            + int(self.expert_layer_ordinals[layer] * self.model.moe.num_experts
                  + expert < self.expert_extra_bytes)
            for expert in active
        )
        if not total_bytes:
            return self._consume_phase(cursor, budget_s, "expert_weights")
        charged_s = 0.0
        consumed_bytes = 0
        units = []
        for wave in self._expert_waves(layer, active):
            wave_bytes = sum(size for _, _, size in wave)
            consumed_bytes += wave_bytes
            wave_budget_s = (
                budget_s - charged_s if consumed_bytes == total_bytes
                else budget_s * wave_bytes / total_bytes
            )
            units.append((wave, "expert_weights",
                          (wave_budget_s, "expert_weights", wave_bytes)))
            charged_s += wave_budget_s
        return self._run_wave_units(units, cursor)

    def _touch_linear_state(self, req: Any, layer: int, cursor: float):
        stack = self._state_stack(req.id, layer)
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
        core_budget_s: float,
    ) -> tuple[float, int, int]:
        stack = (req.id + layer) % self.profile.stacks
        read_bytes = first_token * self.kv_bytes_per_token_layer
        write_bytes = token_count * self.kv_bytes_per_token_layer
        total_io_bytes = read_bytes + write_bytes
        consumed_io_bytes = 0
        charged_budget_s = 0.0

        def consume_tile(*, read: int = 0, write: int = 0) -> None:
            nonlocal cursor, consumed_io_bytes, charged_budget_s
            amount = read + write
            consumed_io_bytes += amount
            tile_budget_s = (
                core_budget_s - charged_budget_s if consumed_io_bytes == total_io_bytes
                else core_budget_s * amount / total_io_bytes
            )
            # One KV tile is consumed while resident, then the next may evict
            # it. Online attention keeps only its accumulator in the already
            # reserved activation workspace, not a full score matrix.
            cursor = self._consume_phase(
                cursor, tile_budget_s, "kv_cache", read_bytes=read, write_bytes=write
            )
            charged_budget_s += tile_budget_s

        native_reads = None
        if ((self._service_packets is not None or self._compiled_waves is not None)
                and self.fabric.lazy and first_token > 0
                and not self.prefix_tile_aliases
                and not (self.prefix_cache_config and self.prefix_cache_config.prefix_caching)):
            # Stream existing KV with the same ordered cache transitions as
            # _fetch, including misses and dirty victims. Only batch host work.
            units = []
            for tile in range(math.ceil(first_token / self.kv_tile_tokens)):
                key = ("kv_cache", req.id, layer, tile)
                valid = self.kv_valid_tokens.get(key, 0)
                expected = min(self.kv_tile_tokens, first_token - tile * self.kv_tile_tokens)
                if valid != expected:
                    raise ConfigurationError(f"missing prior KV for request {req.id} layer {layer} tile {tile}")
                amount = int(valid * self.kv_bytes_per_token_layer)
                part = core_budget_s * amount / total_io_bytes
                units.append((((stack, key, amount),), "kv_cache", (part, "kv_cache", amount)))
                self.kv_keys_by_request[req.id].add((stack, key))
                self.prefix_restored_state_keys.discard(key)
                self.prefix_restore_origin.pop(key, None)
                consumed_io_bytes += amount
                charged_budget_s += part
            cursor = self._run_wave_units(units, cursor, count_weights=False, serial_writebacks=True)
            native_reads = cursor, consumed_io_bytes, charged_budget_s
            self._cpu_kv_batches += 1
        if (native_reads is None and self._cpu_kernels is not None and first_token > self.kv_tile_tokens
                and not self.prefix_tile_aliases
                and not (self.prefix_cache_config and self.prefix_cache_config.prefix_caching)):
            native_reads = self._cpu_kernels.resident_kv_reads(
                self, req.id, layer, stack, first_token, self.kv_tile_tokens,
                float(self.kv_bytes_per_token_layer), cursor, core_budget_s, float(total_io_bytes),
            )
            if native_reads is not None:
                cursor, consumed_io_bytes, charged_budget_s = native_reads
                self._cpu_kv_batches += 1
        for tile in range(0 if native_reads is not None else math.ceil(first_token / self.kv_tile_tokens)):
            alias = self.prefix_tile_aliases.get((req.id, layer, tile))
            tile_stack, key = alias if alias is not None else (
                stack, ("kv_cache", req.id, layer, tile)
            )
            valid = self.kv_valid_tokens.get(key, 0)
            expected_valid = min(self.kv_tile_tokens, first_token - tile * self.kv_tile_tokens)
            if valid != expected_valid:
                raise ConfigurationError(f"missing prior KV for request {req.id} layer {layer} tile {tile}")
            tile_bytes = int(valid * self.kv_bytes_per_token_layer)
            cursor = self._fetch(tile_stack, key, tile_bytes, cursor)
            if alias is None:
                self.kv_keys_by_request[req.id].add((tile_stack, key))
            consume_tile(read=tile_bytes)
        first_new = first_token // self.kv_tile_tokens
        last_new = (first_token + token_count - 1) // self.kv_tile_tokens
        for tile in range(first_new, last_new + 1):
            key = ("kv_cache", req.id, layer, tile)
            before_tokens = self.kv_valid_tokens.get(key, 0)
            expected_before = max(0, first_token - tile * self.kv_tile_tokens)
            if before_tokens != expected_before:
                raise ConfigurationError(
                    f"non-causal KV append for request {req.id} layer {layer} tile {tile}"
                )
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
                self._record_near_occupancy(stack)
                cursor = self._writeback(stack, evicted, cursor)
            self.kv_valid_tokens[key] = after_tokens
            self.initialized_kv.add(key)
            self.kv_keys_by_request[req.id].add((stack, key))
            self.caches[stack].touch(key, dirty=True)
            consume_tile(write=(after_tokens - before_tokens) * self.kv_bytes_per_token_layer)
        if consumed_io_bytes != total_io_bytes:
            raise ConfigurationError("KV streaming did not conserve logical read/write bytes")
        self.stats["logical_kv_read_bytes"] += read_bytes
        self.stats["logical_kv_write_bytes"] += write_bytes
        return cursor, read_bytes, write_bytes

    def process_step(
        self, requests: list[Any], start_s: float, baseline_latency_s: float,
        *, lm_head_latency_s: float = 0.0,
        expert_ids_by_layer: dict[int, tuple[int, ...]] | None = None,
        layer_phase_budget_us: list[dict[str, Any]] | None = None,
        step_overhead_budget_us: float | None = None,
    ) -> dict[str, Any]:
        if not requests:
            return {"exposed_stall_s": 0.0}
        if lm_head_latency_s < 0 or lm_head_latency_s > baseline_latency_s + 1e-12:
            raise ConfigurationError("LM-head compute budget must fit the baseline step")
        if layer_phase_budget_us is None or len(layer_phase_budget_us) != self.model.num_layers:
            raise ConfigurationError("hybrid HBF path needs a budget for every model layer")
        if step_overhead_budget_us is None or step_overhead_budget_us < 0:
            raise ConfigurationError("hybrid HBF path needs a nonnegative step overhead budget")
        phase_keys = (
            "mixer_pre_us", "mixer_core_us", "mixer_post_us", "mixer_comm_us",
            "ffn_router_us", "ffn_expert_us", "ffn_shared_us", "ffn_dense_us", "ffn_comm_us",
        )
        if self.model.attn_res_block_size:
            phase_keys += ("attn_res_pre_us", "attn_res_post_us")
        if self.model.routed_expert_hidden_size:
            phase_keys += ("ffn_latent_post_us", "ffn_latent_comm_us")
        for layer, budget in enumerate(layer_phase_budget_us):
            if budget.get("layer") != layer or any(budget.get(key, -1) < 0 for key in phase_keys):
                raise ConfigurationError(f"invalid hybrid layer phase budget at layer {layer}")
        allocated_s = (
            sum(sum(budget[key] for key in phase_keys) for budget in layer_phase_budget_us)
            + step_overhead_budget_us
        ) * 1e-6 + lm_head_latency_s
        if not math.isclose(allocated_s, baseline_latency_s, rel_tol=1e-8, abs_tol=1e-9):
            raise ConfigurationError("hybrid layer phase budgets do not conserve baseline latency")
        total_tokens = sum(int(req.step_tokens) for req in requests)
        kinds = {"prefill" if req.is_prefill else "decode" for req in requests}
        self._step_phase = next(iter(kinds)) if len(kinds) == 1 else "mixed"
        self._reset_step_resources()
        self._compiled_defer_rows = self._compiled_waves is not None
        bins = self._token_bins(requests, self._max_token_tile())
        dequant_totals_us = [
            sum(budget.get("ffn_expert_dequant_us_by_bin", ()))
            for budget in layer_phase_budget_us
        ]
        for layer, budget in enumerate(layer_phase_budget_us):
            schedule = budget.get("ffn_expert_dequant_us_by_bin", ())
            if schedule and (len(schedule) != len(bins)
                             or len(budget.get("ffn_expert_dequant_active_by_bin", ())) != len(bins)
                             or len(budget.get("ffn_expert_dequant_fragments_by_bin", ())) != len(bins)
                             or dequant_totals_us[layer] > budget["ffn_expert_us"] + 1e-7):
                raise ConfigurationError(f"invalid INT4 token-bin dequant schedule at layer {layer}")
        sample_bins = [any(
            not req.is_prefill or position + count >= req.context_len
            for req, count, position in members
        ) for members, _ in bins]
        head_budget = lm_head_latency_s if any(sample_bins) else 0.0
        head_per_bin = head_budget / sum(sample_bins) if head_budget else 0.0
        cursor = start_s
        before_read = self.stats["physical_page_read_bytes"]
        before_write = self.stats["physical_page_write_bytes"]
        self.stats["steps"] += 1
        self.stats["internal_token_tiles"] += len(bins)
        fragments_before = self.stats["int4_w4a16_dequant_fragment_consumptions"]
        observed_experts: dict[int, set[int]] = defaultdict(set)
        for bin_index, ((members, token_count), samples) in enumerate(
            zip(bins, sample_bins)
        ):
            token_fraction = token_count / total_tokens
            cursor = self._shrink_for_tile(token_count, cursor)
            cursor, embedding_bytes = self._transfer_embedding_batch(members, cursor)
            cursor = self._consume_phase(
                cursor, 0.0, "token_embedding", read_bytes=embedding_bytes
            )
            for layer, mixer in enumerate(self.model.layer_mixers):
                budget = layer_phase_budget_us[layer]
                cursor = self._shrink_for_tile(token_count, cursor)
                if self.model.attn_res_block_size:
                    cursor = self._attn_res_phase(layer, False, token_count, cursor, budget["attn_res_pre_us"] * token_fraction * 1e-6)
                cursor = self._run_fixed_stage(
                    layer, "mixer_pre", cursor, budget["mixer_pre_us"] * token_fraction * 1e-6
                )
                core_budget_s = budget["mixer_core_us"] * token_fraction * 1e-6
                for req, count, position in members:
                    req_budget_s = core_budget_s * count / token_count
                    if mixer == LINEAR:
                        cursor, reads, writes = self._touch_linear_state(req, layer, cursor)
                    elif mixer == FULL:
                        cursor, _, _ = self._touch_attention_kv(
                            req, layer, position, count, cursor, req_budget_s
                        )
                        continue  # KV tiles already consumed and charged above.
                    else:
                        raise ConfigurationError(f"unsupported hybrid mixer {mixer!r}")
                    tensor_classes = sorted(set(reads) | set(writes))
                    total_io = sum(reads.get(kind, 0) + writes.get(kind, 0)
                                   for kind in tensor_classes)
                    if not total_io:
                        cursor = self._consume_phase(cursor, req_budget_s, "mixer_core")
                    else:
                        charged_s = 0.0
                        for index, kind in enumerate(tensor_classes):
                            io = reads.get(kind, 0) + writes.get(kind, 0)
                            kind_budget_s = (
                                req_budget_s - charged_s if index == len(tensor_classes) - 1
                                else req_budget_s * io / total_io
                            )
                            cursor = self._consume_phase(
                                cursor, kind_budget_s, kind,
                                read_bytes=reads.get(kind, 0), write_bytes=writes.get(kind, 0),
                            )
                            charged_s += kind_budget_s
                cursor = self._run_fixed_stage(
                    layer, "mixer_post", cursor, budget["mixer_post_us"] * token_fraction * 1e-6
                )
                cursor = self._consume_phase(
                    cursor, budget["mixer_comm_us"] * token_fraction * 1e-6, "tp_communication"
                )
                if self.model.attn_res_block_size:
                    cursor = self._attn_res_phase(layer, True, token_count, cursor, budget["attn_res_post_us"] * token_fraction * 1e-6)
                cursor = self._run_fixed_stage(layer, "ffn_pre", cursor, 0.0)
                cursor = self._run_fixed_stage(
                    layer, "router", cursor, budget["ffn_router_us"] * token_fraction * 1e-6
                )
                if self.model.layer_ffns[layer] == "moe":
                    active = self.router.synthetic_union(
                        [(req.id, position, count) for req, count, position in members], layer
                    )
                    observed_experts[layer].update(active)
                    self.stats["active_expert_union_sum"] += len(active)
                    dequant_schedule = budget.get("ffn_expert_dequant_us_by_bin", ())
                    if dequant_schedule:
                        if len(active) != budget["ffn_expert_dequant_active_by_bin"][bin_index]:
                            raise ConfigurationError("backend/memory INT4 token-bin expert union differs")
                        self.stats["int4_w4a16_dequant_fragment_consumptions"] += (
                            budget["ffn_expert_dequant_fragments_by_bin"][bin_index]
                        )
                        expert_budget_s = (
                            (budget["ffn_expert_us"] - dequant_totals_us[layer])
                            * token_fraction
                            + dequant_schedule[bin_index]
                        ) * 1e-6
                    else:
                        expert_budget_s = budget["ffn_expert_us"] * token_fraction * 1e-6
                    cursor = self._run_experts(
                        layer, active, cursor, expert_budget_s,
                    )
                else:
                    cursor = self._run_fixed_stage(
                        layer, "dense_ffn", cursor,
                        budget["ffn_dense_us"] * token_fraction * 1e-6
                    )
                if self.model.routed_expert_hidden_size and self.model.layer_ffns[layer] == "moe":
                    cursor = self._consume_phase(cursor, budget["ffn_latent_comm_us"] * token_fraction * 1e-6, "tp_latent_communication")
                    cursor = self._run_fixed_stage(layer, "latent_post", cursor, budget["ffn_latent_post_us"] * token_fraction * 1e-6)
                cursor = self._run_fixed_stage(
                    layer, "shared_ffn", cursor, budget["ffn_shared_us"] * token_fraction * 1e-6
                )
                cursor = self._consume_phase(
                    cursor, budget["ffn_comm_us"] * token_fraction * 1e-6, "tp_communication"
                )
            if samples:
                if self.model.attn_res_block_size:
                    candidates = math.ceil(self.model.num_layers / self.model.attn_res_block_size) + 1
                    width = token_count * self.model.hidden_size * dtype_bytes(self.model.activation_dtype)
                    cursor = self._consume_phase(cursor, 0.0, "attention_residual_output", read_bytes=int(2 * candidates * width), write_bytes=int(width + 4 * candidates * token_count))
                total_output_bytes = sum(size for _, _, size in self.output_tiles)
                consumed_output_bytes = 0
                charged_head_s = 0.0
                units = []
                for offset in range(0, len(self.output_tiles), self.profile.stacks):
                    wave = self.output_tiles[offset: offset + self.profile.stacks]
                    wave_bytes = sum(size for _, _, size in wave)
                    consumed_output_bytes += wave_bytes
                    wave_budget_s = (
                        head_per_bin - charged_head_s
                        if consumed_output_bytes == total_output_bytes
                        else head_per_bin * wave_bytes / total_output_bytes
                    )
                    units.append((wave, "weights", (wave_budget_s, "weights", wave_bytes)))
                    charged_head_s += wave_budget_s
                cursor = self._run_wave_units(units, cursor)
                if not total_output_bytes:
                    cursor = self._consume_phase(cursor, head_per_bin, "lm_head")
        cursor = self._consume_phase(cursor, step_overhead_budget_us * 1e-6, "step_overhead")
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
        result["int4_w4a16_dequant_fragment_consumptions"] = (
            self.stats["int4_w4a16_dequant_fragment_consumptions"] - fragments_before
        )
        return result

    def release_request(self, request_id: int) -> None:
        super().release_request(request_id)
        for stack, key in self.kv_keys_by_request.pop(request_id, set()):
            if key in self.initialized_kv:
                self.stats["logical_kv_objects_invalidated"] = self.stats.get("logical_kv_objects_invalidated", 0) + 1
            self.caches[stack].remove(key)
            self.initialized_kv.discard(key)
            self.kv_valid_tokens.pop(key, None)
        for identity in tuple(self.prefix_tile_aliases):
            if identity[0] == request_id:
                del self.prefix_tile_aliases[identity]

    def configure_prefix(self, cache_config) -> None:
        super().configure_prefix(cache_config)
        if cache_config.prefix_caching:
            # One physical KV object per BlockManager prefix block: a cached
            # full block can be shared without copying a partly reused 1024-
            # token tile. Prefix-off keeps the prior larger streaming tile.
            self.kv_tile_tokens = cache_config.block_size
            self.kv_tile_bytes = int(self.kv_tile_tokens * self.kv_bytes_per_token_layer)

    def has_prefix_snapshot(self, key) -> bool:
        return super().has_prefix_snapshot(key) and all(
            (key, layer) in self.prefix_block_location
            for layer, mixer in enumerate(self.model.layer_mixers) if mixer == FULL
        )

    def drop_prefix_snapshot(self, key) -> bool:
        if not super().drop_prefix_snapshot(key):
            return False
        for layer, mixer in enumerate(self.model.layer_mixers):
            if mixer != FULL:
                continue
            stack = self.prefix_block_location.pop((key, layer), None)
            if stack is None:
                continue
            identity = ("prefix_kv", key, layer)
            self.caches[stack].remove(identity)
            self.kv_valid_tokens.pop(identity, None)
            self.initialized_kv.discard(identity)
        return True

    def publish_prefix_step(self, boundaries: list[tuple],
                            ready_s: float) -> tuple[float, list[dict]]:
        finish, events = super().publish_prefix_step(boundaries, ready_s)
        for key, tokens, _, request_id in boundaries:
            if self.prefix_snapshot_required and not self.prefix_store.has(key):
                # Keep the request-private KV object when its matching state
                # checkpoint could not fit. No later request may alias it.
                continue
            tile = tokens // self.kv_tile_tokens - 1
            for layer, mixer in enumerate(self.model.layer_mixers):
                if mixer != FULL:
                    continue
                stack = (request_id + layer) % self.profile.stacks
                private = ("kv_cache", request_id, layer, tile)
                shared = ("prefix_kv", key, layer)
                valid = self.kv_valid_tokens.pop(private, self.kv_tile_tokens)
                self.initialized_kv.discard(private)
                entry = self.caches[stack].remove(private)
                canonical = self.prefix_block_location.get((key, layer))
                if canonical is None:
                    canonical = stack
                    self.prefix_block_location[(key, layer)] = canonical
                    self.kv_valid_tokens[shared] = valid
                    self.initialized_kv.add(shared)
                    if entry is not None:
                        evicted = self.caches[canonical].insert(
                            shared, entry.bytes, dirty=entry.dirty,
                        )
                        if evicted:
                            raise ConfigurationError("prefix KV rename unexpectedly evicted a near-cache object")
                elif self.kv_valid_tokens.get(shared, valid) != valid:
                    raise ConfigurationError("same prefix key has inconsistent KV block length")
                else:
                    self.kv_valid_tokens.setdefault(shared, valid)
                    self.initialized_kv.add(shared)
                self.kv_keys_by_request[request_id].discard((stack, private))
                self.prefix_tile_aliases[(request_id, layer, tile)] = (canonical, shared)
        return finish, events

    def restore_prefix(self, req, key, tokens: int, *, keys=(),
                       ready_s: float = 0.0) -> tuple[float, list[dict]]:
        cursor, events = super().restore_prefix(
            req, key, tokens, keys=keys, ready_s=ready_s,
        )
        for layer, mixer in enumerate(self.model.layer_mixers):
            if mixer != FULL:
                continue
            for tile in range(math.ceil(tokens / self.kv_tile_tokens)):
                if tile >= len(keys):
                    raise ConfigurationError("prefix KV restore lacks one chained block key")
                prefix_key = keys[tile]
                stack = self.prefix_block_location.get((prefix_key, layer))
                if stack is None:
                    raise ConfigurationError("prefix KV block lacks a near/backing identity")
                valid = min(self.kv_tile_tokens,
                            tokens - tile * self.kv_tile_tokens)
                identity = ("prefix_kv", prefix_key, layer)
                self.kv_valid_tokens[identity] = valid
                self.initialized_kv.add(identity)
                self.prefix_tile_aliases[(req.id, layer, tile)] = (stack, identity)
        return cursor, events

    def residency_ledger(self, rank_id: int) -> dict[str, Any]:
        rows = []
        architecture_source = next(
            (source_id for source_id, source in self.model.sources.items()
             if source.get("grade") in {"A", "B"}),
            "model-architecture-config",
        )
        for component in self.model.weight_components:
            rank_bytes = int(round(component.rank_stored_bytes(self.tp, 1)))
            tensor_class = self._component_tensor_class(component)
            pinned_component = self.pin_model_weights_in_hbm or (component.access_pattern == "token_embedding" and self.pin_embedding_in_hbm)
            pin_bytes=getattr(self,'hbm_component_pinned_bytes',{}).get(component.name,0)
            pinned_component=pin_bytes==rank_bytes and component.access_pattern!='inactive_checkpoint'
            rows.append({
                "rank_hbm_static_bytes": pin_bytes,
                "rank_spilled_static_bytes": rank_bytes-pin_bytes if pin_bytes is not None else None,
                "deployment_policy": getattr(self,'hbm_weight_deployment',{}).get('policy'),
                "rank_id": rank_id, "tp_rank": self.tp_rank,
                "tensor_class": tensor_class, "tensor": component.name,
                "logical_parameters": component.parameters,
                "global_stored_bytes": component.global_stored_bytes,
                "rank_stored_bytes": rank_bytes,
                "scale_bytes_global": component.scale_bytes,
                "storage_dtype": component.dtype,
                "tp_rule": component.tp_partition,
                "tp_units": component.tp_units,
                "pp_rule": component.pp_partition,
                "layer_indices": list(component.layer_indices),
                "backing_tier": self.backing_tier,
                "cache_tier": ("not_active_text_workload" if component.access_pattern == "inactive_checkpoint" else "hbm_pinned" if pinned_component
                               else "hbm_staging_only" if self.profile.mode == "hbm_ssd"
                               and component.access_pattern == "token_embedding"
                               else "hbm_static_partial_and_overflow_cache" if pin_bytes else "hbm_cache" if self.profile.mode in {"h3_hbm_hbf", "hbm_ssd"}
                               else "controller_sram"),
                "cache_object_bytes_max": (
                    None if component.access_pattern == "token_embedding"
                    else self.expert_base_bytes + int(self.expert_extra_bytes > 0)
                    if component.access_pattern == "routed_expert"
                    else self.profile.weight_tile_bytes
                ),
                "live_interval": ("model_service_lifetime; static HBM subset never evicted"
                                  if self.pin_model_weights_in_hbm
                                  else "model_service_lifetime; tiles resident only while cache retains them"),
                "dirty_writeback": "never_read_only",
                "access_pattern": component.access_pattern,
                "access_stage": component.access_stage,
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
                        "backing_tier": self.backing_tier,
                        "cache_tier": "hbm_cache" if self.profile.mode in {"h3_hbm_hbf", "hbm_ssd"} else "controller_sram",
                        "cache_object_bytes_max": size,
                        "live_interval": "request_arrival_to_completion",
                        "dirty_writeback": "on_LRU_eviction; final_state_discarded_when_prefix_off",
                        "source_id": architecture_source, "evidence_grade": "B",
                    })
            elif mixer == FULL:
                rows.append({
                    "rank_id": rank_id, "tp_rank": self.tp_rank,
                    "tensor_class": "kv_cache", "tensor": f"layer_{layer}_full_attention_kv",
                    "layer": layer, "rank_bytes_per_token": int(self.kv_bytes_per_token_layer),
                    "storage_dtype": self.model.kv_cache_dtype,
                    "tp_rule": (
                        "replicated_mla_latent" if self.model.is_mla
                        else "kv_heads_replicated" if self.tp > self.model.num_key_value_heads
                        else "kv_heads_sharded"
                    ),
                    "backing_tier": self.backing_tier,
                    "cache_tier": "hbm_cache" if self.profile.mode in {"h3_hbm_hbf", "hbm_ssd"} else "controller_sram",
                    "cache_object_tokens": self.kv_tile_tokens,
                    "cache_object_bytes_max": self.kv_tile_bytes,
                    "live_interval": "request_arrival_to_completion; grows_with_context",
                    "dirty_writeback": "on_LRU_eviction; final_KV_discarded_when_prefix_off",
                    "source_id": architecture_source, "evidence_grade": "B",
                })
        rows.append({
            "rank_id": rank_id, "tp_rank": self.tp_rank,
            "tensor_class": "activation_workspace", "tensor": "token_tile_hidden_and_max_operator_temporary",
            "bytes_per_token": self.activation_workspace_bytes_per_token,
            "cache_tier": "hbm_workspace" if self.profile.mode in {"h3_hbm_hbf", "hbm_ssd"} else "controller_sram",
            "live_interval": "one_token_tile_across_all_model_layers",
            "dirty_writeback": "none", "source_id": "analytic-shape", "evidence_grade": "D",
        })
        for stack in range(self.profile.stacks):
            rows.append({
                "rank_id": rank_id, "tp_rank": self.tp_rank,
                "tensor_class": "dma_and_weight_staging",
                "tensor": (f"ssd_drive_{stack}_double_tile_and_dma"
                           if self.profile.mode == "hbm_ssd"
                           else f"hbf_stack_{stack}_double_tile_and_dma"),
                "rank_stored_bytes": self.profile.staging_reserved_bytes_per_stack,
                "cache_tier": ("hbm_staging" if self.profile.mode == "hbm_ssd"
                               else "hbf_controller_sram"),
                "live_interval": "service_lifetime_reserved",
                "dirty_writeback": "none", "source_id": self.profile.source_id,
                "evidence_grade": "D",
            })
        rows.extend(self._dequant_workspace_ledger_rows(rank_id))
        return {
            "schema_version": "hbf-residency-v1",
            "model_id": self.model.model_id,
            "architecture_id": self.profile.architecture_id,
            "device_id": self.device.device_id,
            "rank_id": rank_id,
            "tp_rank": self.tp_rank,
            "near_cache_tier": "hbm" if self.profile.mode in {"h3_hbm_hbf", "hbm_ssd"} else "controller_sram",
            "near_cache_capacity_bytes_per_stack": self.near_bytes_per_stack,
            "hbf_controller_sram_capacity_bytes_per_stack": self.profile.controller_sram_bytes_per_stack,
            "hbf_staging_reserved_bytes_per_stack": self.profile.staging_reserved_bytes_per_stack,
            "w4a16_dequant_workspace_bytes_per_stack": self.dequant_workspace_bytes_per_stack,
            "maximum_internal_token_tile": self._max_token_tile(),
            "routing": {"mode": self.model.moe.routing.synthetic_mode,
                        "seed": self.model.moe.routing.seed,
                        "source_status": "synthetic_uniform_not_real_route"},
            "rows": rows,
        }
