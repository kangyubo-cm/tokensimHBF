"""Finite HBF service path for compressed sparse attention with MoE.

Window KV, completed compressed groups, indexer cache and FP32 incremental
compressor state are separate. The source trace contains lengths and hashes,
not actual indexer scores or token IDs. Sparse historical reads therefore use
an explicit deterministic uniform page-occupancy assumption, and the event
metadata must identify that assumption rather than imply a measured route.
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

from TokenSim.errors import ConfigurationError
from TokenSim.hardware.device import dtype_bytes
from TokenSim.hardware.hybrid_moe_memory import HybridMoeMemorySystem
from TokenSim.operator_data.sparse_work import sparse_range_work, expected_selected_unique_groups


class SparseMoeMemorySystem(HybridMoeMemorySystem):
    def __init__(self, profile, model, device, *, tensor_parallel_size: int, tp_rank: int,
                 _allow_source_owned: bool = False) -> None:
        if model.sparse_attention is None:
            raise ConfigurationError("sparse HBF system needs a sparse_attention model")
        if (model.sparse_attention.kv_source_layers or model.sparse_attention.encoder_layers) and not _allow_source_owned:
            raise ConfigurationError("source-owned CED/CSA2 needs its separate M6 HBF path")
        super().__init__(profile, model, device, tensor_parallel_size=tensor_parallel_size,
                         tp_rank=tp_rank)
        self.sparse = model.sparse_attention
        # Only resident compressed tiles for the queried request/layer matter
        # when estimating a selected cold read. A3 can retain many unrelated
        # weight, hash and state entries, so scanning every stack on every
        # sparse layer makes a long trace grow with the entire HBM cache.
        self._compressed_cached_tiles: dict[tuple[int, int], dict[tuple[int, int], int]] = {}
        for stack, cache in enumerate(self.caches):
            if cache.entries:
                raise ConfigurationError("sparse cache index must bind before admission")
            cache.on_entry_change = (
                lambda entry, inserted, stack=stack:
                self._track_compressed_cache_entry(stack, entry, inserted)
            )
        # A fixed score/top-k tile is reused over query subtiles. Dense
        # prefill score matrices are never parked whole in controller SRAM.
        self._extra_workspace_bytes_per_stack = self.sparse.score_workspace_bytes_per_stack
        self._current_workspace_bytes_per_stack += self._extra_workspace_bytes_per_stack
        self.window_valid: dict[tuple, int] = {}
        self.history_entries: dict[tuple, int] = {}
        self.sparse_initialized: set[tuple] = set()
        self.partial_state_live_slots: dict[tuple, int] = {}
        self.sparse_keys_by_request: dict[int, set[tuple[int, tuple]]] = defaultdict(set)
        self.stats.update({
            "logical_window_read_bytes": 0, "logical_window_write_bytes": 0,
            "logical_compressed_read_bytes": 0, "logical_compressed_write_bytes": 0,
            "logical_indexer_read_bytes": 0, "logical_indexer_write_bytes": 0,
            "logical_compressor_state_read_bytes": 0,
            "logical_compressor_state_write_bytes": 0,
            "logical_hash_table_read_bytes": 0,
            "synthetic_selected_unique_pages": 0,
            "indexer_score_workspace_reserved_bytes_per_stack": self._extra_workspace_bytes_per_stack,
            "indexer_score_query_subtiles": 0,
            "indexer_score_subtile_max_tokens": 0,
            "w4a16_dequant_fragment_consumptions": 0,
        })

        self._initialize_sparse_residency()

    # Re-plan only after the sparse score workspace has been reserved.
    def _initialize_sparse_residency(self):
        from TokenSim.hardware.hbm_residency import initialize_hbm_first
        initialize_hbm_first(self)

    def _track_compressed_cache_entry(self, stack: int, entry, inserted: bool) -> None:
        key = entry.key
        if not isinstance(key, tuple) or len(key) != 4 or key[0] != "compressed_kv":
            return
        owner = (key[1], key[2])
        location = (stack, key[3])
        if inserted:
            self._compressed_cached_tiles.setdefault(owner, {})[location] = entry.bytes
        else:
            tiles = self._compressed_cached_tiles[owner]
            if tiles.pop(location) != entry.bytes:
                raise ConfigurationError("compressed cache index diverged from finite LRU")
            if not tiles:
                del self._compressed_cached_tiles[owner]

    def _cached_compressed_entry_count(
        self, req_id: int, layer: int, available_groups: int,
        entry_bytes: int, entries_per_tile: int,
    ) -> int:
        return sum(
            max(0, min(bytes_ // entry_bytes,
                       available_groups - tile * entries_per_tile))
            for (_, tile), bytes_ in self._compressed_cached_tiles.get(
                (req_id, layer), {}
            ).items()
        )

    def _score_subtiles(self, start: int, count: int, ratio: int,
                        groups: int) -> tuple[tuple[int, int], ...]:
        if not groups:
            return ()
        capacity = self._extra_workspace_bytes_per_stack * self.profile.stacks
        per_query = self._score_bytes_per_query(groups)
        if per_query > capacity:
            raise ConfigurationError(
                f"one indexer score/top-k query needs {per_query} B, "
                f"but bounded workspace has {capacity} B"
            )
        limit = max(1, capacity // per_query)
        return tuple((start + offset, min(limit, count - offset))
                     for offset in range(0, count, limit))

    def _score_bytes_per_query(self, groups: int) -> int:
        return groups * 2 + self.sparse.indexer_topk * (2 + 4)

    def _remember(self, req_id: int, stack: int, key: tuple) -> None:
        self.sparse_keys_by_request[req_id].add((stack, key))

    def _lookup_hash_table(self, members: list[tuple[Any, int, int]],
                           layer: int, cursor: float) -> float:
        if layer >= self.sparse.hash_router_layers:
            return cursor
        page_size = self.profile.page_bytes
        row_bytes = self.model.moe.num_experts_per_tok * 8
        by_page: dict[int, int] = defaultdict(int)
        for req, count, start in members:
            for position in range(start, start + count):
                token_id = self.router.synthetic_token_id(req, position)
                first = token_id * row_bytes
                last = first + row_bytes
                for page in range(first // page_size, (last - 1) // page_size + 1):
                    by_page[page] += min(last, (page + 1) * page_size) - max(first, page * page_size)
        for page, logical_bytes in sorted(by_page.items()):
            stack = page % self.profile.stacks
            key = ("hash_table", layer, page)
            if self.pin_model_weights_in_hbm:
                self.stats.setdefault('pinned_hash_table_read_bytes',0)
                self.stats['pinned_hash_table_read_bytes'] += logical_bytes
            else:
                cursor = self._fetch(stack, key, page_size, cursor)
            cursor = self._consume_phase(cursor, 0.0, "hash_table",
                                         read_bytes=logical_bytes)
            self.stats["logical_hash_table_read_bytes"] += logical_bytes
        return cursor

    def _update_partial_state(
        self, req_id: int, layer: int, kind: str, *, ratio: int,
        head_dim: int, overlap: bool, start: int, count: int,
        is_prefill: bool, cursor: float, pool_budget_s: float,
    ) -> float:
        """Persist only the live partial slots; pool only completed groups.

        HBF capacity reservation is the maximum state, but this near-cache
        object holds only currently live rows. Media writes arise separately
        when the finite cache evicts a dirty live object.
        """
        copies = 2 if overlap else 1
        slot_bytes = 2 * copies * head_dim * 4  # KV plus score, FP32
        completed_before = start // ratio
        completed_after = (start + count) // ratio
        completed = completed_after - completed_before
        before_live = (ratio if overlap and completed_before else 0) + start % ratio
        after_live = (ratio if overlap and completed_after else 0) + (start + count) % ratio
        stack = self._state_stack(req_id, layer)
        key = (kind, req_id, layer)
        if self.partial_state_live_slots.get(key, 0) != before_live:
            raise ConfigurationError(f"non-causal {kind} partial state for request {req_id} layer {layer}")
        if before_live:
            cursor = self._fetch(stack, key, before_live * slot_bytes, cursor)
        if after_live:
            target_bytes = after_live * slot_bytes
            if not before_live:
                cursor = self._fetch(stack, key, target_bytes, cursor, zero_fill=True)
            elif self.caches[stack].entries[key].bytes != target_bytes:
                evicted = self.caches[stack].insert(key, target_bytes, dirty=True)
                self._record_near_occupancy(stack)
                cursor = self._writeback(stack, evicted, cursor)
            self.caches[stack].touch(key, dirty=True)
            self.partial_state_live_slots[key] = after_live
            self.sparse_initialized.add(key)
            self._remember(req_id, stack, key)
        else:
            self.caches[stack].remove(key)  # completed nonoverlap group has no live tail
            self.partial_state_live_slots.pop(key, None)
            self.sparse_initialized.discard(key)
        pool_read = completed * copies * ratio * slot_bytes
        if is_prefill:
            # Vectorized prompt projections materialize every new KV/score
            # slot on chip; only the final tail/overlap copy remains live for
            # a future step. This is logical bus work, not an HBF writeback.
            written = count * slot_bytes + (ratio * slot_bytes if overlap and completed else 0)
        else:
            written = count * slot_bytes + (completed * ratio * slot_bytes if overlap else 0)
        self.stats["logical_compressor_state_read_bytes"] += pool_read
        self.stats["logical_compressor_state_write_bytes"] += written
        return self._consume_phase(
            cursor, pool_budget_s, kind, read_bytes=pool_read, write_bytes=written
        )

    def _touch_window(self, req_id: int, layer: int, start: int, count: int,
                      cursor: float, budget_s: float) -> float:
        spec = self.sparse
        stack = self._state_stack(req_id, layer)
        key = ("window_kv", req_id, layer)
        before = self.window_valid.get(key, 0)
        expected_before = min(start, spec.window_size)
        if before != expected_before:
            raise ConfigurationError(f"non-causal sparse window for request {req_id} layer {layer}")
        after = min(spec.window_size, start + count)
        entry_bytes = spec.window_entry_bytes or spec.compressed_dim * 2
        cursor = self._fetch(stack, key, before * entry_bytes if before else after * entry_bytes,
                             cursor, zero_fill=not before)
        cache = self.caches[stack]
        target_bytes = after * entry_bytes
        if cache.entries[key].bytes < target_bytes:
            evicted = cache.insert(key, target_bytes, dirty=True)
            self._record_near_occupancy(stack)
            cursor = self._writeback(stack, evicted, cursor)
        self.window_valid[key] = after
        self._remember(req_id, stack, key)
        cache.touch(key, dirty=True)
        # The chunk's new vectors participate only in causal on-chip work;
        # historical HBF fill is just the prior ring state, not the whole chunk.
        logical_read = sum(min(start + offset + 1, spec.window_size)
                           for offset in range(count)) * entry_bytes
        logical_write = count * entry_bytes
        self.stats["logical_window_read_bytes"] += logical_read
        self.stats["logical_window_write_bytes"] += logical_write
        return self._consume_phase(cursor, budget_s, "window_kv",
                                   read_bytes=logical_read, write_bytes=logical_write)

    def _history_tile_entries(self, kind: str, entry_bytes: int) -> int:
        return max(1, self.profile.weight_tile_bytes // entry_bytes)

    def _append_history(self, req_id: int, layer: int, kind: str,
                        old_groups: int, new_groups: int, entry_bytes: int,
                        cursor: float) -> float:
        identity = (kind, req_id, layer)
        if self.history_entries.get(identity, 0) != old_groups or new_groups < old_groups:
            raise ConfigurationError(f"non-causal {kind} append for request {req_id} layer {layer}")
        if new_groups == old_groups:
            return cursor
        entries_per_tile = self._history_tile_entries(kind, entry_bytes)
        stack = self._state_stack(req_id, layer)
        for tile in range(old_groups // entries_per_tile,
                          (new_groups - 1) // entries_per_tile + 1):
            key = (kind, req_id, layer, tile)
            before = max(0, min(entries_per_tile, old_groups - tile * entries_per_tile))
            after = max(0, min(entries_per_tile, new_groups - tile * entries_per_tile))
            if after <= before:
                continue
            target_bytes = after * entry_bytes
            cursor = self._fetch(
                stack, key, before * entry_bytes if before else target_bytes,
                cursor, zero_fill=not before,
            )
            cache = self.caches[stack]
            if cache.entries[key].bytes < target_bytes:
                evicted = cache.insert(key, target_bytes, dirty=True)
                self._record_near_occupancy(stack)
                cursor = self._writeback(stack, evicted, cursor)
            cache.touch(key, dirty=True)
            self._remember(req_id, stack, key)
            written = (after - before) * entry_bytes
            cursor = self._consume_phase(cursor, 0.0, kind, write_bytes=written)
            counter = ("logical_indexer_write_bytes" if kind == "indexer_cache"
                       else "logical_compressed_write_bytes")
            self.stats[counter] += written
        self.history_entries[identity] = new_groups
        return cursor

    def _read_indexer(self, req_id: int, layer: int, groups: int,
                      queries: int, cursor: float, score_budget_s: float = 0.0) -> float:
        if not groups:
            return self._consume_phase(cursor, score_budget_s, "indexer_score")
        entry_bytes = self.sparse.indexer_entry_bytes or self.sparse.indexer_dim * 2
        per_tile = self._history_tile_entries("indexer_cache", entry_bytes)
        stack = self._state_stack(req_id, layer)
        total_bytes = groups * entry_bytes
        charged_bytes = 0
        charged_budget_s = 0.0
        for tile in range(math.ceil(groups / per_tile)):
            valid = min(per_tile, groups - tile * per_tile) * entry_bytes
            key = ("indexer_cache", req_id, layer, tile)
            if self.history_entries.get(("indexer_cache", req_id, layer), 0) < groups:
                raise ConfigurationError("indexer historical cache is incomplete")
            cursor = self._fetch(stack, key, valid, cursor)
            self._remember(req_id, stack, key)
            # The score matrix is streamed. Repeated query reads use the
            # primary bus but need not refetch the same tile from HBF.
            read_bytes = valid * queries
            charged_bytes += valid
            tile_budget_s = (
                score_budget_s - charged_budget_s if charged_bytes == total_bytes
                else score_budget_s * valid / total_bytes
            )
            cursor = self._consume_phase(cursor, tile_budget_s, "indexer_cache",
                                         read_bytes=read_bytes)
            charged_budget_s += tile_budget_s
            self.stats["logical_indexer_read_bytes"] += read_bytes
        return cursor

    def _selected_compressed(self, req_id: int, layer: int, available_groups: int,
                             queries: int, cursor: float, budget_s: float,
                             *, query_start: int | None = None,
                             ratio: int | None = None,
                             selected_pages_override: int | None = None,
                             remote_entries_override: int | None = None) -> float:
        if not available_groups:
            return self._consume_phase(cursor, budget_s, "compressed_sparse_attention")
        spec = self.sparse
        selected_per_query = (min(spec.indexer_topk, available_groups)
                              if layer in spec.indexer_layers else available_groups)
        selected_total = (
            sparse_range_work(query_start, queries, ratio=ratio,
                              window=spec.window_size, topk=spec.indexer_topk,
                              indexed=layer in spec.indexer_layers).selected_positions
            if query_start is not None and ratio is not None
            else selected_per_query * queries
        )
        entry_bytes = spec.compressed_entry_bytes or spec.compressed_dim * 2
        gpu_read = selected_total * entry_bytes
        entries_per_tile = self._history_tile_entries("compressed_kv", entry_bytes)
        cached_entries = self._cached_compressed_entry_count(
            req_id, layer, available_groups, entry_bytes, entries_per_tile
        )
        cached_entries = min(available_groups, cached_entries)
        unique_selected = min(
            available_groups,
            math.ceil(expected_selected_unique_groups(
                available_groups, queries, topk=spec.indexer_topk,
                indexed=layer in spec.indexer_layers,
                query_start=query_start, ratio=ratio,
            ) - 1e-9),
        )
        remote_entries = math.ceil(unique_selected * (available_groups - cached_entries) / available_groups)
        if remote_entries_override is not None:
            remote_entries = remote_entries_override
        if remote_entries:
            remote_bytes = remote_entries * entry_bytes
            total_pages = math.ceil((available_groups - cached_entries) * entry_bytes
                                    / self.profile.page_bytes)
            selected_pages = min(total_pages, max(math.ceil(remote_bytes / self.profile.page_bytes),
                math.ceil(total_pages * (1 - (1 - min(1.0, self.profile.page_bytes /
                         max(1, (available_groups - cached_entries) * entry_bytes))) ** remote_entries))))
            if selected_pages_override is not None:
                selected_pages = max(
                    math.ceil(remote_bytes / self.profile.page_bytes),
                    min(total_pages, selected_pages_override),
                )
            self.stats["synthetic_selected_unique_pages"] += selected_pages
            page_amplification = selected_pages * self.profile.page_bytes / remote_bytes
            # _append_history places every tile for this request/layer on one
            # owning stack. Random selected reads must use that same stack;
            # spreading them over all eight would invent bandwidth and turn
            # one cold 1 KiB group into eight separate NAND pages.
            stack = self._state_stack(req_id, layer)
            remaining = remote_bytes
            charged_read = 0
            charged_budget_s = 0.0
            # Consume each bounded chunk before another can reuse staging.
            while remaining:
                logical_wave = min(remaining, self.profile.pipeline_chunk_bytes)

                def physical_pages(logical: int) -> int:
                    page = self.profile.page_bytes
                    return max(math.ceil(logical * page_amplification / page),
                               math.ceil(logical / page)) * page

                physical = physical_pages(logical_wave)
                if physical > self.profile.staging_buffer_bytes_per_slot:
                    # The logical pipeline chunk fit, but random-page
                    # amplification did not. Only this failing path changes:
                    # split by the actual physical slot, not by logical bytes.
                    low, high, fitting = 1, logical_wave - 1, 0
                    while low <= high:
                        middle = (low + high) // 2
                        if physical_pages(middle) <= self.profile.staging_buffer_bytes_per_slot:
                            fitting = middle
                            low = middle + 1
                        else:
                            high = middle - 1
                    if not fitting:
                        raise ConfigurationError(
                            "one selected-KV byte cannot fit its amplified physical page"
                        )
                    logical_wave = fitting
                    physical = physical_pages(logical_wave)
                request = (stack, "read", logical_wave, cursor, None, physical)
                if (self.profile.mode == "hbm_ssd"
                        and selected_per_query < available_groups):
                    request = (*request, "scatter_pages")
                transfer = self.fabric.transfer_many([request], aggregate=True)[0]
                self._record_reservations(transfer.reservations, "compressed_kv")
                self.stats["physical_page_read_bytes"] += transfer.physical_media_bytes
                self.stats["h2f_read_bytes"] += transfer.logical_bytes
                cursor = transfer.completion_s
                remaining -= logical_wave
                final_wave = remaining == 0
                bus_share = (gpu_read - charged_read if final_wave
                             else round(gpu_read * logical_wave / remote_bytes))
                budget_share_s = (budget_s - charged_budget_s if final_wave
                                  else budget_s * logical_wave / remote_bytes)
                cursor = self._consume_phase(cursor, budget_share_s, "compressed_kv",
                                             read_bytes=bus_share)
                charged_read += bus_share
                charged_budget_s += budget_share_s
        else:
            cursor = self._consume_phase(cursor, budget_s, "compressed_kv", read_bytes=gpu_read)
        self.stats["logical_compressed_read_bytes"] += gpu_read
        return cursor

    def _sparse_mixer(self, req_id: int, layer: int, start: int, count: int,
                      cursor: float, phase_s: dict[str, float],
                      *, is_prefill: bool,
                      score_comm_schedule: dict | None = None) -> float:
        spec = self.sparse
        ratio = spec.compress_ratios[layer]
        old_groups = start // ratio if ratio else 0
        new_groups = (start + count) // ratio if ratio else 0
        if ratio:
            if layer in spec.indexer_layers:
                cursor = self._update_partial_state(
                    req_id, layer, "indexer_compressor_state", ratio=ratio,
                    head_dim=spec.indexer_dim, overlap=True,
                    start=start, count=count, is_prefill=is_prefill,
                    cursor=cursor, pool_budget_s=phase_s["indexer_pool_us"],
                )
                cursor = self._append_history(req_id, layer, "indexer_cache",
                                              old_groups, new_groups, spec.indexer_dim * 2,
                                              cursor)
                for substart, subcount in self._score_subtiles(start, count, ratio, new_groups):
                    self.stats["indexer_score_query_subtiles"] += 1
                    self._step_score_subtile_max = max(
                        getattr(self, "_step_score_subtile_max", 0), subcount
                    )
                    self.stats["indexer_score_subtile_max_tokens"] = max(
                        self.stats["indexer_score_subtile_max_tokens"], subcount
                    )
                    share = subcount / count
                    cursor = self._read_indexer(
                        req_id, layer, new_groups, subcount, cursor,
                        score_budget_s=phase_s["indexer_score_us"] * share,
                    )
                    schedule_key = (layer, req_id, start, count, substart, subcount)
                    comm_s = (score_comm_schedule[schedule_key]
                              if score_comm_schedule is not None
                              else phase_s["indexer_comm_us"] * share)
                    cursor = self._consume_phase(cursor, comm_s, "indexer_tp_reduce")
                    cursor = self._consume_phase(
                        cursor, phase_s["indexer_topk_us"] * share, "indexer_topk"
                    )
            cursor = self._update_partial_state(
                req_id, layer, "compressor_state", ratio=ratio,
                head_dim=spec.compressed_dim,
                overlap=layer in spec.indexer_layers,
                start=start, count=count, is_prefill=is_prefill,
                cursor=cursor, pool_budget_s=phase_s["compressor_pool_us"],
            )
            cursor = self._append_history(req_id, layer, "compressed_kv",
                                          old_groups, new_groups, spec.compressed_dim * 2,
                                          cursor)
        cursor = self._touch_window(req_id, layer, start, count, cursor,
                                    phase_s["mixer_window_us"])
        cursor = self._selected_compressed(
            req_id, layer, new_groups, count, cursor,
            phase_s["mixer_selected_us"], query_start=start, ratio=ratio or None,
        )
        return cursor

    def _before_layer(self, members: list[tuple[Any, int, int]], layer: int,
                      cursor: float, engram_dequant_s: float,
                      engram_s: float, engram_comm_s: float) -> float:
        if engram_dequant_s or engram_s or engram_comm_s:
            raise ConfigurationError("Engram budget needs the CED/Engram memory path")
        return cursor

    def _range_work(self, layer: int, start: int, count: int):
        return sparse_range_work(
            start, count, ratio=self.sparse.compress_ratios[layer],
            window=self.sparse.window_size, topk=self.sparse.indexer_topk,
            indexed=layer in self.sparse.indexer_layers,
        )

    def _indexer_stage_active(self, layer: int,
                              members: list[tuple[Any, int, int]]) -> bool:
        return True

    def _defer_projection_stages(self) -> bool:
        return False

    def _begin_sparse_layer(self, layer: int) -> None:
        pass

    def _after_token_bin(self) -> None:
        pass

    def process_step(
        self, requests: list[Any], start_s: float, baseline_latency_s: float,
        *, lm_head_latency_s: float = 0.0,
        expert_ids_by_layer: dict[int, tuple[int, ...]] | None = None,
        layer_phase_budget_us: list[dict[str, Any]] | None = None,
        step_overhead_budget_us: float | None = None,
        score_comm_schedule: dict | None = None,
    ) -> dict[str, Any]:
        if not requests:
            return {"exposed_stall_s": 0.0}
        keys = (
            "mixer_pre_us", "compressor_projection_us", "compressor_pool_us",
            "indexer_projection_us", "indexer_pool_us", "indexer_score_us",
            "indexer_comm_us", "indexer_topk_us", "mixer_window_us", "mixer_selected_us",
            "mixer_post_us", "mixer_comm_us", "ffn_router_us", "ffn_expert_us",
            "ffn_shared_us", "ffn_comm_us",
        )
        if layer_phase_budget_us is None or len(layer_phase_budget_us) != self.model.num_layers:
            raise ConfigurationError("sparse HBF path needs a phase budget for every layer")
        if step_overhead_budget_us is None or step_overhead_budget_us < 0:
            raise ConfigurationError("sparse HBF path needs a nonnegative step overhead budget")
        for layer, budget in enumerate(layer_phase_budget_us):
            if (budget.get("layer") != layer
                    or any(budget.get(key, -1) < 0 for key in keys)
                    or budget.get("engram_us", 0) < 0
                    or budget.get("engram_dequant_us", 0) < 0
                    or budget.get("engram_comm_us", 0) < 0
                    or budget.get("compressor_quant_us", 0) < 0
                    or budget.get("indexer_key_us", 0) < 0
                    or budget.get("candidate_select_us", 0) < 0
                    or budget.get("candidate_mask_us", 0) < 0):
                raise ConfigurationError(f"invalid sparse phase budget at layer {layer}")
        allocated_s = (
            sum(sum(budget[key] for key in keys)
                + budget.get("engram_dequant_us", 0.0)
                + budget.get("engram_us", 0.0) + budget.get("engram_comm_us", 0.0)
                + budget.get("compressor_quant_us", 0.0)
                + budget.get("indexer_key_us", 0.0)
                + budget.get("candidate_select_us", 0.0)
                + budget.get("candidate_mask_us", 0.0)
                for budget in layer_phase_budget_us)
            + step_overhead_budget_us
        ) * 1e-6 + lm_head_latency_s
        if not math.isclose(allocated_s, baseline_latency_s, rel_tol=1e-8, abs_tol=1e-9):
            raise ConfigurationError("sparse phase budgets do not conserve baseline latency")
        total_tokens = sum(int(req.step_tokens) for req in requests)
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
                raise ConfigurationError(f"invalid W4A16 token-bin dequant schedule at layer {layer}")
        samples_by_bin = [any(not req.is_prefill or position + count >= req.context_len
                              for req, count, position in members) for members, _ in bins]
        head_budget = lm_head_latency_s if any(samples_by_bin) else 0.0
        head_per_bin = head_budget / sum(samples_by_bin) if head_budget else 0.0
        kinds = {"prefill" if req.is_prefill else "decode" for req in requests}
        self._step_phase = next(iter(kinds)) if len(kinds) == 1 else "mixed"
        self._reset_step_resources()
        before_read = self.stats["physical_page_read_bytes"]
        before_write = self.stats["physical_page_write_bytes"]
        self.stats["steps"] += 1
        self.stats["internal_token_tiles"] += len(bins)
        subtiles_before = self.stats["indexer_score_query_subtiles"]
        fragments_before = self.stats["w4a16_dequant_fragment_consumptions"]
        self._step_score_subtile_max = 0
        observed_experts: dict[int, set[int]] = defaultdict(set)
        cursor = start_s
        for bin_index, ((members, token_count), samples) in enumerate(
            zip(bins, samples_by_bin)
        ):
            fraction = token_count / total_tokens
            cursor = self._shrink_for_tile(token_count, cursor)
            cursor, embedding_bytes = self._transfer_embedding_batch(members, cursor)
            cursor = self._consume_phase(cursor, 0.0, "token_embedding",
                                         read_bytes=embedding_bytes)
            for layer in range(self.model.num_layers):
                budget = layer_phase_budget_us[layer]
                self._begin_sparse_layer(layer)
                cursor = self._shrink_for_tile(token_count, cursor)
                cursor = self._before_layer(
                    members, layer, cursor,
                    budget.get("engram_dequant_us", 0.0) * fraction * 1e-6,
                    budget.get("engram_us", 0.0) * fraction * 1e-6,
                    budget.get("engram_comm_us", 0.0) * fraction * 1e-6,
                )
                cursor = self._run_fixed_stage(
                    layer, "mixer_pre", cursor, budget["mixer_pre_us"] * fraction * 1e-6
                )
                if not self._defer_projection_stages():
                    if self._indexer_stage_active(layer, members):
                        cursor = self._run_fixed_stage(
                            layer, "indexer", cursor,
                            budget["indexer_projection_us"] * fraction * 1e-6,
                        )
                    cursor = self._run_fixed_stage(
                        layer, "compressor", cursor,
                        budget["compressor_projection_us"] * fraction * 1e-6
                    )
                cursor = self._run_fixed_stage(layer, "mixer_core", cursor, 0.0)
                for req, count, position in members:
                    work = self._range_work(layer, position, count)
                    dependent_units = {
                        "compressor_pool_us": (work.completed_groups, "completed_groups_total"),
                        "compressor_quant_us": (work.completed_groups, "completed_groups_total"),
                        "indexer_key_us": (work.completed_groups, "completed_groups_total"),
                        "indexer_pool_us": (work.completed_groups, "completed_groups_total"),
                        "indexer_score_us": (work.score_cells, "indexer_score_cells_total"),
                        "indexer_comm_us": (work.score_cells, "indexer_score_cells_total"),
                        "indexer_topk_us": (work.score_cells, "indexer_score_cells_total"),
                        "candidate_select_us": (work.score_cells, "indexer_score_cells_total"),
                        "candidate_mask_us": (work.score_cells, "indexer_score_cells_total"),
                        "mixer_window_us": (work.window_positions, "window_positions_total"),
                        "mixer_selected_us": (work.selected_positions, "selected_positions_total"),
                    }
                    phase_s = {}
                    for key, (units, total_key) in dependent_units.items():
                        total = budget.get(total_key)
                        share = (units / total if total else count / total_tokens)
                        phase_s[key] = budget.get(key, 0.0) * share * 1e-6
                    if self._defer_projection_stages():
                        share = count / total_tokens
                        phase_s["compressor_projection_us"] = (
                            budget["compressor_projection_us"] * share * 1e-6
                        )
                        phase_s["indexer_projection_us"] = (
                            budget["indexer_projection_us"] * share * 1e-6
                        )
                    cursor = self._sparse_mixer(
                        req.id, layer, position, count, cursor, phase_s,
                        is_prefill=req.is_prefill,
                        score_comm_schedule=score_comm_schedule,
                    )
                cursor = self._run_fixed_stage(
                    layer, "mixer_post", cursor, budget["mixer_post_us"] * fraction * 1e-6
                )
                cursor = self._consume_phase(
                    cursor, budget["mixer_comm_us"] * fraction * 1e-6,
                    "tp_communication",
                )
                cursor = self._run_fixed_stage(
                    layer, "router", cursor, budget["ffn_router_us"] * fraction * 1e-6
                )
                cursor = self._lookup_hash_table(members, layer, cursor)
                if layer >= self.router.routing_config.hash_router_layers:
                    active = self.router.synthetic_union(
                        [(req.id, position, count) for req, count, position in members], layer
                    )
                else:
                    histogram: dict[int, int] = {}
                    for req, count, position in members:
                        routed = self.router.synthetic_histogram_for_range(req, position, count, layer)
                        for expert, routes in routed.items():
                            histogram[expert] = histogram.get(expert, 0) + routes
                    active = sorted(histogram)
                observed_experts[layer].update(active)
                self.stats["active_expert_union_sum"] += len(active)
                dequant_schedule = budget.get("ffn_expert_dequant_us_by_bin", ())
                if dequant_schedule:
                    if len(active) != budget["ffn_expert_dequant_active_by_bin"][bin_index]:
                        raise ConfigurationError("backend/memory W4A16 token-bin expert union differs")
                    dequant_us = dequant_schedule[bin_index]
                    dequant_total_us = dequant_totals_us[layer]
                    self.stats["w4a16_dequant_fragment_consumptions"] += (
                        budget["ffn_expert_dequant_fragments_by_bin"][bin_index]
                    )
                    expert_budget_s = (
                        (budget["ffn_expert_us"] - dequant_total_us) * fraction
                        + dequant_us
                    ) * 1e-6
                else:
                    expert_budget_s = budget["ffn_expert_us"] * fraction * 1e-6
                cursor = self._run_experts(
                    layer, active, cursor, expert_budget_s
                )
                cursor = self._run_fixed_stage(
                    layer, "shared_ffn", cursor, budget["ffn_shared_us"] * fraction * 1e-6
                )
                cursor = self._consume_phase(
                    cursor, budget["ffn_comm_us"] * fraction * 1e-6,
                    "tp_communication",
                )
            if samples:
                total_output = sum(size for _, _, size in self.output_tiles)
                consumed = 0
                charged_s = 0.0
                units = []
                for offset in range(0, len(self.output_tiles), self.profile.stacks):
                    wave = self.output_tiles[offset:offset + self.profile.stacks]
                    amount = sum(size for _, _, size in wave)
                    consumed += amount
                    wave_budget_s = (head_per_bin - charged_s if consumed == total_output
                                     else head_per_bin * amount / total_output)
                    units.append((wave, "weights", (wave_budget_s, "weights", amount)))
                    charged_s += wave_budget_s
                cursor = self._run_wave_units(units, cursor)
                if not total_output:
                    cursor = self._consume_phase(cursor, head_per_bin, "lm_head")
            self._after_token_bin()
        cursor = self._consume_phase(cursor, step_overhead_budget_us * 1e-6,
                                     "step_overhead")
        if expert_ids_by_layer is not None:
            for layer, ids in expert_ids_by_layer.items():
                if observed_experts[layer] != set(ids):
                    raise ConfigurationError(f"sparse layer {layer} backend/memory expert union differs")
        result = self._finish_step(cursor, start_s, baseline_latency_s, head_budget,
                                   len(bins), before_read, before_write)
        result["moe_expert_union_per_layer"] = {
            str(layer): len(ids) for layer, ids in observed_experts.items()
        }
        result["sparse_access_status"] = (
            f"analytical_{self.sparse.selection_policy}_no_cross_step_selection_cache"
        )
        max_context = max(int(req.num_computed_tokens) + int(req.step_tokens)
                          for req in requests)
        score_columns = max_context // min(
            self.sparse.compress_ratios[layer]
            for layer in self.sparse.indexer_layers
        ) if self.sparse.indexer_layers else 0
        score_bytes_per_query = self._score_bytes_per_query(score_columns)
        score_capacity = self._extra_workspace_bytes_per_stack * self.profile.stacks
        result["indexer_score_workspace_reserved_bytes_per_stack"] = (
            self._extra_workspace_bytes_per_stack
        )
        result["indexer_score_query_subtile_tokens_max"] = max(
            1, score_capacity // max(1, score_bytes_per_query)
        )
        result["indexer_score_subtiles_executed"] = (
            self.stats["indexer_score_query_subtiles"] - subtiles_before
        )
        result["indexer_score_subtile_max_tokens_observed"] = self._step_score_subtile_max
        result["w4a16_dequant_fragment_consumptions"] = (
            self.stats["w4a16_dequant_fragment_consumptions"] - fragments_before
        )
        return result

    def residency_ledger(self, rank_id: int) -> dict[str, Any]:
        ledger = super().residency_ledger(rank_id)
        spec = self.sparse
        element_bytes = dtype_bytes(self.model.kv_cache_dtype)
        window_entry = spec.window_entry_bytes or spec.compressed_dim * element_bytes
        main_entry = spec.compressed_entry_bytes or spec.compressed_dim * element_bytes
        index_entry = spec.indexer_entry_bytes or spec.indexer_dim * element_bytes
        cache_tier = ("hbm_cache" if self.profile.mode in {"h3_hbm_hbf", "hbm_ssd"}
                      else "controller_sram")
        kv_sources = set(spec.actual_kv_source_layers)
        index_sources = set(spec.actual_index_cache_source_layers)
        for layer, ratio in enumerate(spec.compress_ratios):
            ledger["rows"].append({
                "rank_id": rank_id, "tp_rank": self.tp_rank,
                "tensor_class": "local_window_kv", "layer": layer,
                "rank_bytes_per_request_max": spec.window_size * window_entry,
                "backing_tier": self.backing_tier, "cache_tier": cache_tier,
                "live_interval": "request_arrival_to_completion_bounded_window",
                "source_id": "sparse-model-structure", "evidence_grade": "B",
            })
            if layer in kv_sources:
                ledger["rows"].append({
                    "rank_id": rank_id, "tp_rank": self.tp_rank,
                    "tensor_class": "compressed_kv", "layer": layer,
                    "one_entry_per_tokens": ratio,
                    "rank_bytes_per_completed_entry": main_entry,
                    "backing_tier": self.backing_tier, "cache_tier": cache_tier,
                    "live_interval": "grows_with_completed_groups",
                    "source_id": "sparse-model-structure", "evidence_grade": "B",
                })
            if layer in index_sources:
                ledger["rows"].append({
                    "rank_id": rank_id, "tp_rank": self.tp_rank,
                    "tensor_class": "indexer_cache", "layer": layer,
                    "one_entry_per_tokens": ratio,
                    "rank_bytes_per_completed_entry": index_entry,
                    "backing_tier": self.backing_tier, "cache_tier": cache_tier,
                    "live_interval": "grows_with_completed_groups",
                    "source_id": "sparse-model-structure", "evidence_grade": "B",
                })
            state_bytes = spec.compressor_state_bytes([layer])
            if state_bytes:
                ledger["rows"].append({
                    "rank_id": rank_id, "tp_rank": self.tp_rank,
                    "tensor_class": "compressor_partial_state", "layer": layer,
                    "rank_bytes_per_request_max": state_bytes,
                    "backing_tier": self.backing_tier, "cache_tier": cache_tier,
                    "live_interval": "request_arrival_to_completion_partial_group",
                    "source_id": "sparse-model-structure", "evidence_grade": "B",
                })
        ledger["rows"].append({
            "rank_id": rank_id, "tp_rank": self.tp_rank,
            "tensor_class": "bounded_index_score_workspace",
            "rank_reserved_bytes_per_stack": self._extra_workspace_bytes_per_stack,
            "stack_count": self.profile.stacks,
            "cache_tier": ("hbm_workspace" if cache_tier == "hbm_cache"
                           else "controller_sram"),
            "source_id": "bounded-score-research", "evidence_grade": "D",
        })
        selection_bytes = getattr(self, "selection_workspace_bytes_per_token", 0)
        if selection_bytes:
            ledger["rows"].append({
                "rank_id": rank_id, "tp_rank": self.tp_rank,
                "tensor_class": "candidate_topk_id_workspace",
                "rank_reserved_bytes_per_token": selection_bytes,
                "cache_tier": "hbm_workspace" if cache_tier == "hbm_cache" else "controller_sram",
                "source_id": "compact-selection-research", "evidence_grade": "D",
            })
        return ledger

    def restore_prefix(self, req, key, tokens: int, *, keys=(),
                       ready_s: float = 0.0) -> tuple[float, list[dict]]:
        cursor, events = super().restore_prefix(
            req, key, tokens, keys=keys, ready_s=ready_s,
        )
        spec = self.sparse
        kv_sources = set(spec.actual_kv_source_layers)
        index_sources = set(spec.actual_index_cache_source_layers)

        def check_history(kind: str, layer: int, ratio: int, owner: int) -> None:
            covered = 0
            for block_key in keys:
                delta = self.prefix_history_delta.get((block_key, kind, layer))
                if delta is None:
                    continue
                source_stack, first, through = delta
                if source_stack != owner or first != covered or through <= first:
                    raise ConfigurationError("sparse prefix history moved or has a missing delta")
                covered = through
            if covered != tokens // ratio:
                raise ConfigurationError("sparse prefix history is not fully backed")

        for layer, ratio in enumerate(spec.compress_ratios):
            stack = self._state_stack(req.id, layer)
            window = ("window_kv", req.id, layer)
            self.window_valid[window] = min(tokens, spec.window_size)
            self._remember(req.id, stack, window)
            if self.window_valid[window]:
                location = self.prefix_snapshot_piece_locations.get(
                    (key, "window_kv", layer)
                )
                if location is None or location[0] != stack:
                    raise ConfigurationError("sparse window lacks its original backing stack")
                self.prefix_restored_state_keys.add(window)
                self.prefix_restore_origin[window] = (key, stack)
            if ratio and layer in kv_sources:
                check_history("compressed_kv", layer, ratio, stack)
                self.history_entries[("compressed_kv", req.id, layer)] = tokens // ratio
            if ratio and layer in index_sources:
                check_history("indexer_cache", layer, ratio, stack)
                self.history_entries[("indexer_cache", req.id, layer)] = tokens // ratio
            if ratio <= 1 or layer not in kv_sources:
                continue
            for kind, width, overlap in (
                ("compressor_state", spec.compressed_dim,
                 layer in spec.overlap_compressor_layers),
                ("indexer_compressor_state", spec.indexer_dim, True),
            ):
                if kind == "indexer_compressor_state" and layer not in spec.indexer_compressor_layers:
                    continue
                live = (ratio if overlap and tokens // ratio else 0) + tokens % ratio
                if not live:
                    continue
                identity = (kind, req.id, layer)
                location = self.prefix_snapshot_piece_locations.get((key, kind, layer))
                if location is None or location[0] != stack:
                    raise ConfigurationError("sparse partial state lacks its backing stack")
                self.partial_state_live_slots[identity] = live
                self.sparse_initialized.add(identity)
                self._remember(req.id, stack, identity)
                self.prefix_restored_state_keys.add(identity)
                self.prefix_restore_origin[identity] = (key, stack)
        return cursor, events

    def release_request(self, request_id: int) -> None:
        super().release_request(request_id)
        for stack, key in self.sparse_keys_by_request.pop(request_id, set()):
            self.caches[stack].remove(key)
            self.window_valid.pop(key, None)
            self.sparse_initialized.discard(key)
            self.partial_state_live_slots.pop(key, None)
        for identity in list(self.history_entries):
            if identity[1] == request_id:
                del self.history_entries[identity]
