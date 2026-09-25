"""Source-owned CSA2 cache reuse and Engram HBF accesses for DeepSeek V4.1."""

from __future__ import annotations

from typing import Any

from TokenSim.errors import ConfigurationError
from TokenSim.hardware.engram_access import EngramPageAccess
from TokenSim.hardware.ced_selection import CandidateBlocks, PublishedTopK
from TokenSim.hardware.sparse_moe_memory import SparseMoeMemorySystem
from TokenSim.operator_data.sparse_work import SparseRangeWork, sparse_range_work


class CEDEngramMemorySystem(SparseMoeMemorySystem):
    def __init__(self, profile, model, device, *, tensor_parallel_size: int,
                 tp_rank: int) -> None:
        sparse = model.sparse_attention
        if (sparse is None or model.engram is None or sparse.encoder_layers < 1
                or not sparse.kv_source_layers):
            raise ConfigurationError("CED Engram path needs source-owned sparse attention and Engram")
        super().__init__(
            profile, model, device, tensor_parallel_size=tensor_parallel_size,
            tp_rank=tp_rank, _allow_source_owned=True,
        )
        self.engram_access = EngramPageAccess(
            self, model.engram, tp_size=tensor_parallel_size,
            tp_rank=tp_rank, vocab_size=model.vocab_size, seed=0,
        )
        self.kv_sources = tuple(sorted(sparse.kv_source_layers))
        self.index_sources = set(sparse.indexer_layers)
        self.engram_output_bytes_per_token = model.engram.allreduce_bf16_bytes_per_token_per_layer()
        self.selection_workspace_bytes_per_token = (
            sparse.indexer_topk + sparse.candidate_topk_blocks
        ) * 4
        self.activation_workspace_bytes_per_token += (
            self.engram_output_bytes_per_token + self.selection_workspace_bytes_per_token
        )
        self._candidate_by_request: dict[int, CandidateBlocks] = {}
        self._topk_by_request: dict[int, PublishedTopK] = {}
        self._staged_projection_groups: set[tuple[int, str]] = set()
        self.stats.update({"ced_index_source_steps": 0,
                           "ced_compression_source_steps": 0,
                           "engram_output_workspace_reserved_bytes_per_token":
                           self.engram_output_bytes_per_token,
                           "ced_selection_workspace_reserved_bytes_per_token":
                           self.selection_workspace_bytes_per_token,
                           "logical_candidate_block_read_bytes": 0,
                           "logical_candidate_block_write_bytes": 0,
                           "logical_topk_id_read_bytes": 0,
                           "logical_topk_id_write_bytes": 0})

    def _score_bytes_per_query(self, groups: int) -> int:
        return groups * 3 + self.sparse.indexer_topk * (2 + 4)

    def _after_token_bin(self) -> None:
        self._candidate_by_request.clear()
        self._topk_by_request.clear()

    def process_step(self, *args, **kwargs):
        try:
            result = super().process_step(*args, **kwargs)
            result["ced_selection_representation"] = (
                "bounded_int32_topk_and_candidate_block_ids_synthetic_affine"
            )
            result["ced_selection_workspace_reserved_bytes_per_token"] = (
                self.selection_workspace_bytes_per_token
            )
            result["sparse_access_status"] = (
                "analytical_ced_compact_candidate_topk_stream_bypass"
            )
            return result
        finally:
            self._after_token_bin()

    def release_request(self, request_id: int) -> None:
        self._candidate_by_request.pop(request_id, None)
        self._topk_by_request.pop(request_id, None)
        super().release_request(request_id)

    def _before_layer(self, members: list[tuple[Any, int, int]], layer: int,
                      cursor: float, engram_dequant_s: float,
                      engram_s: float, engram_comm_s: float) -> float:
        if layer not in self.engram_access.rows_by_layer:
            if engram_dequant_s or engram_s or engram_comm_s:
                raise ConfigurationError(f"Engram budget on non-Engram layer {layer}")
            return cursor
        # Paired row weight/scale pages feed local BF16 dequantization;
        # the gathered vectors are reduced before WKV projection and gating.
        cursor = self.engram_access.process_members(members, layer, cursor,
                                                    engram_dequant_s)
        output_bytes = sum(count for _, count, _ in members) * self.engram_output_bytes_per_token
        cursor = self._consume_phase(
            cursor, engram_comm_s, "engram_tp_allreduce",
            read_bytes=output_bytes, write_bytes=output_bytes,
        )
        return self._run_fixed_stage(layer, "engram", cursor, engram_s)

    def _indexer_stage_active(self, layer: int,
                              members: list[tuple[Any, int, int]]) -> bool:
        if layer not in self.index_sources:
            return False
        ratio = self.sparse.compress_ratios[layer]
        return any((start + count) // ratio > 0 for _, count, start in members)

    def _defer_projection_stages(self) -> bool:
        return True

    def _begin_sparse_layer(self, layer: int) -> None:
        self._staged_projection_groups.clear()

    def _run_fixed_stage(self, layer: int, stage: str,
                         cursor: float, budget_s: float) -> float:
        if stage in {"compressor", "indexer_key", "indexer"}:
            identity = (layer, stage)
            if identity in self._staged_projection_groups:
                # The tile's batched GEMM reuses one fetched weight wave;
                # its remaining request-shaped compute budget is still paid.
                return self._consume_phase(cursor, budget_s, stage)
            self._staged_projection_groups.add(identity)
        return super()._run_fixed_stage(layer, stage, cursor, budget_s)

    def _source_for(self, layer: int) -> int:
        sources = [source for source in self.kv_sources if source <= layer]
        if not sources:
            raise ConfigurationError(f"CED layer {layer} has no preceding KV source")
        return sources[-1]

    def _range_work(self, layer: int, start: int, count: int) -> SparseRangeWork:
        ratio = self.sparse.compress_ratios[layer]
        work = sparse_range_work(
            start, count, ratio=ratio, window=self.sparse.window_size,
            topk=self.sparse.indexer_topk, indexed=ratio > 0,
        )
        return SparseRangeWork(
            work.window_positions, work.selected_positions,
            work.score_cells if layer in self.index_sources else 0,
            work.completed_groups if layer in self.kv_sources else 0,
        )

    def _single_query_remote_selection(self, req_id: int, source: int,
                                       topk: PublishedTopK) -> tuple[int, int]:
        entry_bytes = self.sparse.compressed_entry_bytes
        per_tile = self._history_tile_entries("compressed_kv", entry_bytes)
        stack = (req_id + source) % self.profile.stacks
        pages = set()
        remote = 0
        for group in topk.groups_for(topk.start):
            tile, offset = divmod(group, per_tile)
            key = ("compressed_kv", req_id, source, tile)
            cached = self.caches[stack].entries.get(key)
            if cached is not None and cached.bytes >= (offset + 1) * entry_bytes:
                continue
            remote += 1
            first = group * entry_bytes
            pages.update(range(first // self.profile.page_bytes,
                               (first + entry_bytes - 1) // self.profile.page_bytes + 1))
        return remote, len(pages)

    def _sparse_mixer(self, req_id: int, layer: int, start: int, count: int,
                      cursor: float, phase_s: dict[str, float], *, is_prefill: bool,
                      score_comm_schedule: dict | None = None) -> float:
        sparse = self.sparse
        ratio = sparse.compress_ratios[layer]
        if ratio == 0:
            return self._touch_window(req_id, layer, start, count, cursor,
                                      phase_s["mixer_window_us"])
        source = self._source_for(layer)
        source_ratio = sparse.compress_ratios[source]
        if ratio != source_ratio:
            raise ConfigurationError("CED consumer compression ratio differs from its source")
        old_groups = start // source_ratio
        new_groups = (start + count) // source_ratio
        if layer in self.kv_sources:
            self.stats["ced_compression_source_steps"] += 1
            cursor = self._run_fixed_stage(
                layer, "compressor", cursor, phase_s["compressor_projection_us"]
            )
            if source_ratio > 1:
                cursor = self._update_partial_state(
                    req_id, layer, "compressor_state", ratio=source_ratio,
                    head_dim=sparse.compressed_dim, overlap=False,
                    start=start, count=count, is_prefill=is_prefill,
                    cursor=cursor, pool_budget_s=phase_s["compressor_pool_us"],
                )
            else:
                cursor = self._consume_phase(
                    cursor, phase_s["compressor_pool_us"], "compressor_norm"
                )
            if new_groups > old_groups:
                cursor = self._run_fixed_stage(
                    layer, "indexer_key", cursor, phase_s["indexer_key_us"]
                )
            cursor = self._append_history(
                req_id, layer, "indexer_cache", old_groups, new_groups,
                sparse.indexer_entry_bytes, cursor,
            )
        if layer in self.index_sources:
            self.stats["ced_index_source_steps"] += 1
            candidate = None
            if layer == sparse.candidate_source_layer:
                candidate = CandidateBlocks(
                    req_id, start, count, ratio, sparse.candidate_block_size,
                    sparse.candidate_topk_blocks, layer,
                )
            elif layer > sparse.candidate_source_layer >= 0:
                candidate = self._candidate_by_request.get(req_id)
                if (candidate is None or candidate.start != start
                        or candidate.count != count or candidate.ratio != ratio):
                    raise ConfigurationError("CED candidate mask was not published for this token tile")
            topk = PublishedTopK(
                req_id, start, count, ratio, source, layer,
                sparse.indexer_topk, sparse.window_size, candidate,
            )
            if new_groups:
                cursor = self._run_fixed_stage(
                    layer, "indexer", cursor, phase_s["indexer_projection_us"]
                )
            for substart, subcount in self._score_subtiles(start, count, ratio, new_groups):
                self.stats["indexer_score_query_subtiles"] += 1
                self._step_score_subtile_max = max(self._step_score_subtile_max, subcount)
                self.stats["indexer_score_subtile_max_tokens"] = max(
                    self.stats["indexer_score_subtile_max_tokens"], subcount,
                )
                share = subcount / count
                cursor = self._read_indexer(
                    req_id, source, new_groups, subcount, cursor,
                    score_budget_s=phase_s["indexer_score_us"] * share,
                )
                schedule_key = (layer, req_id, start, count, substart, subcount)
                comm_s = (score_comm_schedule[schedule_key]
                          if score_comm_schedule is not None
                          else phase_s["indexer_comm_us"] * share)
                cursor = self._consume_phase(cursor, comm_s, "indexer_tp_reduce")
                if layer == sparse.candidate_source_layer:
                    block_bytes = candidate.block_id_bytes(substart, subcount)
                    cursor = self._consume_phase(
                        cursor, phase_s["candidate_select_us"] * share,
                        "ced_candidate_block_ids", write_bytes=block_bytes,
                    )
                    self.stats["logical_candidate_block_write_bytes"] += block_bytes
                elif candidate is not None:
                    block_bytes = candidate.block_id_bytes(substart, subcount)
                    cursor = self._consume_phase(
                        cursor, phase_s["candidate_mask_us"] * share,
                        "ced_candidate_block_ids", read_bytes=block_bytes,
                    )
                    self.stats["logical_candidate_block_read_bytes"] += block_bytes
                cursor = self._consume_phase(
                    cursor, phase_s["indexer_topk_us"] * share, "indexer_topk",
                )
                id_bytes = topk.group_id_bytes(substart, subcount)
                cursor = self._consume_phase(
                    cursor, 0.0, "ced_topk_ids", write_bytes=id_bytes,
                )
                self.stats["logical_topk_id_write_bytes"] += id_bytes
            if layer == sparse.candidate_source_layer:
                self._candidate_by_request[req_id] = candidate
            self._topk_by_request[req_id] = topk
        if layer in self.kv_sources:
            cursor = self._consume_phase(
                cursor, phase_s["compressor_quant_us"], "compressor_fp4_pack"
            )
            cursor = self._append_history(
                req_id, layer, "compressed_kv", old_groups, new_groups,
                sparse.compressed_entry_bytes, cursor,
            )
        cursor = self._touch_window(req_id, layer, start, count, cursor,
                                    phase_s["mixer_window_us"])
        topk = self._topk_by_request.get(req_id)
        if (topk is None or topk.source_layer != source
                or topk.start != start or topk.count != count):
            raise ConfigurationError("CED consumer lacks published top-k for this token tile")
        id_bytes = topk.group_id_bytes()
        cursor = self._consume_phase(cursor, 0.0, "ced_topk_ids",
                                     read_bytes=id_bytes)
        self.stats["logical_topk_id_read_bytes"] += id_bytes
        selected_pages = topk.estimated_candidate_pages(
            sparse.compressed_entry_bytes, self.profile.page_bytes
        )
        cursor = self._selected_compressed(
            req_id, source, new_groups, count, cursor,
            phase_s["mixer_selected_us"], query_start=start, ratio=ratio,
            selected_pages_override=selected_pages,
        )
        return cursor
