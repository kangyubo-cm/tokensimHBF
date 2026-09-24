"""Source-owned CSA2 cache reuse and Engram HBF accesses for DeepSeek V4.1."""

from __future__ import annotations

from typing import Any

from TokenSim.errors import ConfigurationError
from TokenSim.hardware.engram_access import EngramPageAccess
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
        self.stats.update({"ced_index_source_steps": 0,
                           "ced_compression_source_steps": 0})

    def _before_layer(self, members: list[tuple[Any, int, int]], layer: int,
                      cursor: float, engram_s: float, engram_comm_s: float) -> float:
        if layer not in self.engram_access.rows_by_layer:
            if engram_s or engram_comm_s:
                raise ConfigurationError(f"Engram budget on non-Engram layer {layer}")
            return cursor
        # The row-sharded table and its projection weights are distinct:
        # random weight/scale pages enter HBF staging, then per-rank compute
        # and the model's BF16 TP all-reduce finish before attention.
        cursor = self.engram_access.process_members(members, layer, cursor, 0.0)
        cursor = self._consume_phase(cursor, engram_comm_s, "engram_tp_allreduce")
        return self._run_fixed_stage(layer, "engram", cursor, engram_s)

    def _indexer_stage_active(self, layer: int,
                              members: list[tuple[Any, int, int]]) -> bool:
        if layer not in self.index_sources:
            return False
        ratio = self.sparse.compress_ratios[layer]
        return any((start + count) // ratio > 0 for _, count, start in members)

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
            if source_ratio > 1:
                cursor = self._update_partial_state(
                    req_id, layer, "compressor_state", ratio=source_ratio,
                    head_dim=sparse.compressed_dim, overlap=False,
                    start=start, count=count, is_prefill=is_prefill,
                    cursor=cursor, pool_budget_s=phase_s["compressor_pool_us"],
                )
            cursor = self._append_history(
                req_id, layer, "compressed_kv", old_groups, new_groups,
                sparse.compressed_entry_bytes, cursor,
            )
            cursor = self._append_history(
                req_id, layer, "indexer_cache", old_groups, new_groups,
                sparse.indexer_entry_bytes, cursor,
            )
        if layer in self.index_sources:
            self.stats["ced_index_source_steps"] += 1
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
                cursor = self._consume_phase(
                    cursor, phase_s["indexer_topk_us"] * share, "indexer_topk",
                )
        cursor = self._touch_window(req_id, layer, start, count, cursor,
                                    phase_s["mixer_window_us"])
        cursor = self._selected_compressed(
            req_id, source, new_groups, count, cursor,
            phase_s["mixer_selected_us"], query_start=start, ratio=ratio,
        )
        return cursor
