"""Finite near-cache and HBF page access for synthetic Engram n-gram rows.

Weight and scale tensors occupy separate pages, matching the source lookup.
The row stream comes from reproducible pseudo token identities because the
anonymous workload has no real tokenizer IDs or measured n-gram locality.
"""

from __future__ import annotations

from typing import Any

from TokenSim.config.engram import EngramSpec
from TokenSim.errors import WorkspaceInfeasibleError
from TokenSim.moe.engram_hash import SyntheticEngramHash


class EngramPageAccess:
    def __init__(self, memory: Any, spec: EngramSpec, *, tp_size: int,
                 tp_rank: int, vocab_size: int, seed: int = 0) -> None:
        if tp_size < 1 or not 0 <= tp_rank < tp_size:
            raise ValueError("invalid Engram TP coordinates")
        self.memory = memory
        self.spec = spec
        self.tp_size = tp_size
        self.tp_rank = tp_rank
        self.hash = SyntheticEngramHash(spec, vocab_size=vocab_size, seed=seed)
        self.rows_by_layer = dict(zip(spec.layer_indices, spec.rows_per_layer))
        memory.stats.setdefault("logical_engram_weight_read_bytes", 0)
        memory.stats.setdefault("logical_engram_scale_read_bytes", 0)
        memory.stats.setdefault("engram_weight_unique_pages", 0)
        memory.stats.setdefault("engram_scale_unique_pages", 0)
        memory.stats.setdefault("engram_hash_rows_total", 0)
        memory.stats.setdefault("engram_hash_rows_local", 0)

    def _local_rows(self, members: list[tuple[Any, int, int]], layer: int) -> list[int]:
        rows = self.rows_by_layer[layer]
        part_rows = (rows + self.tp_size - 1) // self.tp_size
        start_row = self.tp_rank * part_rows
        end_row = min(rows, start_row + part_rows)
        local_rows = []
        total_hashes = 0
        native = getattr(self.memory, "_cpu_kernels", None)
        native_hash = getattr(native, "engram_local_rows", None) if native is not None else None
        if native_hash is not None:
            max_ngram = max(self.spec.ngram_sizes)
            buckets = self.hash.buckets_by_layer.get(layer)
            for req, count, first in members:
                token_ids = [
                    self.hash.token_id(req, position)
                    for position in range(first - max_ngram + 1, first + count)
                ]
                selected, hashes = native_hash(
                    token_ids, max_ngram - 1, self.spec.ngram_sizes,
                    self.spec.hash_heads, self.hash.seed, layer, buckets,
                    rows, start_row, end_row,
                )
                local_rows.extend(selected)
                total_hashes += hashes
        else:
            for req, count, first in members:
                for selected in self.hash.rows_for_range(req, first, count, layer):
                    total_hashes += len(selected)
                    for row in selected:
                        if start_row <= row < end_row:
                            local_rows.append(row - start_row)
        self.memory.stats["engram_hash_rows_total"] += total_hashes
        self.memory.stats["engram_hash_rows_local"] += len(local_rows)
        self.memory.stats["logical_engram_weight_read_bytes"] += len(local_rows) * self.spec.row_dim
        self.memory.stats["logical_engram_scale_read_bytes"] += (
            len(local_rows) * self.spec.scale_bytes_per_row
        )
        return local_rows

    def _pages(self, rows: list[int], row_bytes: int) -> set[int]:
        page_bytes = self.memory.profile.page_bytes
        pages = set()
        for row in rows:
            start = row * row_bytes
            end = start + row_bytes
            pages.update(range(start // page_bytes, (end - 1) // page_bytes + 1))
        return pages

    def process_members(self, members: list[tuple[Any, int, int]], layer: int,
                        cursor: float, budget_s: float) -> float:
        if layer not in self.rows_by_layer:
            return cursor
        local_rows = self._local_rows(members, layer)
        if not local_rows:
            return self.memory._consume_phase(cursor, budget_s, "engram_lookup")
        profile = self.memory.profile
        # Four pages per row is a conservative bound even if both tensors
        # straddle pages. Weight and scale of a wave fit one finite staging
        # chunk and remain resident until that wave's dequantization finishes.
        rows_per_wave = max(1, min(profile.pipeline_chunk_bytes,
                                   profile.weight_tile_bytes)
                            // (4 * profile.page_bytes))
        seen_weight: set[int] = set()
        seen_scale: set[int] = set()
        charged_s = 0.0
        for offset in range(0, len(local_rows), rows_per_wave):
            rows = local_rows[offset:offset + rows_per_wave]
            pages_by_kind = (
                ("engram_weight", self._pages(rows, self.spec.row_dim)),
                ("engram_scale", self._pages(rows, self.spec.scale_bytes_per_row)),
            )
            for kind, pages in pages_by_kind:
                if kind == "engram_weight":
                    seen_weight.update(pages)
                    logical = len(rows) * self.spec.row_dim
                else:
                    seen_scale.update(pages)
                    logical = len(rows) * self.spec.scale_bytes_per_row
                wave = tuple((page % profile.stacks, (kind, layer, page),
                              profile.page_bytes) for page in sorted(pages))
                cursor = self.memory._fetch_weight_wave(wave, cursor,
                                                        tensor_class=kind)
                cursor = self.memory._consume_phase(cursor, 0.0, kind,
                                                    read_bytes=logical)
            for kind, pages in pages_by_kind:
                if any((kind, layer, page) not in
                       self.memory.caches[page % profile.stacks].entries for page in pages):
                    raise WorkspaceInfeasibleError(
                        "paired Engram weight/scale pages do not fit dequant staging"
                    )
            final = offset + len(rows) == len(local_rows)
            dequant_s = (budget_s - charged_s if final else
                         budget_s * len(rows) / len(local_rows))
            cursor = self.memory._consume_phase(
                cursor, dequant_s, "engram_dequant",
                write_bytes=len(rows) * self.spec.row_dim * 2,
            )
            charged_s += dequant_s
        self.memory.stats["engram_weight_unique_pages"] += len(seen_weight)
        self.memory.stats["engram_scale_unique_pages"] += len(seen_scale)
        return cursor
