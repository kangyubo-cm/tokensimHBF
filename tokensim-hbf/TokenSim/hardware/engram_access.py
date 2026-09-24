"""Finite near-cache and HBF page access for synthetic Engram n-gram rows.

Weight and scale tensors occupy separate pages, matching the source lookup.
The row stream comes from reproducible pseudo token identities because the
anonymous workload has no real tokenizer IDs or measured n-gram locality.
"""

from __future__ import annotations

import math
from collections import defaultdict, deque
from typing import Any

from TokenSim.config.engram import EngramSpec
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

    def _page_counts(self, members: list[tuple[Any, int, int]], layer: int):
        page_bytes = self.memory.profile.page_bytes
        rows = self.rows_by_layer[layer]
        part_rows = (rows + self.tp_size - 1) // self.tp_size
        start_row = self.tp_rank * part_rows
        end_row = min(rows, start_row + part_rows)
        weight_pages: dict[int, int] = defaultdict(int)
        scale_pages: dict[int, int] = defaultdict(int)
        total_hashes = 0
        local_hashes = 0
        for req, count, first in members:
            for selected in self.hash.rows_for_range(req, first, count, layer):
                total_hashes += len(selected)
                for row in selected:
                    if not start_row <= row < end_row:
                        continue
                    local_hashes += 1
                    local = row - start_row
                    for page_map, row_bytes in (
                        (weight_pages, self.spec.row_dim),
                        (scale_pages, self.spec.scale_bytes_per_row),
                    ):
                        begin = local * row_bytes
                        finish = begin + row_bytes
                        for page in range(begin // page_bytes, (finish - 1) // page_bytes + 1):
                            page_map[page] += min(finish, (page + 1) * page_bytes) - max(begin, page * page_bytes)
        self.memory.stats["engram_hash_rows_total"] += total_hashes
        self.memory.stats["engram_hash_rows_local"] += local_hashes
        self.memory.stats["logical_engram_weight_read_bytes"] += local_hashes * self.spec.row_dim
        self.memory.stats["logical_engram_scale_read_bytes"] += local_hashes * self.spec.scale_bytes_per_row
        return weight_pages, scale_pages

    def _stream_pages(self, layer: int, kind: str, pages: dict[int, int],
                      cursor: float, total_budget_s: float,
                      charged: list[float]) -> float:
        if not pages:
            return cursor
        profile = self.memory.profile
        page_bytes = profile.page_bytes
        pages_per_stack_wave = max(1, profile.pipeline_chunk_bytes // page_bytes)
        queues = [deque() for _ in range(profile.stacks)]
        for page, logical in sorted(pages.items()):
            stack = page % profile.stacks
            queues[stack].append((stack, (kind, layer, page), page_bytes, logical))
        while any(queues):
            wave = []
            logical = 0
            for queue in queues:
                for _ in range(min(pages_per_stack_wave, len(queue))):
                    stack, key, bytes_, row_bytes = queue.popleft()
                    wave.append((stack, key, bytes_))
                    logical += row_bytes
            cursor = self.memory._fetch_weight_wave(tuple(wave), cursor, tensor_class=kind)
            charged[0] += logical
            wave_budget = (total_budget_s - charged[1] if charged[0] == charged[2]
                           else total_budget_s * logical / charged[2])
            cursor = self.memory._consume_phase(cursor, wave_budget, kind,
                                                read_bytes=logical)
            charged[1] += wave_budget
        self.memory.stats[f"{kind}_unique_pages"] += len(pages)
        return cursor

    def process_members(self, members: list[tuple[Any, int, int]], layer: int,
                        cursor: float, budget_s: float) -> float:
        if layer not in self.rows_by_layer:
            return cursor
        weight_pages, scale_pages = self._page_counts(members, layer)
        total_logical = sum(weight_pages.values()) + sum(scale_pages.values())
        if not total_logical:
            return self.memory._consume_phase(cursor, budget_s, "engram_lookup")
        charged = [0.0, 0.0, float(total_logical)]
        cursor = self._stream_pages(layer, "engram_weight", weight_pages,
                                    cursor, budget_s, charged)
        cursor = self._stream_pages(layer, "engram_scale", scale_pages,
                                    cursor, budget_s, charged)
        return cursor
