"""Bounded GPU selection state for source-owned compressed attention.

Descriptors are compact simulator representations of resident int32 top-k
group IDs and candidate block IDs. No checkpoint scores are available, so a
stable affine permutation supplies synthetic identities without constructing
the source's full boolean candidate mask. The owning memory path reserves and
charges the represented GPU arrays separately from this Python descriptor.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from TokenSim.operator_data.sparse_work import sparse_range_work


MASK = (1 << 64) - 1


def _mix64(value: int) -> int:
    value = (value + 0x9E3779B97F4A7C15) & MASK
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & MASK
    return value ^ (value >> 31)


def _permutation(index: int, size: int, seed: int) -> int:
    if size <= 1:
        return 0
    start = _mix64(seed) % size
    step = 1 + _mix64(seed ^ 0xD1B54A32D192ED03) % (size - 1)
    while math.gcd(step, size) != 1:
        step += 1
        if step >= size:
            step = 1
    return (start + index * step) % size


@dataclass(frozen=True)
class CandidateBlocks:
    request_id: int
    start: int
    count: int
    ratio: int
    block_size: int
    max_blocks: int
    source_layer: int

    def _geometry(self, position: int) -> tuple[int, int, int]:
        if not self.start <= position < self.start + self.count:
            raise ValueError("candidate query is outside its published token tile")
        groups = (position + 1) // self.ratio
        blocks = math.ceil(groups / self.block_size)
        return groups, blocks, min(self.max_blocks, blocks)

    def block_at(self, position: int, ordinal: int) -> int:
        _, blocks, kept = self._geometry(position)
        if ordinal < 0 or ordinal >= kept:
            raise IndexError("candidate block ordinal is outside the compact mask")
        if ordinal == 0:
            return blocks - 1  # official source pins the newest reachable block
        seed = _mix64(self.request_id ^ (position << 16) ^ self.source_layer)
        return _permutation(ordinal - 1, blocks - 1, seed)

    def blocks_for(self, position: int) -> tuple[int, ...]:
        _, _, kept = self._geometry(position)
        return tuple(self.block_at(position, ordinal) for ordinal in range(kept))

    def candidate_groups(self, position: int) -> int:
        groups, blocks, kept = self._geometry(position)
        if not kept:
            return 0
        latest_width = groups - (blocks - 1) * self.block_size
        return latest_width + (kept - 1) * self.block_size

    def block_id_bytes(self, start: int | None = None,
                       count: int | None = None) -> int:
        # int32 IDs are published for every query, with causal growth.
        start = self.start if start is None else start
        count = self.count if count is None else count
        return sum(self._geometry(position)[2] * 4
                   for position in range(start, start + count))


@dataclass(frozen=True)
class PublishedTopK:
    request_id: int
    start: int
    count: int
    ratio: int
    source_layer: int
    selection_layer: int
    topk: int
    window: int
    candidates: CandidateBlocks | None = None

    def _eligible(self, position: int) -> int:
        if not self.start <= position < self.start + self.count:
            raise ValueError("top-k query is outside its published token tile")
        return (position + 1) // self.ratio

    def _group_at(self, position: int, ordinal: int) -> int:
        groups = self._eligible(position)
        domain = (self.candidates.candidate_groups(position)
                  if self.candidates is not None else groups)
        if ordinal >= min(self.topk, domain):
            raise IndexError("top-k ordinal exceeds causal candidate domain")
        seed = _mix64(self.request_id ^ (position << 16)
                      ^ (self.selection_layer << 32))
        slot = _permutation(ordinal, domain, seed)
        if self.candidates is None:
            return slot
        block_size = self.candidates.block_size
        nblocks = math.ceil(groups / block_size)
        latest_width = groups - (nblocks - 1) * block_size
        if slot < latest_width:
            return (nblocks - 1) * block_size + slot
        slot -= latest_width
        block_ordinal, offset = divmod(slot, block_size)
        return self.candidates.block_at(position, block_ordinal + 1) * block_size + offset

    def groups_for(self, position: int) -> tuple[int, ...]:
        groups = self._eligible(position)
        domain = (self.candidates.candidate_groups(position)
                  if self.candidates is not None else groups)
        return tuple(self._group_at(position, ordinal)
                     for ordinal in range(min(self.topk, domain)))

    def group_id_bytes(self, start: int | None = None,
                       count: int | None = None) -> int:
        start = self.start if start is None else start
        count = self.count if count is None else count
        work = sparse_range_work(
            start, count, ratio=self.ratio,
            window=self.window, topk=self.topk, indexed=True,
        )
        return work.selected_positions * 4

    def selected_pages_for_one_query(self, entry_bytes: int,
                                     page_bytes: int) -> int:
        if self.count != 1:
            raise ValueError("exact selected-page identity needs one query")
        pages = set()
        for group in self.groups_for(self.start):
            first = group * entry_bytes
            pages.update(range(first // page_bytes,
                               (first + entry_bytes - 1) // page_bytes + 1))
        return len(pages)

    def estimated_candidate_pages(self, entry_bytes: int,
                                  page_bytes: int) -> int | None:
        """O(1) per query block-aware occupancy for trace-scale execution.

        The pinned newest block has its own inclusion probability. Actual
        selected IDs remain reproducible via ``groups_for`` for diagnostics;
        full trace traffic uses this explicitly analytical page estimate.
        """
        if self.candidates is None:
            return None
        # No block is removed in this domain: preserve the accepted baseline
        # page estimate instead of changing traffic merely because a mask exists.
        last_groups = (self.start + self.count) // self.ratio
        if last_groups <= self.candidates.max_blocks * self.candidates.block_size:
            return None
        def one(position: int) -> float:
            groups, _, blocks = self.candidates._geometry(position)
            if not blocks:
                return 0.0
            domain = self.candidates.candidate_groups(position)
            selected = min(self.topk, domain)
            latest_width = groups - (
                math.ceil(groups / self.candidates.block_size) - 1
            ) * self.candidates.block_size
            other_width = self.candidates.block_size
            newest = 1.0 - (1.0 - latest_width / domain) ** selected
            other = 1.0 - (1.0 - other_width / domain) ** selected
            occupied_blocks = newest + (blocks - 1) * other
            return min(selected, occupied_blocks) * (1.0 + entry_bytes / page_bytes)

        if self.count == 1:
            return math.ceil(one(self.start))
        first = one(self.start)
        last = one(self.start + self.count - 1)
        return math.ceil((first + last) * self.count / 2)
