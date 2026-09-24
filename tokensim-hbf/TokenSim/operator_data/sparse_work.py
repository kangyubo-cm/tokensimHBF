"""Causal sparse attention counts shared by cost and finite memory paths."""

from __future__ import annotations

from dataclasses import dataclass


def _floor_prefix(tokens: int, ratio: int) -> int:
    groups, remainder = divmod(tokens, ratio)
    return ratio * groups * (groups - 1) // 2 + groups * (remainder + 1)


def _window_prefix(tokens: int, window: int) -> int:
    capped = min(tokens, window)
    return capped * (capped + 1) // 2 + max(0, tokens - capped) * window


@dataclass(frozen=True)
class SparseRangeWork:
    window_positions: int
    selected_positions: int
    score_cells: int
    completed_groups: int


def sparse_range_work(start: int, count: int, *, ratio: int,
                      window: int, topk: int, indexed: bool) -> SparseRangeWork:
    """Source rectangle scores first; attention remains causal after masking."""
    if start < 0 or count < 0 or window < 1 or ratio < 0:
        raise ValueError("invalid sparse token range")
    end = start + count
    window_positions = _window_prefix(end, window) - _window_prefix(start, window)
    if ratio == 0:
        return SparseRangeWork(window_positions, 0, 0, 0)
    completed = end // ratio - start // ratio
    if indexed:
        # The source computes q_len x floor(end/r) BF16 scores and all-reduces
        # that rectangle before masking future groups. The attention kernel
        # subsequently reads only causally selected positions.
        score_cells = count * (end // ratio)
        cap_end = min(end, topk * ratio - 1)
        uncapped = (_floor_prefix(cap_end, ratio) - _floor_prefix(start, ratio)
                    if cap_end > start else 0)
        capped_count = max(0, end - max(start, topk * ratio - 1))
        selected = uncapped + capped_count * topk
    else:
        score_cells = 0
        selected = _floor_prefix(end, ratio) - _floor_prefix(start, ratio)
    return SparseRangeWork(window_positions, selected, score_cells, completed)
