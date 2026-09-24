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


def expected_selected_unique_groups(
    available_groups: int, queries: int, *, topk: int, indexed: bool,
    query_start: int | None = None, ratio: int | None = None,
) -> float:
    """Expected union of per-query uniform subsets, sampled without replacement.

    Full attention visits every available group. For causal indexed ranges,
    groups become eligible at their compression boundary. Reverse cohorts
    accumulate each group's survival probability in O(new groups), rather
    than treating the selected positions as independent draws with replacement.
    """
    if available_groups <= 0 or queries <= 0:
        return 0.0
    if not indexed:
        return float(available_groups)
    if query_start is None or ratio is None:
        selected = min(topk, available_groups)
        return available_groups * (1.0 - (1.0 - selected / available_groups) ** queries)
    end = query_start + queries
    if ratio <= 0 or query_start < 0 or end // ratio != available_groups:
        raise ValueError("inconsistent causal selection range")
    first_group = max(1, (query_start + 1) // ratio)
    survival = 1.0
    expected = 0.0
    for groups in range(available_groups, first_group - 1, -1):
        first_position = max(query_start + 1, groups * ratio)
        last_position = min(end, (groups + 1) * ratio - 1)
        cohort_queries = max(0, last_position - first_position + 1)
        survival *= (1.0 - min(topk, groups) / groups) ** cohort_queries
        expected += 1.0 - survival
    expected += (first_group - 1) * (1.0 - survival)
    return min(float(available_groups), max(0.0, expected))
