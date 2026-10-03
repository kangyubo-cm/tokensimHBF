"""Finite block-boundary snapshots for state beyond ordinary full-attention KV.

KVCacheManager remains authoritative for reusable block identities. These
records contain only state its KV blocks cannot restore: recurrent/conv,
sliding windows, compressor tails, Engram n-gram context and newly completed
compressed-history deltas. The simulator stores geometry and charges the
represented bytes; anonymous traces contain no tensor values.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import math
from typing import Hashable

from TokenSim.config.layers import LINEAR, SLIDING
from TokenSim.hardware.device import dtype_bytes


@dataclass(frozen=True)
class PrefixSnapshotLayout:
    tokens: int
    linear_state_bytes: int
    window_bytes: int
    compressor_partial_bytes: int
    compressed_history_delta_bytes: int
    engram_ngram_context_bytes: int
    allocated_bytes: int | None = None

    @property
    def checkpoint_bytes(self) -> int:
        return (self.linear_state_bytes + self.window_bytes
                + self.compressor_partial_bytes
                + self.engram_ngram_context_bytes)

    @property
    def stored_bytes(self) -> int:
        return self.checkpoint_bytes + self.compressed_history_delta_bytes

    @property
    def quota_bytes(self) -> int:
        return self.stored_bytes if self.allocated_bytes is None else self.allocated_bytes


@dataclass(frozen=True)
class PrefixSnapshotPiece:
    """One physically placed piece of a block-boundary checkpoint."""

    kind: str
    layer: int
    stored_bytes: int
    start_group: int | None = None
    end_group: int | None = None


def requires_prefix_snapshot(model, cache_config) -> bool:
    return bool(cache_config.linear_state_bytes or cache_config.sliding_layers_per_rank
                or model.sparse_attention is not None or model.engram is not None)


def snapshot_layout(model, cache_config, tokens: int,
                    previous_tokens: int) -> PrefixSnapshotLayout:
    if tokens < 0 or previous_tokens < 0 or tokens < previous_tokens:
        raise ValueError("prefix boundary must advance causally")
    window = (cache_config.sliding_bytes_per_token
              * min(tokens, cache_config.sliding_window))
    partial = delta = 0
    sparse = model.sparse_attention
    if sparse is not None:
        kv_sources = set(sparse.actual_kv_source_layers)
        overlap = set(sparse.overlap_compressor_layers)
        indexer_compressor = set(sparse.indexer_compressor_layers)
        for layer in cache_config.stage_layers:
            ratio = sparse.compress_ratios[layer]
            if ratio <= 1 or layer not in kv_sources:
                continue
            copies = 2 if layer in overlap else 1
            live = (ratio if layer in overlap and tokens // ratio else 0) + tokens % ratio
            partial += live * 2 * copies * sparse.compressed_dim * dtype_bytes(
                sparse.compressor_state_dtype
            )
            if layer in indexer_compressor:
                partial += live * 2 * 2 * sparse.indexer_dim * dtype_bytes(
                    sparse.compressor_state_dtype
                )
        delta = (
            sparse.compressed_history_bytes(tokens, model.kv_cache_dtype,
                                            cache_config.stage_layers)
            - sparse.compressed_history_bytes(previous_tokens, model.kv_cache_dtype,
                                              cache_config.stage_layers)
        )
    ngram = (3 * 8 * len(model.engram.layer_indices)
             if model.engram is not None else 0)
    return PrefixSnapshotLayout(
        tokens=tokens,
        linear_state_bytes=round(cache_config.linear_state_bytes),
        window_bytes=round(window),
        compressor_partial_bytes=round(partial),
        compressed_history_delta_bytes=round(delta),
        engram_ngram_context_bytes=ngram,
    )


def snapshot_pieces(model, cache_config, tokens: int,
                    previous_tokens: int) -> tuple[PrefixSnapshotPiece, ...]:
    """Partition a snapshot by actual layer and history range, preserving bytes."""
    layout = snapshot_layout(model, cache_config, tokens, previous_tokens)
    pieces: list[PrefixSnapshotPiece] = []
    linear = model.linear_attention
    if linear is not None:
        tp = cache_config.parallel_config.tensor_parallel_size
        _, local_value_heads = linear.local(tp)
        matrix = math.ceil(local_value_heads * linear.head_k_dim
                           * linear.head_v_dim * dtype_bytes(linear.state_dtype))
        conv = math.ceil(linear.conv_channel_count(tp)
                         * max(0, linear.conv_kernel - 1)
                         * dtype_bytes(model.activation_dtype))
        for layer in cache_config.stage_layers:
            if model.layer_mixers[layer] != LINEAR:
                continue
            if matrix:
                pieces.append(PrefixSnapshotPiece("linear_state", layer, matrix))
            if conv:
                pieces.append(PrefixSnapshotPiece("convolution_state", layer, conv))

    sliding_layers = [layer for layer in cache_config.stage_layers
                      if model.layer_mixers[layer] == SLIDING]
    if sliding_layers:
        per_layer_token = cache_config.sliding_bytes_per_token // len(sliding_layers)
        window_bytes = per_layer_token * min(tokens, cache_config.sliding_window)
        pieces.extend(PrefixSnapshotPiece("window_kv", layer, window_bytes)
                      for layer in sliding_layers if window_bytes)

    sparse = model.sparse_attention
    if sparse is not None:
        kv_sources = set(sparse.actual_kv_source_layers)
        index_sources = set(sparse.actual_index_cache_source_layers)
        overlap = set(sparse.overlap_compressor_layers)
        indexer_compressor = set(sparse.indexer_compressor_layers)
        element = dtype_bytes(model.kv_cache_dtype)
        main_entry = sparse.compressed_entry_bytes or sparse.compressed_dim * element
        index_entry = sparse.indexer_entry_bytes or sparse.indexer_dim * element
        state_element = dtype_bytes(sparse.compressor_state_dtype)
        for layer in cache_config.stage_layers:
            ratio = sparse.compress_ratios[layer]
            if not ratio:
                continue
            old_groups, new_groups = previous_tokens // ratio, tokens // ratio
            if layer in kv_sources and new_groups > old_groups:
                pieces.append(PrefixSnapshotPiece(
                    "compressed_kv", layer, (new_groups - old_groups) * main_entry,
                    old_groups, new_groups,
                ))
            if layer in index_sources and new_groups > old_groups:
                pieces.append(PrefixSnapshotPiece(
                    "indexer_cache", layer, (new_groups - old_groups) * index_entry,
                    old_groups, new_groups,
                ))
            if ratio <= 1 or layer not in kv_sources:
                continue
            live = (ratio if layer in overlap and new_groups else 0) + tokens % ratio
            copies = 2 if layer in overlap else 1
            main_partial = live * 2 * copies * sparse.compressed_dim * state_element
            if main_partial:
                pieces.append(PrefixSnapshotPiece(
                    "compressor_state", layer, main_partial,
                ))
            if layer in indexer_compressor:
                index_partial = live * 2 * 2 * sparse.indexer_dim * state_element
                if index_partial:
                    pieces.append(PrefixSnapshotPiece(
                        "indexer_compressor_state", layer, index_partial,
                    ))

    if model.engram is not None:
        pieces.extend(PrefixSnapshotPiece("engram_context", layer, 3 * 8)
                      for layer in model.engram.layer_indices)
    if sum(piece.stored_bytes for piece in pieces) != layout.stored_bytes:
        raise ValueError("prefix snapshot pieces do not conserve checkpoint bytes")
    return tuple(pieces)


class PrefixSnapshotStore:
    def __init__(self, capacity_bytes: int) -> None:
        if capacity_bytes < 0:
            raise ValueError("prefix snapshot capacity cannot be negative")
        self.capacity_bytes = capacity_bytes
        self.used_bytes = 0
        self.entries: OrderedDict[Hashable, PrefixSnapshotLayout] = OrderedDict()
        self.pins: dict[Hashable, int] = {}
        self.evictions = 0

    def has(self, key: Hashable) -> bool:
        return key in self.entries

    def get(self, key: Hashable) -> PrefixSnapshotLayout | None:
        value = self.entries.get(key)
        if value is not None:
            self.entries.move_to_end(key)
        return value

    def publish(self, key: Hashable,
                layout: PrefixSnapshotLayout) -> tuple[bool, tuple[Hashable, ...]]:
        if layout.quota_bytes < layout.stored_bytes:
            raise ValueError("prefix allocation cannot be smaller than its payload")
        if layout.quota_bytes > self.capacity_bytes:
            return False, ()
        previous = self.entries.get(key)
        if previous is not None:
            if previous != layout:
                raise ValueError("one prefix key cannot change its checkpoint geometry")
            self.entries.move_to_end(key)
            return True, ()
        needed = max(0, self.used_bytes + layout.quota_bytes - self.capacity_bytes)
        evicted: list[Hashable] = []
        freed = 0
        if needed:
            for old_key, old in self.entries.items():
                if self.pins.get(old_key, 0):
                    continue
                evicted.append(old_key)
                freed += old.quota_bytes
                if freed >= needed:
                    break
        if freed < needed:
            return False, ()
        for old_key in evicted:
            old = self.entries.pop(old_key)
            self.used_bytes -= old.quota_bytes
            self.evictions += 1
        self.entries[key] = layout
        self.used_bytes += layout.quota_bytes
        return True, tuple(evicted)

    def pin(self, key: Hashable) -> bool:
        if key not in self.entries:
            return False
        self.pins[key] = self.pins.get(key, 0) + 1
        self.entries.move_to_end(key)
        return True

    def unpin(self, key: Hashable) -> None:
        count = self.pins.get(key, 0)
        if count <= 0:
            raise ValueError("prefix snapshot is not pinned")
        if count == 1:
            del self.pins[key]
        else:
            self.pins[key] = count - 1

    def drop(self, key: Hashable) -> bool:
        if self.pins.get(key, 0):
            return False
        previous = self.entries.pop(key, None)
        if previous is not None:
            self.used_bytes -= previous.quota_bytes
        return previous is not None
