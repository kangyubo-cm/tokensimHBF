"""Deterministic synthetic n-gram rows for anonymous length/block-hash traces.

These are reproducible research accesses, not the model's true tokenizer IDs,
training-time hash function, table hits or language distribution.
"""

from __future__ import annotations

import hashlib
from collections import deque
from typing import Any, Iterator

from TokenSim.config.engram import EngramSpec


class SyntheticEngramHash:
    def __init__(self, spec: EngramSpec, *, vocab_size: int, seed: int = 0,
                 pad_token_id: int = 2) -> None:
        if vocab_size < 1:
            raise ValueError("synthetic Engram vocabulary size must be positive")
        self.spec = spec
        self.vocab_size = vocab_size
        self.seed = int(seed)
        self.pad_token_id = int(pad_token_id)
        self.rows_by_layer = dict(zip(spec.layer_indices, spec.rows_per_layer))
        self.buckets_by_layer = {}
        for layer, sizes in zip(spec.layer_indices, spec.bucket_sizes_by_layer):
            offset = 0
            buckets = []
            for size in sizes:
                buckets.append((offset, size))
                offset += size
            self.buckets_by_layer[layer] = tuple(buckets)

    @staticmethod
    def _mix64(value: int) -> int:
        mask = (1 << 64) - 1
        value = (value + 0x9E3779B97F4A7C15) & mask
        value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & mask
        value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & mask
        return value ^ (value >> 31)

    def token_id(self, request: Any, position: int) -> int:
        if position < 0:
            return self.pad_token_id
        block_index, offset = divmod(position, request.block_size)
        if position < request.prefill_len and request.hash_ids and block_index < len(request.hash_ids):
            identity = f"prompt:{request.hash_ids[block_index]}"
        elif (position >= request.prefill_len and request.output_hash_ids
              and (position - request.prefill_len) // request.block_size < len(request.output_hash_ids)):
            out_index = (position - request.prefill_len) // request.block_size
            identity = f"output:{request.output_hash_ids[out_index]}"
            offset = (position - request.prefill_len) % request.block_size
        else:
            identity = f"request:{request.id}:block:{block_index}"
        digest = int.from_bytes(hashlib.sha256(identity.encode()).digest()[:8], "big")
        return self._mix64(digest ^ offset ^ self.seed) % self.vocab_size

    def rows_for_range(self, request: Any, start: int, count: int,
                       layer: int) -> Iterator[tuple[int, ...]]:
        rows = self.rows_by_layer[layer]
        history = deque((self.token_id(request, position)
                         for position in range(start - max(self.spec.ngram_sizes) + 1, start)),
                        maxlen=max(self.spec.ngram_sizes))
        for position in range(start, start + count):
            history.append(self.token_id(request, position))
            suffix = tuple(history)
            selected = []
            buckets = self.buckets_by_layer.get(layer)
            for ngram_size in self.spec.ngram_sizes:
                ngram = suffix[-ngram_size:]
                for head in range(self.spec.hash_heads):
                    value = self._mix64(
                        self.seed ^ (layer * 0xD1B54A32D192ED03)
                        ^ (ngram_size * 0xABC98388FB8FAC03)
                        ^ (head * 0x8CB92BA72F3D8DD7)
                    )
                    for token_id in ngram:
                        value = self._mix64(value ^ token_id)
                    if buckets:
                        offset, modulus = buckets[len(selected)]
                        selected.append(offset + value % modulus)
                    else:
                        selected.append(value % rows)
            yield tuple(selected)
