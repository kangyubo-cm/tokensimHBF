"""Per-layer compressed sparse attention storage and source-visible geometry."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Mapping

from TokenSim.errors import ConfigurationError
from TokenSim.hardware.device import dtype_bytes, normalize_dtype


@dataclass(frozen=True)
class SparseAttentionSpec:
    window_size: int
    compress_ratios: tuple[int, ...]
    compressed_dim: int
    indexer_dim: int
    indexer_topk: int
    indexer_layers: tuple[int, ...]
    index_n_heads: int = 64
    compressor_state_dtype: str = "fp32"
    hyperconnection_streams: int = 1
    sinkhorn_iterations: int = 0
    hash_router_layers: int = 0
    q_lora_rank: int = 0
    o_lora_rank: int = 0
    o_groups: int = 1
    selection_policy: str = "uniform_page_occupancy"
    score_workspace_bytes_per_stack: int = 2097152
    kv_source_layers: tuple[int, ...] = ()
    index_cache_source_layers: tuple[int, ...] = ()
    overlap_compressor_layers: tuple[int, ...] | None = None
    indexer_compressor_layers: tuple[int, ...] | None = None
    candidate_source_layer: int = -1
    candidate_topk_blocks: int = 0
    candidate_block_size: int = 0
    encoder_layers: int = 0
    compressed_entry_bytes: int = 0
    indexer_entry_bytes: int = 0
    window_entry_bytes: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "compress_ratios", tuple(int(v) for v in self.compress_ratios))
        object.__setattr__(self, "indexer_layers", tuple(int(v) for v in self.indexer_layers))
        sources = tuple(int(v) for v in self.kv_source_layers)
        object.__setattr__(self, "kv_source_layers", sources)
        index_sources = tuple(int(v) for v in self.index_cache_source_layers)
        object.__setattr__(self, "index_cache_source_layers", index_sources)
        object.__setattr__(self, "overlap_compressor_layers", tuple(
            self.indexer_layers if self.overlap_compressor_layers is None
            else (int(v) for v in self.overlap_compressor_layers)
        ))
        object.__setattr__(self, "indexer_compressor_layers", tuple(
            self.indexer_layers if self.indexer_compressor_layers is None
            else (int(v) for v in self.indexer_compressor_layers)
        ))
        object.__setattr__(self, "compressor_state_dtype",
                           normalize_dtype(self.compressor_state_dtype))
        if not self.compress_ratios or any(r < 0 for r in self.compress_ratios):
            raise ConfigurationError("sparse attention needs nonnegative per-layer compression ratios")
        for name in ("window_size", "compressed_dim", "indexer_dim", "indexer_topk", "index_n_heads",
                     "hyperconnection_streams", "o_groups"):
            if getattr(self, name) < 1:
                raise ConfigurationError(f"sparse attention {name} must be positive")
        for name in ("sinkhorn_iterations", "hash_router_layers", "q_lora_rank", "o_lora_rank"):
            if getattr(self, name) < 0:
                raise ConfigurationError(f"sparse attention {name} must be nonnegative")
        if len(set(self.indexer_layers)) != len(self.indexer_layers):
            raise ConfigurationError("duplicate sparse indexer layers")
        if any(layer < 0 or layer >= len(self.compress_ratios)
               or self.compress_ratios[layer] < 1 for layer in self.indexer_layers):
            raise ConfigurationError("sparse indexer layers need a matching compressed cache")
        if self.hash_router_layers > len(self.compress_ratios):
            raise ConfigurationError("hash router layer count exceeds model layers")
        if self.selection_policy != "uniform_page_occupancy":
            raise ConfigurationError("unsupported sparse selection policy")
        if self.score_workspace_bytes_per_stack < 1:
            raise ConfigurationError("sparse score workspace per stack must be positive")
        all_layers = set(range(len(self.compress_ratios)))
        kv_sources = set(self.actual_kv_source_layers)
        index_sources = set(self.actual_index_cache_source_layers)
        if any(len(set(values)) != len(values) or not set(values) <= all_layers
               for values in (self.kv_source_layers, self.index_cache_source_layers,
                              self.overlap_compressor_layers,
                              self.indexer_compressor_layers)):
            raise ConfigurationError("invalid sparse source-layer indices")
        if (any(self.compress_ratios[layer] < 1 for layer in kv_sources | index_sources)
                or not index_sources <= kv_sources
                or not set(self.overlap_compressor_layers) <= kv_sources
                or not set(self.indexer_compressor_layers) <= index_sources):
            raise ConfigurationError("sparse index/cache source layers need owning compression")
        if self.candidate_source_layer >= 0 and self.candidate_source_layer not in self.indexer_layers:
            raise ConfigurationError("candidate source layer needs an indexer")
        for name in ("candidate_topk_blocks", "candidate_block_size", "encoder_layers",
                     "compressed_entry_bytes", "indexer_entry_bytes", "window_entry_bytes"):
            if getattr(self, name) < 0:
                raise ConfigurationError(f"sparse attention {name} must be nonnegative")
        if self.encoder_layers > len(self.compress_ratios):
            raise ConfigurationError("sparse encoder layer count exceeds model layers")

    @property
    def actual_kv_source_layers(self) -> tuple[int, ...]:
        return (self.kv_source_layers or tuple(
            layer for layer, ratio in enumerate(self.compress_ratios) if ratio
        ))

    @property
    def actual_index_cache_source_layers(self) -> tuple[int, ...]:
        return self.index_cache_source_layers or self.indexer_layers

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> "SparseAttentionSpec":
        if not isinstance(raw, Mapping):
            raise ConfigurationError("sparse_attention must be a mapping")
        unknown = sorted(set(raw) - set(cls.__dataclass_fields__))
        if unknown:
            raise ConfigurationError(f"unknown sparse_attention fields: {unknown}")
        try:
            return cls(**raw)
        except TypeError as exc:
            raise ConfigurationError(f"incomplete sparse_attention: {exc}") from exc

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def compressed_history_bytes(self, tokens: int, kv_dtype: str,
                                 layers: range | tuple[int, ...] | list[int] | None = None) -> int:
        """Completed compression groups only; incomplete groups live in state."""
        indices = range(len(self.compress_ratios)) if layers is None else layers
        element_bytes = dtype_bytes(kv_dtype)
        kv_sources = set(self.actual_kv_source_layers)
        index_sources = set(self.actual_index_cache_source_layers)
        compressed_entry = self.compressed_entry_bytes or self.compressed_dim * element_bytes
        index_entry = self.indexer_entry_bytes or self.indexer_dim * element_bytes
        return int(sum(
            (tokens // self.compress_ratios[layer])
            * (compressed_entry if layer in kv_sources else 0)
            + (tokens // self.compress_ratios[layer]) * (index_entry if layer in index_sources else 0)
            for layer in indices if self.compress_ratios[layer]
        ))

    def compressor_state_bytes(self, layers: range | tuple[int, ...] | list[int] | None = None) -> int:
        """FP32 incremental KV/score accumulators, including overlap copies."""
        indices = range(len(self.compress_ratios)) if layers is None else layers
        element_bytes = dtype_bytes(self.compressor_state_dtype)
        kv_sources = set(self.actual_kv_source_layers)
        overlap = set(self.overlap_compressor_layers)
        indexer_compressor = set(self.indexer_compressor_layers)
        total = 0
        for layer in indices:
            ratio = self.compress_ratios[layer]
            if ratio <= 1 or layer not in kv_sources:
                continue
            copies = 2 if layer in overlap else 1
            total += 2 * (copies * ratio) * (copies * self.compressed_dim) * element_bytes
            if layer in indexer_compressor:
                total += 2 * (2 * ratio) * (2 * self.indexer_dim) * element_bytes
        return int(total)

    def local_window_bytes(self, kv_dtype: str,
                           layers: range | tuple[int, ...] | list[int] | None = None,
                           *, block_size: int = 0) -> int:
        indices = range(len(self.compress_ratios)) if layers is None else layers
        bytes_per_entry = self.window_entry_bytes or self.compressed_dim * dtype_bytes(kv_dtype)
        return int(len(tuple(indices)) * (self.window_size + block_size) * bytes_per_entry)

    def approximate_history_bytes_per_token(self, kv_dtype: str,
                                             layers: range | tuple[int, ...] | list[int] | None = None) -> int:
        indices = range(len(self.compress_ratios)) if layers is None else layers
        kv_sources = set(self.actual_kv_source_layers)
        index_sources = set(self.actual_index_cache_source_layers)
        compressed_entry = self.compressed_entry_bytes or self.compressed_dim * dtype_bytes(kv_dtype)
        index_entry = self.indexer_entry_bytes or self.indexer_dim * dtype_bytes(kv_dtype)
        return math.ceil(sum(
            ((compressed_entry if layer in kv_sources else 0)
             + (index_entry if layer in index_sources else 0)) / self.compress_ratios[layer]
            for layer in indices if self.compress_ratios[layer]
        ))
