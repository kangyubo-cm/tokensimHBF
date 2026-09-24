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
    compressor_state_dtype: str = "fp32"
    hyperconnection_streams: int = 1
    sinkhorn_iterations: int = 0
    hash_router_layers: int = 0
    q_lora_rank: int = 0
    o_lora_rank: int = 0
    o_groups: int = 1
    selection_policy: str = "uniform_page_occupancy"
    score_workspace_bytes_per_stack: int = 2097152

    def __post_init__(self) -> None:
        object.__setattr__(self, "compress_ratios", tuple(int(v) for v in self.compress_ratios))
        object.__setattr__(self, "indexer_layers", tuple(int(v) for v in self.indexer_layers))
        object.__setattr__(self, "compressor_state_dtype",
                           normalize_dtype(self.compressor_state_dtype))
        if not self.compress_ratios or any(r < 0 for r in self.compress_ratios):
            raise ConfigurationError("sparse attention needs nonnegative per-layer compression ratios")
        for name in ("window_size", "compressed_dim", "indexer_dim", "indexer_topk",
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
        indexer_set = set(self.indexer_layers)
        return int(sum(
            (tokens // self.compress_ratios[layer])
            * (self.compressed_dim + (self.indexer_dim if layer in indexer_set else 0))
            * element_bytes
            for layer in indices if self.compress_ratios[layer]
        ))

    def compressor_state_bytes(self, layers: range | tuple[int, ...] | list[int] | None = None) -> int:
        """FP32 incremental KV/score accumulators, including overlap copies."""
        indices = range(len(self.compress_ratios)) if layers is None else layers
        element_bytes = dtype_bytes(self.compressor_state_dtype)
        indexer_set = set(self.indexer_layers)
        total = 0
        for layer in indices:
            ratio = self.compress_ratios[layer]
            if ratio == 0:
                continue
            copies = 2 if layer in indexer_set else 1
            total += 2 * (copies * ratio) * (copies * self.compressed_dim) * element_bytes
            if layer in indexer_set:
                total += 2 * (2 * ratio) * (2 * self.indexer_dim) * element_bytes
        return int(total)

    def local_window_bytes(self, kv_dtype: str,
                           layers: range | tuple[int, ...] | list[int] | None = None,
                           *, block_size: int = 0) -> int:
        indices = range(len(self.compress_ratios)) if layers is None else layers
        return int(len(tuple(indices)) * (self.window_size + block_size)
                   * self.compressed_dim * dtype_bytes(kv_dtype))

    def approximate_history_bytes_per_token(self, kv_dtype: str,
                                             layers: range | tuple[int, ...] | list[int] | None = None) -> int:
        indices = range(len(self.compress_ratios)) if layers is None else layers
        indexer_set = set(self.indexer_layers)
        return math.ceil(sum(
            (self.compressed_dim + (self.indexer_dim if layer in indexer_set else 0))
            * dtype_bytes(kv_dtype) / self.compress_ratios[layer]
            for layer in indices if self.compress_ratios[layer]
        ))
