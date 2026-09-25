"""Source-visible Engram table layout and nominal lookup traffic."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping

from TokenSim.errors import ConfigurationError


@dataclass(frozen=True)
class EngramSpec:
    layer_indices: tuple[int, ...]
    rows_per_layer: tuple[int, ...]
    row_dim: int
    scale_bytes_per_row: int
    hashes_per_token_per_layer: int
    ngram_sizes: tuple[int, ...] = (2, 3, 4)
    hash_heads: int = 8
    bucket_sizes_by_layer: tuple[tuple[int, ...], ...] = ()
    synthetic_policy: str = "block_hash_ngram"

    def __post_init__(self) -> None:
        for name in ("layer_indices", "rows_per_layer", "ngram_sizes"):
            object.__setattr__(self, name, tuple(int(value) for value in getattr(self, name)))
        object.__setattr__(self, "bucket_sizes_by_layer", tuple(
            tuple(int(size) for size in layer) for layer in self.bucket_sizes_by_layer
        ))
        if (not self.layer_indices or len(self.layer_indices) != len(self.rows_per_layer)
                or len(set(self.layer_indices)) != len(self.layer_indices)
                or any(layer < 0 for layer in self.layer_indices)
                or any(rows < 1 for rows in self.rows_per_layer)):
            raise ConfigurationError("Engram needs one positive table per unique nonnegative layer")
        for name in ("row_dim", "scale_bytes_per_row", "hashes_per_token_per_layer", "hash_heads"):
            if getattr(self, name) < 1:
                raise ConfigurationError(f"Engram {name} must be positive")
        if (not self.ngram_sizes or min(self.ngram_sizes) < 2
                or self.hashes_per_token_per_layer != len(self.ngram_sizes) * self.hash_heads):
            raise ConfigurationError("Engram n-gram sizes and hash-head count disagree")
        if self.synthetic_policy != "block_hash_ngram":
            raise ConfigurationError("unsupported Engram synthetic access policy")
        if self.bucket_sizes_by_layer and (
            len(self.bucket_sizes_by_layer) != len(self.layer_indices)
            or any(len(sizes) != self.hashes_per_token_per_layer
                   or any(size < 1 for size in sizes)
                   or sum(sizes) != rows
                   for sizes, rows in zip(self.bucket_sizes_by_layer, self.rows_per_layer))
        ):
            raise ConfigurationError("Engram bucket geometry must partition each table exactly")

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> "EngramSpec":
        if not isinstance(raw, Mapping):
            raise ConfigurationError("engram must be a mapping")
        unknown = sorted(set(raw) - set(cls.__dataclass_fields__))
        if unknown:
            raise ConfigurationError(f"unknown Engram fields: {unknown}")
        try:
            return cls(**raw)
        except TypeError as exc:
            raise ConfigurationError(f"incomplete Engram spec: {exc}") from exc

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def row_stored_bytes(self) -> int:
        return self.row_dim + self.scale_bytes_per_row

    def global_stored_bytes(self) -> int:
        return sum(self.rows_per_layer) * self.row_stored_bytes

    def max_rank_stored_bytes(self, tp: int) -> int:
        if tp < 1:
            raise ConfigurationError("Engram TP size must be positive")
        return sum((rows + tp - 1) // tp for rows in self.rows_per_layer) * self.row_stored_bytes

    def nominal_lookup_stored_bytes_per_token(self) -> int:
        return len(self.layer_indices) * self.hashes_per_token_per_layer * self.row_stored_bytes

    def allreduce_bf16_bytes_per_token_per_layer(self) -> int:
        return self.hashes_per_token_per_layer * self.row_dim * 2
