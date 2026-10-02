"""Explicit stored-weight ledger for checkpoints with mixed module precision.

The architecture formula remains useful as a cross-check. A component ledger
records bytes actually loaded by one execution path, including scales and
replicated tensors, without treating a file payload as a uniform dtype.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping

from TokenSim.errors import ConfigurationError
from TokenSim.hardware.device import dtype_bytes, normalize_dtype


PARTITION_RULES = ("sharded", "replicated", "by_units", "row_sharded_ceil", "requires_mapping")
ACCESS_PATTERNS = (
    "per_layer", "attention_layers", "linear_layers", "routed_expert",
    "shared_expert", "router", "hash_table", "engram_table", "engram_projection",
    "quant_scale",
    "normalization", "token_embedding", "output", "inactive_checkpoint", "unclassified",
)
ACCESS_STAGES = ("", "engram", "mixer_pre", "compressor", "indexer_key", "indexer", "mixer_core", "mixer_post", "ffn_pre", "router", "shared_ffn", "dense_ffn", "latent_post", "attn_res_pre", "attn_res_post")


@dataclass(frozen=True)
class WeightComponentSpec:
    name: str
    parameters: int
    dtype: str
    tp_partition: str
    pp_partition: str
    source_id: str
    stored_bytes: int | None = None
    scale_bytes: int = 0
    notes: str = ""
    access_pattern: str = "unclassified"
    access_stage: str = ""
    layer_indices: tuple[int, ...] = ()
    tp_units: int | None = None

    def __post_init__(self) -> None:
        if not self.name or not self.source_id:
            raise ConfigurationError("weight component needs name and source_id")
        if self.parameters < 0:
            raise ConfigurationError(f"weight component {self.name!r}: parameters must be non-negative")
        if self.tp_partition not in PARTITION_RULES or self.pp_partition not in PARTITION_RULES:
            raise ConfigurationError(f"weight component {self.name!r}: invalid partition rule")
        if self.pp_partition in {"by_units", "row_sharded_ceil"}:
            raise ConfigurationError(f"weight component {self.name!r}: {self.pp_partition} applies only to TP")
        if self.access_pattern not in ACCESS_PATTERNS:
            raise ConfigurationError(f"weight component {self.name!r}: invalid access_pattern")
        if self.access_stage not in ACCESS_STAGES:
            raise ConfigurationError(f"weight component {self.name!r}: invalid access_stage")
        object.__setattr__(self, "layer_indices", tuple(int(i) for i in self.layer_indices))
        if len(set(self.layer_indices)) != len(self.layer_indices) or any(i < 0 for i in self.layer_indices):
            raise ConfigurationError(f"weight component {self.name!r}: invalid layer indices")
        if self.tp_partition in {"by_units", "row_sharded_ceil"} and (
            self.tp_units is None or self.tp_units < 1
        ):
            raise ConfigurationError(
                f"weight component {self.name!r}: {self.tp_partition} needs positive tp_units"
            )
        object.__setattr__(self, "dtype", normalize_dtype(self.dtype))
        if self.stored_bytes is not None and self.stored_bytes < 0:
            raise ConfigurationError(f"weight component {self.name!r}: stored_bytes must be non-negative")
        if self.scale_bytes < 0:
            raise ConfigurationError(f"weight component {self.name!r}: scale_bytes must be non-negative")

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> "WeightComponentSpec":
        if not isinstance(raw, Mapping):
            raise ConfigurationError("weight_components entries must be mappings")
        known = set(cls.__dataclass_fields__)
        unknown = sorted(set(raw) - known)
        if unknown:
            raise ConfigurationError(f"unknown weight component fields: {unknown}")
        try:
            return cls(**raw)
        except TypeError as exc:
            raise ConfigurationError(f"incomplete weight component: {exc}") from exc

    @property
    def global_stored_bytes(self) -> int:
        if self.stored_bytes is not None:
            return self.stored_bytes
        return int(self.parameters * dtype_bytes(self.dtype)) + self.scale_bytes

    def rank_stored_bytes(self, tp: int, pp: int) -> float:
        result = float(self.global_stored_bytes)
        for axis, size, rule in (("TP", tp, self.tp_partition), ("PP", pp, self.pp_partition)):
            if size <= 0:
                raise ConfigurationError(f"{axis} size must be positive")
            if size == 1:
                continue
            if rule == "requires_mapping":
                raise ConfigurationError(
                    f"weight component {self.name!r} needs an explicit {axis} partition mapping"
                )
            if rule == "by_units":
                units = int(self.tp_units)
                if units >= size and units % size == 0:
                    result /= size
                elif size % units == 0:
                    result /= units
                else:
                    raise ConfigurationError(
                        f"weight component {self.name!r}: {units} units cannot map across {size} {axis} ranks"
                    )
            elif rule == "row_sharded_ceil":
                if axis != "TP":
                    raise ConfigurationError("row_sharded_ceil applies only to TP")
                result = ((self.tp_units + size - 1) // size) * (
                    self.global_stored_bytes / self.tp_units
                )
            elif rule == "sharded":
                result /= size
        return result

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "global_stored_bytes": self.global_stored_bytes}
