"""Per-layer structure of a model: token mixers, FFNs and linear-attention geometry.

A layer is a token mixer followed by an FFN, either of which may be absent:

* mixer: ``full_attention``, ``sliding_attention`` (softmax attention over the
  last ``sliding_window`` tokens), ``linear_attention`` (a recurrent state of
  fixed size per request: GDN, KDA, Mamba2, lightning attention, ...) or
  ``none`` (an MLP-only layer, e.g. ``-`` in Nemotron-H).
* ffn: ``dense``, ``moe`` or ``none`` (a mixer-only layer, e.g. ``M`` or ``*``
  in Nemotron-H).

Attention layers grow a KV cache with every token; linear-attention layers
keep ``num_v_heads x head_k_dim x head_v_dim`` state elements (plus a short
convolution window) per request regardless of its length.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Mapping

from TokenSim.errors import ConfigurationError

FULL = "full_attention"
SLIDING = "sliding_attention"
LINEAR = "linear_attention"
NO_MIXER = "none"
MIXER_TYPES = (FULL, SLIDING, LINEAR, NO_MIXER)
ATTENTION_MIXERS = (FULL, SLIDING)

DENSE_FFN = "dense"
MOE_FFN = "moe"
NO_FFN = "none"
FFN_TYPES = (DENSE_FFN, MOE_FFN, NO_FFN)

# Recurrent token mixers with a fixed-size state. The kind only changes the
# projection layout and the per-token work constants; see LinearAttentionSpec.
LINEAR_KINDS = ("gdn", "gdn2", "kda", "mamba2", "lightning", "generic")


@dataclass(frozen=True)
class LinearAttentionSpec:
    """Geometry of the linear-attention (state-space) layers of a model.

    Heads follow the delta-rule convention: each of the ``num_v_heads`` value
    heads owns a ``head_k_dim x head_v_dim`` state matrix; ``num_k_heads``
    query/key heads are shared across value heads (GQA-like). For Mamba2,
    ``num_v_heads`` = nheads, ``head_v_dim`` = head_dim, ``head_k_dim`` =
    d_state and ``num_k_heads`` = n_groups.
    """

    kind: str
    num_k_heads: int
    head_k_dim: int
    num_v_heads: int
    head_v_dim: int
    conv_kernel: int = 4
    conv_state_slots: int | None = None
    state_dtype: str = "fp32"
    chunk_size: int = 64
    # Optional explicit projection widths (0 = derived from ``kind``).
    in_proj_features: int = 0
    conv_channels: int = 0
    # Linear-attention states are not prefix-cacheable in most serving stacks;
    # prefix-cache hits are ignored for models with such layers unless set.
    prefix_caching: bool = False
    full_rank_output_gate: bool = False

    def __post_init__(self) -> None:
        if self.kind not in LINEAR_KINDS:
            raise ConfigurationError(f"linear_attention.kind must be one of {LINEAR_KINDS}, got {self.kind!r}")
        for name in ("num_k_heads", "head_k_dim", "num_v_heads", "head_v_dim", "chunk_size"):
            if int(getattr(self, name)) <= 0:
                raise ConfigurationError(f"linear_attention.{name} must be positive")
        if self.num_v_heads % self.num_k_heads:
            raise ConfigurationError("linear_attention.num_v_heads must be a multiple of num_k_heads")
        if self.conv_state_slots is not None and self.conv_state_slots < 0:
            raise ConfigurationError("conv_state_slots must be nonnegative when specified")
        if self.conv_kernel < 0:
            raise ConfigurationError("linear_attention.conv_kernel must be non-negative")

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any], context: str) -> "LinearAttentionSpec":
        if not isinstance(raw, Mapping):
            raise ConfigurationError(f"{context}: linear_attention must be a mapping")
        known = set(cls.__dataclass_fields__)
        unknown = sorted(set(raw) - known)
        if unknown:
            raise ConfigurationError(f"{context}: unknown linear_attention keys {unknown}")
        return cls(**{k: raw[k] for k in raw})

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    # -- sharding -----------------------------------------------------------

    def local(self, tp: int) -> tuple[int, int]:
        """(key heads, value heads) held by one tensor-parallel rank."""
        return math.ceil(self.num_k_heads / tp), math.ceil(self.num_v_heads / tp)

    # -- widths -------------------------------------------------------------

    def key_dim(self, nk: int | None = None) -> int:
        return (self.num_k_heads if nk is None else nk) * self.head_k_dim

    def value_dim(self, nv: int | None = None) -> int:
        return (self.num_v_heads if nv is None else nv) * self.head_v_dim

    def input_projection_features(self, tp: int = 1) -> int:
        """Output width of the fused input projection(s) on one TP rank."""
        if self.in_proj_features:
            return math.ceil(self.in_proj_features / tp)
        nk, nv = self.local(tp)
        qk, v = 2 * self.key_dim(nk), self.value_dim(nv)
        if self.kind == "gdn":  # in_proj_qkvz + in_proj_ba
            return qk + 2 * v + 2 * nv
        if self.kind == "gdn2":  # q,k,v,b,w and the narrow f/g gate inputs
            return 3 * self.key_dim(nk) + 2 * v + 2 * self.head_v_dim
        if self.kind == "kda":  # q, k, v, beta, plus low-rank gate bottlenecks
            return qk + v + nv + self.head_k_dim + (v if self.full_rank_output_gate else self.head_v_dim)
        if self.kind == "mamba2":  # z, x, B, C, dt
            return 2 * v + qk + nv
        if self.kind == "lightning":  # q, k, v, output gate
            return qk + 2 * v
        return qk + v

    def low_rank_gate_gemms(self, tp: int = 1) -> list[tuple[int, int]]:
        """(n, k) of the extra up-projections of low-rank gates (KDA only)."""
        if self.kind == "gdn2":
            nk, nv = self.local(tp)
            # f and g each project through one head_v_dim-wide bottleneck.
            return [(self.key_dim(nk), self.head_v_dim),
                    (self.value_dim(nv), self.head_v_dim)]
        if self.kind != "kda":
            return []
        nk, nv = self.local(tp)
        return [(nv * self.head_k_dim, self.head_k_dim)] + ([] if self.full_rank_output_gate else [(self.value_dim(nv), self.head_v_dim)])

    def output_projection_features(self, tp: int = 1) -> int:
        return self.value_dim(self.local(tp)[1])

    def conv_channel_count(self, tp: int = 1) -> int:
        if self.conv_kernel <= 1:
            return 0
        if self.conv_channels:
            return math.ceil(self.conv_channels / tp)
        nk, nv = self.local(tp)
        return 2 * self.key_dim(nk) + self.value_dim(nv)

    # -- memory -------------------------------------------------------------

    def state_bytes(self, tp: int = 1, state_bytes_per_elem: float = 4.0, act_bytes: float = 2.0) -> float:
        """Recurrent plus convolution state of one layer for one request on one rank."""
        _, nv = self.local(tp)
        recurrent = nv * self.head_k_dim * self.head_v_dim * state_bytes_per_elem
        conv = self.conv_channel_count(tp) * (self.conv_state_slots if self.conv_state_slots is not None else max(0, self.conv_kernel - 1)) * act_bytes
        return recurrent + conv

    def params(self, hidden_size: int) -> int:
        """Parameters of one linear-attention layer (projections and conv)."""
        params = hidden_size * self.input_projection_features()
        params += sum(n * k for n, k in self.low_rank_gate_gemms())
        params += self.output_projection_features() * hidden_size
        params += self.conv_channel_count() * self.conv_kernel
        return int(params)


def parse_layer_types(raw: Any, num_layers: int, context: str) -> tuple[str, ...]:
    if not raw:
        return ()
    if isinstance(raw, str):
        raise ConfigurationError(f"{context}: layer_types must be a list")
    types = tuple(str(t) for t in raw)
    if len(types) != num_layers:
        raise ConfigurationError(f"{context}: layer_types has {len(types)} entries for {num_layers} layers")
    bad = sorted(set(types) - set(MIXER_TYPES))
    if bad:
        raise ConfigurationError(f"{context}: unknown layer types {bad}; expected {MIXER_TYPES}")
    return types


def parse_ffn_types(raw: Any, num_layers: int, context: str) -> tuple[str, ...]:
    if not raw:
        return ()
    types = tuple(str(t) for t in raw)
    if len(types) != num_layers:
        raise ConfigurationError(f"{context}: ffn_types has {len(types)} entries for {num_layers} layers")
    bad = sorted(set(types) - set(FFN_TYPES))
    if bad:
        raise ConfigurationError(f"{context}: unknown ffn types {bad}; expected {FFN_TYPES}")
    return types
