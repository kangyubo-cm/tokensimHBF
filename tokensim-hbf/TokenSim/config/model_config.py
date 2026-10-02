from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Iterable, Mapping

from collections import Counter

from TokenSim.config.layers import (
    ATTENTION_MIXERS,
    DENSE_FFN,
    FULL,
    LINEAR,
    MOE_FFN,
    NO_FFN,
    SLIDING,
    LinearAttentionSpec,
    parse_ffn_types,
    parse_layer_types,
)
from TokenSim.config.weights import WeightComponentSpec
from TokenSim.config.sparse_attention import SparseAttentionSpec
from TokenSim.config.engram import EngramSpec
from TokenSim.errors import ConfigurationError
from TokenSim.hardware._yaml import load_yaml_mapping, require
from TokenSim.hardware.device import dtype_bytes, normalize_dtype
from TokenSim.moe.config import MoEModelConfig

GATED_ACTIVATIONS = {"situ", "swiglu", "geglu", "reglu"}
ACTIVATIONS = GATED_ACTIVATIONS | {"gelu", "relu", "silu"}
MODULE_DTYPE_ROLES = {
    "attention", "gdn_large", "gdn_gate", "routed_expert",
    "shared_expert", "router", "embedding", "lm_head",
}


@dataclass(frozen=True)
class ModelSpec:
    """Architecture parameters of a transformer needed for latency estimation.

    Field names follow Hugging Face ``config.json`` where one exists so that
    configs can be transcribed directly.
    """

    model_id: str
    hidden_size: int
    intermediate_size: int
    num_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    vocab_size: int = 32000
    activation: str = "swiglu"
    max_position_embeddings: int = 4096
    dtype: str = "fp16"
    activation_dtype: str | None = None
    kv_cache_dtype: str = "fp16"
    sliding_window: int = 0
    tie_word_embeddings: bool = False
    # Multi-head latent attention (DeepSeek-V2/V3 style). ``kv_lora_rank > 0``
    # switches the attention block to MLA: the KV cache holds one latent vector
    # of ``kv_lora_rank + qk_rope_head_dim`` elements per token and layer,
    # replicated on every TP rank.
    kv_lora_rank: int = 0
    q_lora_rank: int = 0
    qk_rope_head_dim: int = 0
    qk_nope_head_dim: int = 0
    v_head_dim: int = 0
    # Output gate on the attention output (Qwen3-Next, Qwen3.5): q_proj also
    # emits a gate as wide as the query.
    attn_output_gate: bool = False
    mla_nope: bool = False
    mla_output_gate: bool = False
    routed_expert_hidden_size: int = 0
    latent_moe_use_norm: bool = False
    attn_res_block_size: int = 0
    # Per-head RMSNorm of queries and keys before RoPE (Qwen3, Gemma 3, OLMo 2):
    # two extra normalization kernels per attention layer.
    qk_norm: bool = False
    # Per-layer structure (TokenSim.config.layers). Empty ``layer_types`` means
    # every layer is attention (sliding when ``sliding_window`` > 0); empty
    # ``ffn_types`` means an FFN in every layer, MoE where the MoE layout says.
    layer_types: tuple[str, ...] = ()
    ffn_types: tuple[str, ...] = ()
    linear_attention: LinearAttentionSpec | None = None
    sparse_attention: SparseAttentionSpec | None = None
    engram: EngramSpec | None = None
    weight_components: tuple[WeightComponentSpec, ...] = ()
    module_dtypes: Mapping[str, str] = field(default_factory=dict)
    dense_ffn_dtypes: tuple[str, ...] = ()
    shared_expert_intermediate_size: int = 0
    explicit_shared_expert_runtime: bool = False
    shared_expert_output_gate: bool = True
    shared_expert_tp_partition: str = "sharded"
    # Replicated per-global-attention-layer auxiliary cache bytes/token
    # (e.g. compressed QSA index keys); separate from core K/V.
    attention_aux_cache_bytes_per_token: int = 0
    attention_aux_state_bytes_per_layer: int = 0
    kv_cache_tile_tokens: int = 1024
    aliases: tuple[str, ...] = ()
    moe: MoEModelConfig = field(default_factory=MoEModelConfig)
    sources: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    display_name: str = ""
    required_latency_backend: str | None = None

    def __post_init__(self) -> None:
        for name in (
            "hidden_size",
            "intermediate_size",
            "num_layers",
            "num_attention_heads",
            "num_key_value_heads",
            "head_dim",
            "vocab_size",
        ):
            if int(getattr(self, name)) <= 0:
                raise ConfigurationError(f"model {self.model_id!r}: {name} must be positive")
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ConfigurationError(
                f"model {self.model_id!r}: num_attention_heads must be divisible by num_key_value_heads"
            )
        if self.kv_lora_rank < 0 or self.q_lora_rank < 0:
            raise ConfigurationError(f"model {self.model_id!r}: MLA ranks must be non-negative")
        if self.kv_lora_rank and min(self.qk_rope_head_dim, self.qk_nope_head_dim, self.v_head_dim) <= 0:
            raise ConfigurationError(
                f"model {self.model_id!r}: MLA needs positive qk_rope_head_dim, qk_nope_head_dim and v_head_dim"
            )
        if self.activation not in ACTIVATIONS:
            raise ConfigurationError(
                f"model {self.model_id!r}: activation must be one of {sorted(ACTIVATIONS)}"
            )
        if min(self.routed_expert_hidden_size, self.attn_res_block_size) < 0:
            raise ConfigurationError("latent expert width and residual block size must be nonnegative")
        if self.shared_expert_intermediate_size < 0:
            raise ConfigurationError("shared_expert_intermediate_size must be non-negative")
        if self.shared_expert_tp_partition not in {"sharded", "replicated"}:
            raise ConfigurationError("shared_expert_tp_partition must be sharded or replicated")
        if min(self.attention_aux_cache_bytes_per_token,self.attention_aux_state_bytes_per_layer) < 0:
            raise ConfigurationError("auxiliary attention cache bytes must be nonnegative")
        if self.kv_cache_tile_tokens < 1:
            raise ConfigurationError("kv_cache_tile_tokens must be positive")
        object.__setattr__(self, "dtype", normalize_dtype(self.dtype))
        object.__setattr__(
            self,
            "activation_dtype",
            normalize_dtype(self.activation_dtype or self.dtype),
        )
        object.__setattr__(self, "kv_cache_dtype", normalize_dtype(self.kv_cache_dtype))
        unknown_roles = sorted(set(self.module_dtypes) - MODULE_DTYPE_ROLES)
        if unknown_roles:
            raise ConfigurationError(f"model {self.model_id!r}: unknown module dtype roles {unknown_roles}")
        object.__setattr__(self, "module_dtypes", {
            role: normalize_dtype(dtype) for role, dtype in self.module_dtypes.items()
        })
        object.__setattr__(self, "dense_ffn_dtypes", tuple(
            normalize_dtype(dtype) for dtype in self.dense_ffn_dtypes
        ))
        if self.dense_ffn_dtypes and len(self.dense_ffn_dtypes) != self.num_layers:
            raise ConfigurationError("dense_ffn_dtypes must name every layer or be omitted")
        if not self.display_name:
            object.__setattr__(self, "display_name", self.model_id)
        self._normalize_layers()
        if len({component.name for component in self.weight_components}) != len(self.weight_components):
            raise ConfigurationError(f"model {self.model_id!r}: duplicate weight component names")

    def _normalize_layers(self) -> None:
        context = f"model {self.model_id!r}"
        layers = parse_layer_types(self.layer_types, self.num_layers, context)
        if not layers:
            layers = ((SLIDING if self.sliding_window else FULL),) * self.num_layers
        ffns = parse_ffn_types(self.ffn_types, self.num_layers, context)
        moe = self.moe
        if ffns:
            moe_layers = [i for i, f in enumerate(ffns) if f == MOE_FFN]
            if moe_layers and not moe.is_moe_model:
                raise ConfigurationError(f"{context}: ffn_types lists MoE layers but the model has no moe block")
            if moe.is_moe_model:
                moe = replace(moe, moe_layers=moe_layers, num_moe_layers=len(moe_layers))
        else:
            moe_set = set(moe.moe_layer_indices(self.num_layers)) if moe.enabled else set()
            ffns = tuple(MOE_FFN if i in moe_set else DENSE_FFN for i in range(self.num_layers))
        if LINEAR in layers and self.linear_attention is None:
            raise ConfigurationError(f"{context}: linear_attention layers need a linear_attention block")
        if SLIDING in layers and self.sliding_window <= 0:
            raise ConfigurationError(f"{context}: sliding_attention layers need sliding_window > 0")
        if self.sparse_attention is not None:
            if (len(self.sparse_attention.compress_ratios) != self.num_layers
                    or self.sliding_window != self.sparse_attention.window_size
                    or any(mixer != SLIDING for mixer in layers)
                    or self.kv_lora_rank):
                raise ConfigurationError(
                    f"{context}: sparse attention requires one ratio per sliding layer, "
                    "matching window, and its own single-latent KV layout"
                )
        if self.engram is not None and any(layer >= self.num_layers for layer in self.engram.layer_indices):
            raise ConfigurationError(f"{context}: Engram layer index exceeds model layers")
        # The fields keep what the config said (possibly empty) so that
        # ``dataclasses.replace`` re-derives the defaults; the resolved
        # per-layer structure lives in these non-field attributes.
        object.__setattr__(self, "layer_types", tuple(self.layer_types or ()))
        object.__setattr__(self, "ffn_types", tuple(self.ffn_types or ()))
        object.__setattr__(self, "_mixers", layers)
        object.__setattr__(self, "_ffns", ffns)
        object.__setattr__(self, "moe", moe)

    @property
    def layer_mixers(self) -> tuple[str, ...]:
        """Resolved token-mixer type of every layer."""
        return self._mixers

    @property
    def layer_ffns(self) -> tuple[str, ...]:
        """Resolved FFN type of every layer."""
        return self._ffns

    # -- layer structure ---------------------------------------------------

    def mixer_counts(self, indices: Iterable[int] | None = None) -> Counter:
        """How many layers of each mixer type ``indices`` (default: all) hold."""
        indices = range(self.num_layers) if indices is None else indices
        return Counter(self._mixers[i] for i in indices)

    def ffn_counts(self, indices: Iterable[int] | None = None) -> Counter:
        indices = range(self.num_layers) if indices is None else indices
        return Counter(self._ffns[i] for i in indices)

    @property
    def has_linear_attention(self) -> bool:
        return LINEAR in self._mixers

    @property
    def is_hybrid(self) -> bool:
        return len(set(self._mixers)) > 1

    @property
    def architecture_summary(self) -> str:
        mixers = self.mixer_counts()
        ffns = self.ffn_counts()
        parts = [f"{n}x{t}" for t, n in sorted(mixers.items())]
        parts += [f"{n}x{t}-ffn" for t, n in sorted(ffns.items())]
        return ", ".join(parts)

    # -- derived dimensions ----------------------------------------------

    @property
    def is_mla(self) -> bool:
        return self.kv_lora_rank > 0

    @property
    def attention_type(self) -> str:
        if self.sparse_attention is not None:
            return "compressed_sparse"
        if self.is_mla:
            return "mla"
        return "mha" if self.num_key_value_heads == self.num_attention_heads else "gqa"

    @property
    def qk_head_dim(self) -> int:
        """Per-head query/key width (``qk_nope + qk_rope`` for MLA)."""
        return self.qk_nope_head_dim + self.qk_rope_head_dim if self.is_mla else self.head_dim

    @property
    def q_dim(self) -> int:
        return self.num_attention_heads * self.qk_head_dim

    @property
    def q_proj_dim(self) -> int:
        """Output width of q_proj (the query plus an output gate when present)."""
        return self.q_dim * (2 if self.attn_output_gate else 1)

    @property
    def attn_out_dim(self) -> int:
        """Width of the attention output feeding o_proj."""
        return self.num_attention_heads * (self.v_head_dim if self.is_mla else self.head_dim)

    @property
    def kv_dim(self) -> int:
        return self.num_key_value_heads * self.head_dim

    # -- KV cache layout ---------------------------------------------------

    @property
    def kv_cache_heads(self) -> int:
        """KV heads stored in the cache (one shared latent for MLA)."""
        return 1 if self.is_mla or self.sparse_attention is not None else self.num_key_value_heads

    @property
    def kv_cache_head_dim(self) -> int:
        if self.sparse_attention is not None:
            return self.sparse_attention.compressed_dim
        return self.kv_lora_rank + self.qk_rope_head_dim if self.is_mla else self.head_dim

    @property
    def kv_cache_tensors(self) -> int:
        """Tensors cached per head: K and V, or the single MLA latent."""
        return 1 if self.is_mla or self.sparse_attention is not None else 2

    def kv_bytes_per_token_per_layer(self) -> int:
        """Unsharded KV bytes one token adds to one attention layer."""
        if self.sparse_attention is not None and self.sparse_attention.window_entry_bytes:
            return self.sparse_attention.window_entry_bytes
        return int(
            self.kv_cache_tensors * self.kv_cache_heads * self.kv_cache_head_dim * dtype_bytes(self.kv_cache_dtype)
        )

    def kv_cache_bytes_per_token(self) -> int:
        """Unsharded KV-cache bytes of one token across all attention layers.

        Sliding-window layers are included (their KV stops growing once the
        window is full); linear-attention layers hold a fixed state instead,
        see ``linear_state_bytes_per_request``.
        """
        mixers = self.mixer_counts()
        return int(self.kv_bytes_per_token_per_layer() * (mixers[FULL] + mixers[SLIDING]))

    def linear_state_bytes_per_request(self) -> int:
        """Unsharded recurrent + conv state of all linear-attention layers for one request."""
        if self.linear_attention is None:
            return 0
        spec = self.linear_attention
        return int(
            self.mixer_counts()[LINEAR]
            * spec.state_bytes(1, dtype_bytes(spec.state_dtype), dtype_bytes(self.activation_dtype))
        )

    @property
    def gated(self) -> bool:
        return self.activation in GATED_ACTIVATIONS

    @property
    def ffn_projection_count(self) -> int:
        """``g`` in the task document: gate+up (2) for SwiGLU, 1 otherwise."""
        return 2 if self.gated else 1

    @property
    def is_moe(self) -> bool:
        return self.moe.enabled

    @property
    def moe_intermediate_size(self) -> int:
        return int(self.moe.moe_intermediate_size or self.intermediate_size)

    @property
    def shared_expert_width(self) -> int:
        return self.shared_expert_intermediate_size or self.moe_intermediate_size

    def moe_layer_indices(self) -> list[int]:
        return self.moe.moe_layer_indices(self.num_layers) if self.is_moe else []

    def dense_layer_count(self) -> int:
        return self.ffn_counts()[DENSE_FFN]

    @property
    def names(self) -> tuple[str, ...]:
        return (self.model_id, self.display_name, *self.aliases)

    def module_dtype(self, role: str) -> str:
        """Effective storage/compute format of a named projection family."""
        return self.module_dtypes.get(role, self.dtype)

    def dense_ffn_dtype(self, layer: int) -> str:
        return self.dense_ffn_dtypes[layer] if self.dense_ffn_dtypes else self.dtype

    # -- parameter accounting --------------------------------------------

    def attention_params_per_layer(self) -> int:
        if self.is_mla:
            h, heads = self.hidden_size, self.num_attention_heads
            q = (
                h * self.q_lora_rank + self.q_lora_rank * self.q_dim
                if self.q_lora_rank
                else h * self.q_dim
            )
            kv_a = h * (self.kv_lora_rank + self.qk_rope_head_dim)
            kv_b = self.kv_lora_rank * heads * (self.qk_nope_head_dim + self.v_head_dim)
            return q + kv_a + kv_b + self.attn_out_dim * h * (2 if self.mla_output_gate else 1)
        gate = self.hidden_size * self.q_dim if self.attn_output_gate else 0
        return self.hidden_size * (self.q_dim + 2 * self.kv_dim) + self.q_dim * self.hidden_size + gate

    def linear_attention_params_per_layer(self) -> int:
        return self.linear_attention.params(self.hidden_size) if self.linear_attention else 0

    def mixer_params(self, mixer: str) -> int:
        if mixer in ATTENTION_MIXERS:
            return self.attention_params_per_layer()
        if mixer == LINEAR:
            return self.linear_attention_params_per_layer()
        return 0

    def moe_layer_params(self) -> int:
        per_layer = (self.moe.num_experts + self.moe.num_shared_experts) * self.expert_params()
        return per_layer + self.hidden_size * self.moe.num_experts  # router

    def dense_ffn_params_per_layer(self) -> int:
        return (self.ffn_projection_count + 1) * self.hidden_size * self.intermediate_size

    def expert_params(self) -> int:
        """Parameters of one routed expert."""
        return (self.ffn_projection_count + 1) * (self.routed_expert_hidden_size or self.hidden_size) * self.moe_intermediate_size

    def embedding_params(self) -> int:
        return self.vocab_size * self.hidden_size * (1 if self.tie_word_embeddings else 2)

    def total_params(self) -> int:
        if self.weight_components:
            return sum(component.parameters for component in self.weight_components)
        mixers = self.mixer_counts()
        ffns = self.ffn_counts()
        params = sum(count * self.mixer_params(mixer) for mixer, count in mixers.items())
        params += ffns[DENSE_FFN] * self.dense_ffn_params_per_layer()
        if ffns[MOE_FFN]:
            params += ffns[MOE_FFN] * self.moe_layer_params()
        params += self.embedding_params()
        return int(params)

    # -- construction -----------------------------------------------------

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any], context: str = "model") -> "ModelSpec":
        model_id = str(require(raw, "model_id", context))
        context = f"model {model_id!r}"
        if raw.get("schema_version", 1) != 1:
            raise ConfigurationError(f"{context}: unsupported schema_version")
        heads = int(require(raw, "num_attention_heads", context))
        hidden = int(require(raw, "hidden_size", context))
        head_dim = int(raw.get("head_dim") or hidden // heads)
        moe_raw = raw.get("moe") or None
        moe = MoEModelConfig()
        if moe_raw:
            if not isinstance(moe_raw, Mapping):
                raise ConfigurationError(f"{context}: moe must be a mapping")
            moe = MoEModelConfig(
                is_moe_model=True,
                num_experts=int(require(moe_raw, "num_experts", context)),
                num_experts_per_tok=int(moe_raw.get("num_experts_per_tok", 1)),
                moe_intermediate_size=moe_raw.get("moe_intermediate_size"),
                num_shared_experts=int(moe_raw.get("num_shared_experts", 0)),
                num_moe_layers=int(moe_raw.get("num_moe_layers") or require(raw, "num_layers", context)),
                first_k_dense_replace=int(moe_raw.get("first_k_dense_replace", 0)),
                moe_layer_freq=int(moe_raw.get("moe_layer_freq", 1)),
                interleave_moe_layer_step=int(moe_raw.get("interleave_moe_layer_step", 1)),
                moe_layers=list(moe_raw["moe_layers"]) if moe_raw.get("moe_layers") is not None else None,
                routing=moe_raw.get("routing"),
                hidden_size=hidden,
                intermediate_size=int(require(raw, "intermediate_size", context)),
                num_attention_heads=heads,
                num_key_value_heads=int(raw.get("num_key_value_heads", heads)),
            )
        return cls(
            model_id=model_id,
            hidden_size=hidden,
            intermediate_size=int(require(raw, "intermediate_size", context)),
            num_layers=int(require(raw, "num_layers", context)),
            num_attention_heads=heads,
            num_key_value_heads=int(raw.get("num_key_value_heads", heads)),
            head_dim=head_dim,
            vocab_size=int(raw.get("vocab_size", 32000)),
            activation=str(raw.get("activation", "swiglu")).lower(),
            max_position_embeddings=int(raw.get("max_position_embeddings", 4096)),
            dtype=str(raw.get("dtype", "fp16")),
            activation_dtype=(
                str(raw["activation_dtype"]) if raw.get("activation_dtype") is not None else None
            ),
            kv_cache_dtype=str(raw.get("kv_cache_dtype", raw.get("dtype", "fp16"))),
            sliding_window=int(raw.get("sliding_window", 0) or 0),
            tie_word_embeddings=bool(raw.get("tie_word_embeddings", False)),
            kv_lora_rank=int(raw.get("kv_lora_rank", 0) or 0),
            q_lora_rank=int(raw.get("q_lora_rank", 0) or 0),
            qk_rope_head_dim=int(raw.get("qk_rope_head_dim", 0) or 0),
            qk_nope_head_dim=int(raw.get("qk_nope_head_dim", 0) or 0),
            v_head_dim=int(raw.get("v_head_dim", 0) or 0),
            attn_output_gate=bool(raw.get("attn_output_gate", False)),
            mla_nope=bool(raw.get("mla_nope", False)),
            mla_output_gate=bool(raw.get("mla_output_gate", False)),
            routed_expert_hidden_size=int(raw.get("routed_expert_hidden_size", 0)),
            latent_moe_use_norm=bool(raw.get("latent_moe_use_norm", False)),
            attn_res_block_size=int(raw.get("attn_res_block_size", 0)),
            qk_norm=bool(raw.get("qk_norm", False)),
            layer_types=tuple(raw.get("layer_types") or ()),
            ffn_types=tuple(raw.get("ffn_types") or ()),
            linear_attention=(
                LinearAttentionSpec.from_mapping(raw["linear_attention"], context)
                if raw.get("linear_attention")
                else None
            ),
            sparse_attention=(
                SparseAttentionSpec.from_mapping(raw["sparse_attention"])
                if raw.get("sparse_attention") else None
            ),
            engram=(EngramSpec.from_mapping(raw["engram"]) if raw.get("engram") else None),
            weight_components=tuple(
                WeightComponentSpec.from_mapping(item) for item in (raw.get("weight_components") or ())
            ),
            module_dtypes=dict(raw.get("module_dtypes") or {}),
            dense_ffn_dtypes=tuple(raw.get("dense_ffn_dtypes") or ()),
            shared_expert_intermediate_size=int(raw.get("shared_expert_intermediate_size", 0) or 0),
            explicit_shared_expert_runtime=bool(raw.get("explicit_shared_expert_runtime", False)),
            shared_expert_output_gate=bool(raw.get("shared_expert_output_gate", True)),
            shared_expert_tp_partition=str(raw.get("shared_expert_tp_partition", "sharded")),
            attention_aux_cache_bytes_per_token=int(raw.get("attention_aux_cache_bytes_per_token", 0)),
            attention_aux_state_bytes_per_layer=int(raw.get("attention_aux_state_bytes_per_layer", 0)),
            kv_cache_tile_tokens=int(raw.get("kv_cache_tile_tokens", 1024)),
            required_latency_backend=raw.get("required_latency_backend"),
            aliases=tuple(str(alias) for alias in raw.get("aliases", [])),
            moe=moe,
            sources={str(k): dict(v) for k, v in (raw.get("sources") or {}).items()},
            display_name=str(raw.get("display_name", model_id)),
        )

    def with_moe_override(self, moe_config: MoEModelConfig | None) -> "ModelSpec":
        """Apply MoE metadata supplied by a PSLA file on top of the catalog entry."""
        if moe_config is None or not moe_config.enabled:
            return self
        updates: dict[str, Any] = {"moe": moe_config}
        if moe_config.hidden_size:
            updates["hidden_size"] = moe_config.hidden_size
        if moe_config.intermediate_size:
            updates["intermediate_size"] = moe_config.intermediate_size
        if moe_config.num_attention_heads:
            updates["num_attention_heads"] = moe_config.num_attention_heads
            heads = moe_config.num_attention_heads
            hidden = updates.get("hidden_size", self.hidden_size)
            if hidden % heads == 0 and self.head_dim * self.num_attention_heads != hidden:
                updates["head_dim"] = hidden // heads
        if moe_config.num_key_value_heads:
            updates["num_key_value_heads"] = moe_config.num_key_value_heads
        return replace(self, **updates)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "hidden_size": self.hidden_size,
            "intermediate_size": self.intermediate_size,
            "num_layers": self.num_layers,
            "num_attention_heads": self.num_attention_heads,
            "num_key_value_heads": self.num_key_value_heads,
            "head_dim": self.head_dim,
            "vocab_size": self.vocab_size,
            "activation": self.activation,
            "dtype": self.dtype,
            "activation_dtype": self.activation_dtype,
            "kv_cache_dtype": self.kv_cache_dtype,
            "attention_type": self.attention_type,
            "layers": self.architecture_summary,
            "linear_attention": self.linear_attention.to_dict() if self.linear_attention else None,
            "sparse_attention": self.sparse_attention.to_dict() if self.sparse_attention else None,
            "engram": self.engram.to_dict() if self.engram else None,
            "engram_table_bytes_global": (
                self.engram.global_stored_bytes() if self.engram else None
            ),
            "engram_nominal_lookup_stored_bytes_per_token": (
                self.engram.nominal_lookup_stored_bytes_per_token() if self.engram else None
            ),
            "sparse_compressed_history_bytes_per_token_approx": (
                self.sparse_attention.approximate_history_bytes_per_token(self.kv_cache_dtype)
                if self.sparse_attention else None
            ),
            "sparse_compressor_state_bytes_per_request": (
                self.sparse_attention.compressor_state_bytes()
                if self.sparse_attention else None
            ),
            "sparse_local_window_bytes_per_request_max": (
                self.sparse_attention.local_window_bytes(self.kv_cache_dtype)
                if self.sparse_attention else None
            ),
            "linear_state_bytes_per_request": self.linear_state_bytes_per_request(),
            "kv_lora_rank": self.kv_lora_rank,
            "qk_rope_head_dim": self.qk_rope_head_dim,
            "kv_cache_bytes_per_token": self.kv_cache_bytes_per_token(),
            "is_moe": self.is_moe,
            "total_params": self.total_params(),
            "weight_components": [component.to_dict() for component in self.weight_components],
            "module_dtypes": dict(self.module_dtypes),
            "dense_ffn_dtypes": list(self.dense_ffn_dtypes),
            "shared_expert_intermediate_size": self.shared_expert_width,
            "explicit_shared_expert_runtime": self.explicit_shared_expert_runtime,
            "shared_expert_output_gate": self.shared_expert_output_gate,
            "shared_expert_tp_partition": self.shared_expert_tp_partition,
            "attention_aux_cache_bytes_per_token": self.attention_aux_cache_bytes_per_token,
            "attention_aux_state_bytes_per_layer": self.attention_aux_state_bytes_per_layer,
            "kv_cache_tile_tokens": self.kv_cache_tile_tokens,
            "required_latency_backend": self.required_latency_backend,
        }


class ModelCatalog:
    def __init__(self, models: Iterable[ModelSpec] = ()) -> None:
        self._models: dict[str, ModelSpec] = {}
        self._index: dict[str, str] = {}
        for model in models:
            self.add(model)

    def add(self, model: ModelSpec) -> None:
        if model.model_id in self._models:
            raise ConfigurationError(f"duplicate model_id {model.model_id!r}")
        self._models[model.model_id] = model
        for name in model.names:
            key = _alias_key(name)
            existing = self._index.get(key)
            if existing is not None and existing != model.model_id:
                raise ConfigurationError(
                    f"model alias {name!r} is claimed by both {existing!r} and {model.model_id!r}"
                )
            self._index[key] = model.model_id

    @classmethod
    def load(cls, directory: str | Path) -> "ModelCatalog":
        directory = Path(directory)
        if not directory.is_dir():
            raise ConfigurationError(f"model catalog directory not found: {directory}")
        catalog = cls()
        for path in sorted(directory.glob("*.yaml")):
            catalog.add(ModelSpec.from_mapping(load_yaml_mapping(path), context=str(path)))
        if not catalog:
            raise ConfigurationError(f"model catalog {directory} has no *.yaml entries")
        return catalog

    def get(self, name: str) -> ModelSpec:
        model_id = self._index.get(_alias_key(name))
        if model_id is None:
            raise ConfigurationError(
                f"unknown model {name!r}; known models: {sorted(self._models)}"
            )
        return self._models[model_id]

    def __contains__(self, name: object) -> bool:
        return isinstance(name, str) and _alias_key(name) in self._index

    def __len__(self) -> int:
        return len(self._models)

    def __iter__(self):
        return iter(self._models.values())


def _alias_key(name: str) -> str:
    return "".join(ch for ch in str(name).lower() if ch.isalnum())
