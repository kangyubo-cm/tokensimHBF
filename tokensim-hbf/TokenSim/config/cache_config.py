from __future__ import annotations

from typing import Any

import math

from TokenSim.config.constants import _GB
from TokenSim.config.layers import DENSE_FFN, FULL, LINEAR, SLIDING
from TokenSim.config.model_config import ModelSpec
from TokenSim.config.parallel_config import ParallelConfig, ParallelRankInfo
from TokenSim.errors import ConfigurationError
from TokenSim.hardware.device import PRIMARY_TIER, DeviceSpec, dtype_bytes
from TokenSim.moe.placement import ExpertPlacement

# Host memory is modelled as a bounded swap space; see the note in __init__.
_HOST_SWAP_BYTES = 32768 * _GB


class CacheConfig:
    """Per-rank memory accounting: KV bytes per token and available KV blocks."""

    def __init__(
        self,
        block_size: int,
        device: DeviceSpec,
        model: ModelSpec,
        parallel_config: ParallelConfig | None = None,
        rank_info: ParallelRankInfo | None = None,
        expert_placement: ExpertPlacement | None = None,
        usable_memory_fraction: float = 1.0,
        prefix_cache_enabled: bool | None = None,
        prefix_state_snapshots_enabled: bool = False,
        prefix_snapshot_capacity_bytes: int = 0,
    ):
        self.block_size: int = block_size
        self.device = device
        self.model_spec = model
        self.model: str = model.model_id
        self.parallel_config = parallel_config or ParallelConfig.default()
        self.rank_info = rank_info or ParallelRankInfo()
        self.expert_placement = expert_placement
        self.moe_config = model.moe

        self.total_num_layers = model.num_layers
        self.num_layers_per_rank = stage_layer_count(
            model.num_layers,
            self.parallel_config.pipeline_parallel_size,
            self.rank_info.pp_rank,
        )
        # KV-cache layout: K and V per KV head, or one latent per token for
        # MLA (replicated on every TP rank, since it has a single "head").
        self.num_kv_heads = model.kv_cache_heads
        self.local_kv_heads = local_kv_heads(
            self.num_kv_heads,
            self.parallel_config.tensor_parallel_size,
        )
        self.head_dim = model.kv_cache_head_dim
        kv_bytes = dtype_bytes(model.kv_cache_dtype)
        tensors = model.kv_cache_tensors
        # Layers of this pipeline stage by token-mixer type. Full-attention
        # layers grow the paged KV cache with every token; sliding-window
        # layers stop at the window and linear-attention layers hold a fixed
        # state, so both are charged per request (``request_state_blocks``).
        self.stage_layers = stage_layer_range(
            model.num_layers,
            self.parallel_config.pipeline_parallel_size,
            self.rank_info.pp_rank,
        )
        mixers = model.mixer_counts(self.stage_layers)
        self.full_layers_per_rank = mixers[FULL]
        self.sliding_layers_per_rank = mixers[SLIDING]
        self.linear_layers_per_rank = mixers[LINEAR]
        self.zero_token_kv = self.full_layers_per_rank == 0 and self.sliding_layers_per_rank == 0
        all_mixers = model.mixer_counts()
        self.size_per_token_unsharded = int(
            tensors * self.num_kv_heads * self.head_dim * kv_bytes * (all_mixers[FULL] + all_mixers[SLIDING])
        )
        if model.sparse_attention is not None and model.sparse_attention.window_entry_bytes:
            self.size_per_token_unsharded = (
                model.sparse_attention.window_entry_bytes
                * (all_mixers[FULL] + all_mixers[SLIDING])
            )
        self.size_per_token = int(
            self.local_kv_heads * self.head_dim * tensors * kv_bytes * self.full_layers_per_rank
        )
        self.size_per_token += model.attention_aux_cache_bytes_per_token * self.full_layers_per_rank
        self.size_per_token_unsharded += model.attention_aux_cache_bytes_per_token * all_mixers[FULL]
        self.sliding_window = int(model.sliding_window)
        self.sliding_bytes_per_token = (
            self.local_kv_heads * self.head_dim * tensors * kv_bytes * self.sliding_layers_per_rank
        )
        if model.sparse_attention is not None and model.sparse_attention.window_entry_bytes:
            self.sliding_bytes_per_token = (
                model.sparse_attention.window_entry_bytes * self.sliding_layers_per_rank
            )
        self.linear_state_bytes = 0.0
        if model.linear_attention is not None and self.linear_layers_per_rank:
            spec = model.linear_attention
            self.linear_state_bytes = self.linear_layers_per_rank * spec.state_bytes(
                self.parallel_config.tensor_parallel_size,
                dtype_bytes(spec.state_dtype),
                dtype_bytes(model.activation_dtype),
            )
        self.sparse_compressor_state_bytes = (
            model.sparse_attention.compressor_state_bytes(self.stage_layers)
            if model.sparse_attention is not None else 0
        )
        # Paged blocks need a non-zero unit even when no layer grows per token
        # (all sliding / all linear stages); one byte keeps them negligible.
        self.block_token_bytes = max(self.size_per_token, 1)
        # Prefix-cache hits cannot restore a linear-attention state unless the
        # model says its serving stack caches states at block boundaries.
        needs_snapshot = bool(model.has_linear_attention or model.sparse_attention is not None
                              or model.engram is not None or self.sliding_layers_per_rank)
        if prefix_snapshot_capacity_bytes < 0:
            raise ConfigurationError("prefix snapshot capacity cannot be negative")
        snapshots_ready = bool(prefix_state_snapshots_enabled
                               and prefix_snapshot_capacity_bytes > 0)
        model_prefix_capable = (
            (self.full_layers_per_rank + self.sliding_layers_per_rank > 0
             or (model.has_linear_attention and snapshots_ready))
            and (not needs_snapshot or snapshots_ready)
        )
        if prefix_cache_enabled is True and model.has_linear_attention and not snapshots_ready:
            raise ConfigurationError(
                f"model {model.model_id!r}: explicit prefix-on requires recurrent and convolution "
                "state snapshots, which are not implemented"
            )
        if prefix_cache_enabled is True and model.sparse_attention is not None and not snapshots_ready:
            raise ConfigurationError(
                f"model {model.model_id!r}: explicit prefix-on requires window, compressed KV, "
                "indexer and compressor-state snapshots, which are not implemented"
            )
        if prefix_cache_enabled is True and model.engram is not None and not snapshots_ready:
            raise ConfigurationError(
                f"model {model.model_id!r}: explicit prefix-on requires Engram n-gram "
                "state and row-lookup snapshot semantics, which are not implemented"
            )
        if (prefix_cache_enabled is True
                and self.full_layers_per_rank + self.sliding_layers_per_rank == 0
                and not (model.has_linear_attention and snapshots_ready)):
            raise ConfigurationError("explicit prefix-on requires attention KV on this pipeline stage")
        self.prefix_caching = model_prefix_capable if prefix_cache_enabled is None else bool(prefix_cache_enabled)
        self.prefix_snapshot_capacity_bytes = (
            prefix_snapshot_capacity_bytes if self.prefix_caching and needs_snapshot else 0
        )
        self.prefix_state_snapshots_enabled = bool(self.prefix_snapshot_capacity_bytes)
        if self.prefix_caching and self.zero_token_kv and self.prefix_state_snapshots_enabled:
            # Virtual block identities are required to index a pure recurrent
            # state snapshot. Their 1-byte allocator unit is not real KV.
            self.zero_token_kv = False

        if model.weight_components:
            self.model_param_size_unsharded = sum(
                component.global_stored_bytes for component in model.weight_components
            )
            self.model_param_size = sum(
                component.rank_stored_bytes(
                    self.parallel_config.tensor_parallel_size,
                    self.parallel_config.pipeline_parallel_size,
                )
                for component in model.weight_components
            )
            self.engram_table_bytes_per_rank = sum(
                component.rank_stored_bytes(
                    self.parallel_config.tensor_parallel_size,
                    self.parallel_config.pipeline_parallel_size,
                )
                for component in model.weight_components
                if component.access_pattern == "engram_table"
            )
        else:
            weight_bytes = dtype_bytes(model.dtype)
            self.model_param_size_unsharded = model.total_params() * weight_bytes
            self.model_param_size = self._rank_params() * weight_bytes
            self.engram_table_bytes_per_rank = 0

        # Runtime reserves (NCCL buffers, CUDA context, framework workspace)
        # come off the top before the optional usable fraction is applied.
        self.reserved_bytes = device.memory_reserved_bytes.value
        snapshot_tier = device.tier_for("kv_cache")
        primary_snapshot_reserve = (self.prefix_snapshot_capacity_bytes
                                    if snapshot_tier == PRIMARY_TIER else 0)
        capacity = max(0.0, device.memory_capacity_bytes.value - self.reserved_bytes
                       - primary_snapshot_reserve) * usable_memory_fraction
        self.usable_memory_bytes = capacity
        # Weights and KV cache live in the memory tier the device places them
        # in (both in device memory unless ``placement`` says otherwise).
        self.weight_tier = device.tier_for("weights")
        self.kv_tier = device.tier_for("kv_cache")
        self.linear_state_tier = device.tier_for("linear_state")
        # Recurrent-model campaign devices may describe SSD/HBF as the
        # persistent weight backing tier.  When the complete static per-rank
        # model fits in primary HBM, serving keeps it resident there and only
        # dynamic KV/state competes for the remaining HBM.  Reflect that
        # effective residency in admission capacity as well as in the memory
        # system, otherwise the scheduler overcommits HBM by model_param_size.
        self.static_model_resident_in_primary = bool(
            model.has_linear_attention
            and self.weight_tier != PRIMARY_TIER
            and self.kv_tier == PRIMARY_TIER
            and capacity > self.model_param_size + self.block_token_bytes * self.block_size
        )
        if self.static_model_resident_in_primary:
            self.weight_tier = PRIMARY_TIER
        if model.has_linear_attention and self.linear_state_tier != self.kv_tier:
            raise ConfigurationError(
                "distinct linear_state and kv_cache tiers require a separate state allocator"
            )
        if model.sparse_attention is not None and self.linear_state_tier != self.kv_tier:
            raise ConfigurationError(
                "distinct compressor-state and KV tiers require a separate state allocator"
            )

        def tier_usable(tier: str) -> float:
            if tier == PRIMARY_TIER:
                return capacity
            reserved = (self.prefix_snapshot_capacity_bytes
                        if tier == snapshot_tier else 0)
            return max(0.0, device.tier_capacity(tier) - reserved) * usable_memory_fraction

        if self.weight_tier == self.kv_tier:
            kv_room = tier_usable(self.kv_tier)
            if kv_room <= self.model_param_size:
                raise ConfigurationError(
                    f"model {model.model_id!r} does not fit on device {device.device_id!r}: "
                    + f"model_param_size={self.model_param_size:.3e}, usable_memory={kv_room:.3e} "
                    + f"(capacity={device.tier_capacity(self.kv_tier):.3e}, reserved={self.reserved_bytes:.3e}, "
                    + f"tier={self.kv_tier})"
                )
            self.kv_capacity_bytes = kv_room - self.model_param_size
        else:
            weight_room = tier_usable(self.weight_tier)
            if weight_room < self.model_param_size:
                raise ConfigurationError(
                    f"model {model.model_id!r} weights ({self.model_param_size:.3e} B) do not fit in tier "
                    + f"{self.weight_tier!r} of device {device.device_id!r} ({weight_room:.3e} B)"
                )
            self.kv_capacity_bytes = tier_usable(self.kv_tier)
        # FIXME: actual host memory can reach terabytes; it only serves as swap
        # space here, and a huge swap hides preemption effects, so it is bounded.
        self.num_cpu_blocks: int = int(
            min(32768, _HOST_SWAP_BYTES / self.block_token_bytes // self.block_size)
        )
        self.num_gpu_blocks: int = int(self.kv_capacity_bytes / self.block_token_bytes // self.block_size)

    def request_state_blocks(self, req: Any) -> int:
        """Paged blocks one request needs besides its per-token KV blocks.

        Linear-attention state is fixed per request; sliding-window KV grows to
        at most the window (plus one partial block) over the request's life.
        """
        state = self.linear_state_bytes + self.model_spec.attention_aux_state_bytes_per_layer * self.full_layers_per_rank
        state += self.sparse_compressor_state_bytes
        if self.model_spec.sparse_attention is not None:
            tokens = int(getattr(req, "prefill_len", 0)) + int(getattr(req, "decode_len", 0))
            state += self.model_spec.sparse_attention.compressed_history_bytes(
                tokens, self.model_spec.kv_cache_dtype, self.stage_layers
            )
        if self.sliding_bytes_per_token:
            tokens = int(getattr(req, "prefill_len", 0)) + int(getattr(req, "decode_len", 0))
            state += self.sliding_bytes_per_token * min(tokens, self.sliding_window + self.block_size)
        if state <= 0:
            return 0
        return int(math.ceil(state / (self.block_token_bytes * self.block_size)))

    # -- parameter sharding ----------------------------------------------------

    def _rank_params(self) -> float:
        model = self.model_spec
        tp = self.parallel_config.tensor_parallel_size
        pp = self.parallel_config.pipeline_parallel_size
        if not model.is_moe or self.expert_placement is None:
            return model.total_params() / (tp * pp)
        owned_moe_layers = len(
            self.expert_placement.moe_layers_for_pp_rank(self.rank_info.pp_rank)
        )
        dense_layers = model.ffn_counts(self.stage_layers)[DENSE_FFN]
        params = sum(
            count * model.mixer_params(mixer) for mixer, count in model.mixer_counts(self.stage_layers).items()
        )
        params += dense_layers * model.dense_ffn_params_per_layer()
        params += owned_moe_layers * model.moe.num_shared_experts * model.expert_params()
        params += owned_moe_layers * model.hidden_size * model.moe.num_experts  # router
        owned_experts = len(self.expert_placement.experts_for_rank(self.rank_info))
        params += owned_moe_layers * owned_experts * model.expert_params()
        params += model.embedding_params() / pp
        return params / tp

    def to_dict(self) -> dict[str, Any]:
        return {
            "block_size": self.block_size,
            "size_per_token": self.size_per_token,
            "num_gpu_blocks": self.num_gpu_blocks,
            "num_cpu_blocks": self.num_cpu_blocks,
            "model_param_size": self.model_param_size,
            "engram_table_bytes_per_rank": self.engram_table_bytes_per_rank,
            "reserved_bytes": self.reserved_bytes,
            "usable_memory_bytes": self.usable_memory_bytes,
            "weight_tier": self.weight_tier,
            "static_model_resident_in_primary": self.static_model_resident_in_primary,
            "kv_tier": self.kv_tier,
            "linear_state_tier": self.linear_state_tier,
            "kv_capacity_bytes": self.kv_capacity_bytes,
            "local_kv_heads": self.local_kv_heads,
            "full_layers_per_rank": self.full_layers_per_rank,
            "sliding_layers_per_rank": self.sliding_layers_per_rank,
            "linear_layers_per_rank": self.linear_layers_per_rank,
            "linear_state_bytes_per_request": self.linear_state_bytes,
            "sparse_compressor_state_bytes_per_request": self.sparse_compressor_state_bytes,
            "sparse_compressed_history_bytes_per_token_approx": (
                self.model_spec.sparse_attention.approximate_history_bytes_per_token(
                    self.model_spec.kv_cache_dtype, self.stage_layers
                ) if self.model_spec.sparse_attention is not None else 0
            ),
            "prefix_caching": self.prefix_caching,
            "prefix_snapshot_capacity_bytes": self.prefix_snapshot_capacity_bytes,
            "num_layers_per_rank": self.num_layers_per_rank,
        }


def stage_layer_range(total_layers: int, pp_size: int, pp_rank: int) -> range:
    """Layer indices held by pipeline stage ``pp_rank`` (contiguous, earlier stages take the remainder)."""
    start = sum(stage_layer_count(total_layers, pp_size, rank) for rank in range(pp_rank))
    return range(start, start + stage_layer_count(total_layers, pp_size, pp_rank))


def stage_layer_count(total_layers: int, pp_size: int, pp_rank: int) -> int:
    base = total_layers // pp_size
    remainder = total_layers % pp_size
    return base + (1 if pp_rank < remainder else 0)


def num_kv_heads(model: ModelSpec) -> int:
    return int(model.kv_cache_heads)


def local_kv_heads(kv_heads: int, tensor_parallel_size: int) -> int:
    """KV heads held by one TP rank; heads are replicated when kv_heads < tp."""
    if tensor_parallel_size <= kv_heads:
        if kv_heads % tensor_parallel_size != 0:
            raise ConfigurationError(
                f"KV heads {kv_heads} are not divisible by tensor_parallel_size "
                + f"{tensor_parallel_size}"
            )
        return kv_heads // tensor_parallel_size
    if tensor_parallel_size % kv_heads != 0:
        raise ConfigurationError(
            f"tensor_parallel_size {tensor_parallel_size} must be a multiple of KV heads "
            + f"{kv_heads} when replicating KV heads"
        )
    return 1
