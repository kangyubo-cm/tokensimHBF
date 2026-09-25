"""Finite HBF/near-cache execution for explicit dense full-attention weights."""

from __future__ import annotations

import math

from TokenSim.config.layers import FULL
from TokenSim.hardware.device import dtype_bytes
from TokenSim.errors import ConfigurationError, WorkspaceInfeasibleError
from TokenSim.hardware.hybrid_moe_memory import HybridMoeMemorySystem


class DenseAttentionMemorySystem(HybridMoeMemorySystem):
    def __init__(self, profile, model, device, *, tensor_parallel_size: int,
                 tp_rank: int) -> None:
        if (model.is_moe or model.is_mla or model.sparse_attention is not None
                or any(mixer != FULL for mixer in model.layer_mixers)
                or not model.weight_components):
            raise ConfigurationError("finite dense HBF needs all-full GQA/MHA and explicit weights")
        super().__init__(
            profile, model, device, tensor_parallel_size=tensor_parallel_size,
            tp_rank=tp_rank, _dense_attention_path=True,
        )
        # Dense FFN gate/up outputs are column-parallel local tensors, and
        # the down projection returns one full-hidden output. Keep this
        # temporary consistent with the local GEMM shapes priced by the
        # backend; the TP1 GDN base class historically used global FFN width.
        local_intermediate = math.ceil(model.intermediate_size / tensor_parallel_size)
        ffn_temporary = model.ffn_projection_count * local_intermediate + model.hidden_size
        self.activation_workspace_bytes_per_token = math.ceil(
            (2 * model.hidden_size + ffn_temporary) * dtype_bytes(model.activation_dtype)
        )
        # The source's FP8 gate/up/down scales are stored separately. Reserve
        # one finite near-memory buffer large enough for all scales used by a
        # single layer; the weight cache itself remains LRU and may evict its
        # source scale tiles after the buffer is populated.
        maximum = 0
        for layer in range(model.num_layers):
            if model.dense_ffn_dtype(layer) != "fp8_block":
                continue
            per_stack = [0] * profile.stacks
            for tensor_class, tiles in self.fixed_weight_groups[layer].get("dense_ffn", ()):
                if tensor_class == "quant_scale":
                    for stack, _, size in tiles:
                        per_stack[stack] += size
            if not any(per_stack):
                raise ConfigurationError("FP8 dense layer lacks resident F32 scale tiles")
            maximum = max(maximum, *per_stack)
        self.scale_workspace_bytes_per_stack = maximum
        self._extra_workspace_bytes_per_stack += maximum
        self._current_workspace_bytes_per_stack += maximum
        self.stats["scale_workspace_reserved_bytes_per_stack"] = maximum
        self.stats["logical_fp8_scale_buffer_fill_bytes"] = 0

    def _run_fixed_stage(self, layer: int, stage: str,
                         cursor: float, budget_s: float) -> float:
        if stage != "dense_ffn" or self.model.dense_ffn_dtype(layer) != "fp8_block":
            return super()._run_fixed_stage(layer, stage, cursor, budget_s)
        groups = self.fixed_weight_groups[layer].get(stage, ())
        scale_groups = [(kind, tiles) for kind, tiles in groups if kind == "quant_scale"]
        weight_groups = [(kind, tiles) for kind, tiles in groups if kind != "quant_scale"]
        per_stack = [0] * self.profile.stacks
        for _, tiles in scale_groups:
            for stack, _, size in tiles:
                per_stack[stack] += size
        if max(per_stack, default=0) > self.scale_workspace_bytes_per_stack:
            raise WorkspaceInfeasibleError("FP8 scale set exceeds reserved finite buffer")
        if not weight_groups or not scale_groups:
            raise ConfigurationError("FP8 dense stage needs both weight and scale tiles")
        # Populate the finite scale buffer before consuming any weight wave.
        # Actual cache hits/misses are delegated to FiniteLRUCache on every
        # stage invocation; there is no cross-step 'seen' shortcut.
        for _, tiles in scale_groups:
            for offset in range(0, len(tiles), self.profile.stacks):
                wave = tiles[offset:offset + self.profile.stacks]
                cursor = self._fetch_weight_wave(wave, cursor, tensor_class="quant_scale")
                amount = sum(size for _, _, size in wave)
                cursor = self._consume_phase(
                    cursor, 0.0, "quant_scale_buffer", read_bytes=amount,
                )
                self.stats["logical_fp8_scale_buffer_fill_bytes"] += amount
        total_weight = sum(size for _, tiles in weight_groups
                           for _, _, size in tiles)
        consumed = 0
        charged_s = 0.0
        for kind, tiles in weight_groups:
            for offset in range(0, len(tiles), self.profile.stacks):
                wave = tiles[offset:offset + self.profile.stacks]
                cursor = self._fetch_weight_wave(wave, cursor, tensor_class=kind)
                amount = sum(size for _, _, size in wave)
                consumed += amount
                share = (budget_s - charged_s if consumed == total_weight
                         else budget_s * amount / total_weight)
                cursor = self._consume_phase(
                    cursor, share, kind, read_bytes=amount,
                )
                charged_s += share
        return cursor

    def residency_ledger(self, rank_id: int) -> dict:
        ledger = super().residency_ledger(rank_id)
        ledger["scale_workspace_reserved_bytes_per_stack"] = (
            self.scale_workspace_bytes_per_stack
        )
        for stack in range(self.profile.stacks):
            ledger["rows"].append({
                "rank_id": rank_id, "tp_rank": self.tp_rank,
                "tensor_class": "quant_scale_workspace",
                "tensor": f"stack_{stack}_fp8_layer_scale_buffer",
                "rank_reserved_bytes_per_stack": self.scale_workspace_bytes_per_stack,
                "cache_tier": ("hbm_workspace" if self.profile.mode in {"h3_hbm_hbf", "hbm_ssd"}
                               else "controller_sram"),
                "live_interval": "one_FP8_dense_layer_weight_waves",
                "dirty_writeback": "none",
                "source_id": "m8-f32-scale-layout-research", "evidence_grade": "D",
            })
        return ledger
