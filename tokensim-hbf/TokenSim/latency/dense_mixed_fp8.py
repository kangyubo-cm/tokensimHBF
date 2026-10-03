"""Analytical dense GQA with per-layer FP8/BF16 FFN and F32 scales."""

from __future__ import annotations

from typing import Any

from TokenSim.config.layers import FULL
from TokenSim.errors import ConfigurationError
from TokenSim.latency.operator_table import OperatorTableLatencyBackend


class DenseMixedFP8LatencyBackend(OperatorTableLatencyBackend):
    def __init__(self, **kwargs: Any) -> None:
        if kwargs.get("fallback") != "analytical_only":
            raise ConfigurationError("mixed FP8 dense profile needs analytical-only costs until matching tables exist")
        super().__init__(**kwargs)
        model = self.model
        if (model.is_moe or model.is_mla or not model.dense_ffn_dtypes
                or "fp8_block" not in model.dense_ffn_dtypes
                or any(mixer != FULL for mixer in model.layer_mixers)
                or self.parallel_config.pipeline_parallel_size != 1):
            raise ConfigurationError("mixed FP8 dense backend needs all-full attention and explicit FFN dtypes")
        scales = [component for component in model.weight_components
                  if component.access_stage == "dense_ffn"
                  and component.access_pattern == "quant_scale"
                  and component.dtype == "fp32"]
        if not scales:
            raise ConfigurationError("mixed FP8 dense backend needs explicit F32 scale components")
        self.fp8_ffn_layer_count = model.dense_ffn_dtypes.count("fp8_block")
        fp8_layers = {
            layer for layer in range(model.num_layers)
            if model.dense_ffn_dtype(layer) == "fp8_block"
        }
        if any(set(component.layer_indices) != fp8_layers for component in scales):
            raise ConfigurationError("FP8 scale component layers differ from FFN compute layers")
        self.fp8_scale_bytes_per_layer_rank = sum(
            component.rank_stored_bytes(self.tp, 1) for component in scales
        ) / self.fp8_ffn_layer_count
        self._step_fp8_conversion_us = 0.0

    def _dense_ffn_extra_us(self, tokens: int, dtype: str, layer_count: int) -> float:
        if dtype != "fp8_block":
            return 0.0
        # FBGEMM-FP8 checkpoint stores one F32 scale per output channel.
        # Runtime activation packing is a disclosed grade-D fused proxy;
        # neither an all-FP8 model nor a measured B200 kernel is implied.
        scale_bytes = self.fp8_scale_bytes_per_layer_rank
        local_inter = self.inter_local
        elements = tokens * (2 * self.model.hidden_size + local_inter)
        conversion_flops = elements * 4
        conversion_bytes = elements * 3  # BF16 read plus FP8 packed write
        efficiency = float(self.device.analytical.get("memory_efficiency", 0.85))
        efficiency = max(0.01, efficiency)
        per_layer_us = max(
            conversion_flops / (self.device.peak_compute_for("fp32").value * efficiency),
            (conversion_bytes + scale_bytes)
            / (self.device.memory_bandwidth_bytes_per_s.value * efficiency),
        ) * 1e6
        self._step_work["flops"] += conversion_flops * layer_count
        self._step_work["activation_bytes"] += conversion_bytes * layer_count
        self._step_work["scale_bytes"] += scale_bytes * layer_count
        self._step_fp8_conversion_us += per_layer_us * layer_count
        self.stats.record("fbgemm_fp8_activation_pack", "analytical")
        return per_layer_us

    def estimate_step_latency(self, requests) -> float:
        self._step_fp8_conversion_us = 0.0
        latency = super().estimate_step_latency(requests)
        if requests:
            self.last_step["fp8_ffn_activation_pack_us"] = self._step_fp8_conversion_us
            self.last_step["fp8_scale_status"] = (
                "F32_per_output_channel_scales_grade_D_fused_activation_pack"
            )
            self.last_step["dense_ffn_execution_dtypes"] = list(self.model.dense_ffn_dtypes)
        return latency
