"""Analytical MLA+MoE weight-only INT4 cost with explicit expert scales."""

from __future__ import annotations

import math
from typing import Any

from TokenSim.config.layers import FULL
from TokenSim.errors import ConfigurationError
from TokenSim.hardware.campaign_memory import HbfSramMemorySystem
from TokenSim.latency.operator_table import OperatorTableLatencyBackend


class MLAMoeInt4LatencyBackend(OperatorTableLatencyBackend):
    def __init__(self, **kwargs: Any) -> None:
        if kwargs.get("fallback") != "analytical_only":
            raise ConfigurationError("MLA INT4 MoE needs analytical-only costs until a matching kernel table exists")
        super().__init__(**kwargs)
        model = self.model
        if (not model.is_mla or not model.is_moe
                or model.module_dtype("routed_expert") != "int4_wo"
                or any(mixer != FULL for mixer in model.layer_mixers)
                or self.parallel_config.pipeline_parallel_size != 1
                or self.ep_enabled):
            raise ConfigurationError("INT4 MLA MoE first round needs all-full MLA, TP, PP1 and EP1")
        packed = [component for component in model.weight_components
                  if component.access_pattern == "routed_expert"
                  and component.dtype == "int4_wo" and component.scale_bytes]
        metadata = [component for component in model.weight_components
                    if component.access_pattern == "routed_expert"
                    and component.dtype == "int32"]
        if len(packed) != 1 or len(metadata) != 1:
            raise ConfigurationError("INT4 MLA MoE needs packed, scale and shape components")
        instances = self.moe_layers_local * model.moe.num_experts
        if instances < 1:
            raise ConfigurationError("INT4 MLA MoE needs explicit routed layers")
        packed_rank = packed[0].rank_stored_bytes(self.tp, 1)
        scale_rank = packed[0].scale_bytes / self.tp
        shape_rank = metadata[0].rank_stored_bytes(self.tp, 1)
        self.expert_packed_bytes_per_instance = (packed_rank - scale_rank) / instances
        self.expert_scale_bytes_per_instance = scale_rank / instances
        self.expert_shape_bytes_per_instance = shape_rank / instances
        self._step_int4_dequant_us = 0.0
        self._step_router_correction_us = 0.0
        self.internal_token_tile_limit: int | None = None
        self._int4_dequant_by_layer_bin: dict[int, tuple[float, ...]] = {}
        self._int4_active_by_layer_bin: dict[int, tuple[int, ...]] = {}
        self._int4_fragments_by_layer_bin: dict[int, tuple[int, ...]] = {}

    def _router_extra_us(self, tokens: int) -> float:
        # The pinned Kimi checkpoint stores a separate FP32 no-auxiliary-loss
        # score correction bias at every routed layer. The bias is applied
        # before synthetic top-k; no claim is made about the true route IDs.
        elements = tokens * self.model.moe.num_experts
        flops = elements * 2
        bytes_ = elements * 12
        efficiency = float(self.device.analytical.get("memory_efficiency", 0.85))
        layer_us = max(
            flops / (self.device.peak_compute_for("fp32").value * max(0.01, efficiency)),
            bytes_ / (self.device.memory_bandwidth_bytes_per_s.value * max(0.01, efficiency)),
        ) * 1e6
        self._step_work["flops"] += flops * self.moe_layers_local
        self._step_work["activation_bytes"] += bytes_ * self.moe_layers_local
        self._step_router_correction_us = layer_us * self.moe_layers_local
        self.stats.record("router_fp32_correction", "analytical")
        return layer_us

    def _moe_layers_stratified(self, requests) -> float:
        baseline_us = super()._moe_layers_stratified(requests)
        efficiency = float(self.device.analytical.get("memory_efficiency", 0.85))
        compute_peak = self.device.peak_compute_for("fp32").value * max(0.01, efficiency)
        memory_peak = self.device.memory_bandwidth_bytes_per_s.value * max(0.01, efficiency)
        workspace = int(self.device.analytical.get(
            "w4a16_dequant_workspace_bytes_per_stack", 0
        ))
        bins = (
            HbfSramMemorySystem._token_bins(
                requests,
                self.internal_token_tile_limit
                or sum(int(req.step_tokens) for req in requests),
            ) if workspace else ()
        )
        fragments_per_expert = (
            math.ceil(self.expert_packed_bytes_per_instance * 4 / workspace)
            if workspace else 0
        )
        extra_us = 0.0
        for layer, active in self._step_moe_union.items():
            if workspace:
                per_bin_active = []
                per_bin_us = []
                per_bin_fragments = []
                union: set[int] = set()
                for members, _ in bins:
                    selected: set[int] = set()
                    for req, count, position in members:
                        selected.update(self.expert_routing.synthetic_histogram_range(
                            req.id, position, count, layer,
                        ))
                    union.update(selected)
                    count = len(selected)
                    packed_bytes = count * self.expert_packed_bytes_per_instance
                    scale_bytes = count * self.expert_scale_bytes_per_instance
                    shape_bytes = count * self.expert_shape_bytes_per_instance
                    unpack_flops = packed_bytes * 4
                    bin_us = max(unpack_flops / compute_peak,
                                 scale_bytes / memory_peak) * 1e6
                    per_bin_active.append(count)
                    per_bin_us.append(bin_us)
                    per_bin_fragments.append(count * fragments_per_expert)
                    self._step_work["flops"] += unpack_flops
                    self._step_work["scale_bytes"] += scale_bytes
                    self._step_work["weight_bytes"] += shape_bytes
                    self._step_work["int4_w4a16_packed_consumed_bytes"] += packed_bytes
                    self._step_work["int4_w4a16_scale_consumed_bytes"] += scale_bytes
                    self._step_work["int4_w4a16_unpack_flops"] += unpack_flops
                    self._step_work["int4_w4a16_fragment_consumptions"] += (
                        count * fragments_per_expert
                    )
                if union != set(self.moe_expert_ids_by_layer[layer]):
                    raise ConfigurationError("whole-step and token-bin INT4 expert unions differ")
                layer_us = sum(per_bin_us)
                self._int4_dequant_by_layer_bin[layer] = tuple(per_bin_us)
                self._int4_active_by_layer_bin[layer] = tuple(per_bin_active)
                self._int4_fragments_by_layer_bin[layer] = tuple(per_bin_fragments)
            else:
                # Legacy whole-step analytical assumption remains for devices
                # without an explicit finite decoded-fragment workspace.
                scale_bytes = active * self.expert_scale_bytes_per_instance
                shape_bytes = active * self.expert_shape_bytes_per_instance
                logical_weights = active * self.expert_packed_bytes_per_instance * 2
                unpack_flops = logical_weights * 2
                layer_us = max(unpack_flops / compute_peak,
                               scale_bytes / memory_peak) * 1e6
                self._step_work["flops"] += unpack_flops
                self._step_work["scale_bytes"] += scale_bytes
                self._step_work["weight_bytes"] += shape_bytes
            self._step_moe_cost_us[layer] += layer_us
            extra_us += layer_us
        self._step_int4_dequant_us = extra_us
        if workspace:
            self.moe_stats.moe_compute_latency += extra_us * 1e-6
        self.stats.record("int4_weight_only_dequant", "analytical")
        return baseline_us + extra_us

    def estimate_step_latency(self, requests) -> float:
        self._int4_dequant_by_layer_bin = {}
        self._int4_active_by_layer_bin = {}
        self._int4_fragments_by_layer_bin = {}
        latency = super().estimate_step_latency(requests)
        if requests:
            for budget in self.last_step.get("layer_phase_budget_us", ()):
                layer = budget["layer"]
                budget["ffn_expert_dequant_us_by_bin"] = self._int4_dequant_by_layer_bin.get(layer, ())
                budget["ffn_expert_dequant_active_by_bin"] = self._int4_active_by_layer_bin.get(layer, ())
                budget["ffn_expert_dequant_fragments_by_bin"] = self._int4_fragments_by_layer_bin.get(layer, ())
            self.last_step["int4_weight_only_dequant_us"] = self._step_int4_dequant_us
            self.last_step["int4_weight_only_dequant_granularity"] = (
                "internal_token_bin_finite_fragment"
                if self._int4_dequant_by_layer_bin else "whole_step_union_unbounded_fragment"
            )
            self.last_step["router_fp32_correction_us"] = self._step_router_correction_us
            self.last_step["routed_expert_execution_dtype"] = "int4_wo"
            self.last_step["int4_scale_status"] = (
                "BF16_group32_scale_and_I32_shape_per_active_expert_grade_D_fused_dequant"
            )
            self.last_step["mla_kv_status"] = "compressed_576wide_BF16_latent_replicated_TP"
        return latency
