"""Source-shaped analytical costs for DeepSeek-style compressed sparse MoE.

No generic MLA or full-context attention table is substituted. Compressor,
indexer, local-window/selected-history attention and Hyper-Connections have
separate grade-D work estimates until the selected target has measurements.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Any

from TokenSim.config.layers import SLIDING
from TokenSim.errors import ConfigurationError
from TokenSim.latency.base import is_decode_step, step_kv_len, step_tokens
from TokenSim.latency.operator_table import OperatorTableLatencyBackend


class SparseAttentionLatencyBackend(OperatorTableLatencyBackend):
    def __init__(self, **kwargs: Any) -> None:
        if kwargs.get("fallback") != "analytical_only":
            raise ConfigurationError(
                "compressed sparse attention needs its own analytical costs; "
                "standard attention operator tables are not interchangeable"
            )
        super().__init__(**kwargs)
        if self.model.sparse_attention is None or self.parallel_config.pipeline_parallel_size != 1:
            raise ConfigurationError("sparse analytical path needs its own model and PP=1")
        if self.ep_enabled:
            raise ConfigurationError("first sparse research mapping is TP-only, EP=1")

    def _roof_us(self, *, flops: float, bytes_: float, dtype: str,
                 family: str, launches: float = 1.0,
                 traffic: str = "activation_bytes") -> float:
        params = self.device.analytical
        efficiency = float(params.get("attention_mfu", 0.45))
        bandwidth_efficiency = float(params.get("memory_efficiency", 0.85))
        compute_s = flops / max(1.0, self.device.peak_compute_for(dtype).value * efficiency)
        memory_s = bytes_ / max(1.0, self.device.memory_bandwidth_bytes_per_s.value
                                * bandwidth_efficiency)
        self._step_work["flops"] += flops
        self._step_work[traffic] += bytes_
        self.stats.record(family, "analytical")
        return (max(compute_s, memory_s) * 1e6
                + launches * float(params.get("kernel_launch_us", 4.0)))

    def _context_work(self, requests, ratio: int, *, indexer: bool) -> tuple[float, float, float]:
        """(attention flops, single-latent reads, indexer scoring flops)."""
        sparse = self.model.sparse_attention
        heads_local = math.ceil(self.model.num_attention_heads / self.tp)
        local_attention_flops = 0.0
        cache_reads = 0.0
        index_flops = 0.0

        def floor_prefix(tokens: int, divisor: int) -> int:
            groups, remaining = divmod(tokens, divisor)
            return divisor * groups * (groups - 1) // 2 + groups * (remaining + 1)

        def window_prefix(tokens: int) -> int:
            capped = min(tokens, sparse.window_size)
            return capped * (capped + 1) // 2 + max(0, tokens - capped) * sparse.window_size

        for req in requests:
            count = step_tokens(req)
            start = int(req.num_computed_tokens)
            end = start + count
            window_positions = window_prefix(end) - window_prefix(start)
            completed_positions = (floor_prefix(end, ratio) - floor_prefix(start, ratio)
                                   if ratio else 0)
            if indexer and ratio:
                cap_end = min(end, sparse.indexer_topk * ratio - 1)
                uncapped = (floor_prefix(cap_end, ratio) - floor_prefix(start, ratio)
                            if cap_end > start else 0)
                capped_count = max(0, end - max(start, sparse.indexer_topk * ratio - 1))
                selected_positions = uncapped + capped_count * sparse.indexer_topk
            else:
                selected_positions = completed_positions
            attended_positions = window_positions + selected_positions
            local_attention_flops += 4.0 * attended_positions * heads_local * self.model.head_dim
            cache_reads += attended_positions * sparse.compressed_dim * 2
            if indexer:
                index_flops += 2.0 * completed_positions * math.ceil(64 / self.tp) * sparse.indexer_dim
        return local_attention_flops, cache_reads, index_flops

    def estimate_step_latency(self, requests) -> float:
        if not requests:
            return 0.0
        sparse = self.model.sparse_attention
        self.stats.step_count += 1
        self._step_work = Counter()
        self._step_moe_union = {}
        self.moe_expert_ids_by_layer = {}
        self._step_moe_cost_us = {}
        tokens = sum(step_tokens(req) for req in requests)
        padded = self._padded_tokens(tokens)
        decode_kvs = [step_kv_len(req) for req in requests if is_decode_step(req)]
        sampling = sum(1 for req in requests if is_decode_step(req) or
                       (int(req.num_computed_tokens) + step_tokens(req) >= req.context_len))
        h = self.model.hidden_size
        q_local = math.ceil(self.model.num_attention_heads / self.tp) * self.model.head_dim
        index_q_local = math.ceil(64 / self.tp) * sparse.indexer_dim
        shared_width = (self.model.shared_expert_width
                        if self.model.shared_expert_tp_partition == "replicated"
                        else math.ceil(self.model.shared_expert_width / self.tp))
        moe_us = self._moe_layers_stratified(requests)
        budgets = []
        category = Counter()
        for layer, ratio in enumerate(sparse.compress_ratios):
            # Source: wq_a, wq_b, wkv and q/kv norm precede the sparse kernel.
            pre_gemm = (
                self._gemm(padded, sparse.q_lora_rank, h, dtype="fp8_block")
                + self._gemm(padded, q_local, sparse.q_lora_rank, dtype="fp8_block")
                + self._gemm(padded, sparse.compressed_dim, h, dtype="fp8_block")
            )
            pre_norm = (self._elementwise("rmsnorm", padded, sparse.q_lora_rank)
                        + self._elementwise("rmsnorm", padded, sparse.compressed_dim))
            pre_quant_us = self._roof_us(
                flops=padded * h * 6,
                bytes_=padded * h * 2 * 3,
                dtype="fp32", family="activation_fp8_quant", launches=1,
            )
            hc_flops = 2.0 * padded * (
                (2 + sparse.hyperconnection_streams) * sparse.hyperconnection_streams
                * sparse.hyperconnection_streams * h
                + sparse.sinkhorn_iterations * sparse.hyperconnection_streams ** 3
                + sparse.hyperconnection_streams ** 2 * h
            )
            hc_us = self._roof_us(
                flops=hc_flops, bytes_=padded * sparse.hyperconnection_streams * h * 4,
                dtype="fp32", family="hyperconnection", launches=2,
            )
            mixer_pre = pre_gemm + pre_norm + pre_quant_us + hc_us / 2
            category["gemm"] += pre_gemm
            category["elementwise"] += pre_norm
            category["hyperconnection"] += hc_us
            category["conversion"] += pre_quant_us

            compressor_us = 0.0
            indexer_us = 0.0
            if ratio:
                copies = 2 if layer in sparse.indexer_layers else 1
                compressor_us = (
                    2 * self._gemm(padded, copies * sparse.compressed_dim, h, dtype="fp32")
                    + self._roof_us(
                        flops=padded * ratio * copies * sparse.compressed_dim * 6,
                        bytes_=padded * ratio * copies * sparse.compressed_dim * 4,
                        dtype="fp32", family="sparse_compressor", launches=2,
                        traffic="state_bytes",
                    )
                )
                if layer in sparse.indexer_layers:
                    _, _, index_flops = self._context_work(requests, ratio, indexer=True)
                    indexer_us = (
                        self._gemm(padded, index_q_local, sparse.q_lora_rank,
                                   dtype="fp8_block")
                        + self._gemm(padded, math.ceil(64 / self.tp), h, dtype="bf16")
                        + 2 * self._gemm(padded, 2 * sparse.indexer_dim, h, dtype="fp32")
                        + self._roof_us(
                            flops=index_flops + padded * sparse.indexer_topk * 16,
                            bytes_=index_flops / max(1, 2 * math.ceil(64 / self.tp)
                                                     * sparse.indexer_dim) * sparse.indexer_dim * 2,
                            dtype="nvfp4", family="sparse_indexer", launches=3,
                            traffic="kv_bytes",
                        )
                    )
            category["sparse_compressor"] += compressor_us
            category["sparse_indexer"] += indexer_us

            flops, kv_bytes, _ = self._context_work(
                requests, ratio, indexer=layer in sparse.indexer_layers
            )
            mixer_core = self._roof_us(
                flops=flops, bytes_=kv_bytes, dtype="bf16",
                family="compressed_sparse_attention", launches=1,
                traffic="kv_bytes",
            )
            category["attention"] += mixer_core
            # Source: grouped wo_a then row-parallel wo_b.
            post_gemm = (
                self._gemm(padded, math.ceil(sparse.o_groups * sparse.o_lora_rank / self.tp),
                           self.model.num_attention_heads * self.model.head_dim // sparse.o_groups,
                           dtype="bf16")
                + self._gemm(padded, h,
                             math.ceil(sparse.o_groups * sparse.o_lora_rank / self.tp),
                             dtype="fp8_block")
            )
            category["gemm"] += post_gemm
            mixer_post = post_gemm

            router_gemm = self._gemm(padded, self.model.moe.num_experts, h, dtype="fp32")
            router_elem = self._roof_us(
                flops=padded * self.model.moe.num_experts * 8,
                bytes_=padded * self.model.moe.num_experts * 4,
                dtype="fp32", family="moe_router", launches=1,
            )
            if layer < sparse.hash_router_layers:
                self._step_work["weight_bytes"] += padded * self.model.moe.num_experts_per_tok * 8
            category["gemm"] += router_gemm
            category["elementwise"] += router_elem
            ffn_router = router_gemm + router_elem + hc_us / 2
            expert_quant_us = self._roof_us(
                flops=padded * self.model.moe.num_experts_per_tok * h * 4,
                bytes_=padded * self.model.moe.num_experts_per_tok * h * 2,
                dtype="fp32", family="fp4_activation_pack", launches=1,
            )
            category["conversion"] += expert_quant_us
            shared = (
                self._gemm(padded, self.model.ffn_projection_count * shared_width,
                           h, dtype="fp8_block")
                + self._gemm(padded, h, shared_width, dtype="fp8_block")
                + self._elementwise("swiglu", padded, shared_width)
            )
            category["shared_expert"] += shared
            budgets.append({
                "layer": layer, "mixer_kind": "compressed_sparse_attention", "ffn_kind": "moe",
                "mixer_pre_us": mixer_pre,
                "compressor_us": compressor_us,
                "indexer_us": indexer_us,
                "mixer_core_us": mixer_core,
                "mixer_post_us": mixer_post,
                "mixer_comm_us": 0.0,
                "ffn_router_us": ffn_router,
                "ffn_expert_us": self._step_moe_cost_us[layer] + expert_quant_us,
                "ffn_shared_us": shared,
                "ffn_comm_us": 0.0,
            })
        category["moe"] = moe_us
        routed = next(component for component in self.model.weight_components
                      if component.access_pattern == "routed_expert")
        routed_scale_per_expert_rank = (
            routed.scale_bytes / (self.model.num_layers * self.model.moe.num_experts * self.tp)
        )
        fixed_scale_rank = sum(
            component.scale_bytes / (self.tp if component.tp_partition == "sharded" else 1)
            for component in self.model.weight_components
            if component.access_pattern != "routed_expert"
        )
        self._step_work["scale_bytes"] = round(
            fixed_scale_rank
            + sum(active * routed_scale_per_expert_rank
                  for active in self._step_moe_union.values())
        )

        lm_head = (
            self._gemm(max(1, sampling), self.vocab_local, h, dtype="bf16")
            + self._elementwise("rmsnorm", max(1, sampling), h)
            + self._roof_us(flops=max(1, sampling) * sparse.hyperconnection_streams * h * 8,
                            bytes_=max(1, sampling) * sparse.hyperconnection_streams * h * 4,
                            dtype="fp32", family="hyperconnection_head")
        )
        comm_s = self._communication(padded, 0)
        comm_us = comm_s * 1e6
        collectives = self.mixer_layers_local + self.moe_layers_local
        per_collective = comm_us / collectives if collectives else 0.0
        for row in budgets:
            row["mixer_comm_us"] = per_collective
            row["ffn_comm_us"] = per_collective
        category["lm_head"] = lm_head
        category["comm"] = comm_us
        overhead_us = self.device.step_overhead_us.value
        category["overhead"] = overhead_us
        phase_keys = (
            "mixer_pre_us", "compressor_us", "indexer_us", "mixer_core_us",
            "mixer_post_us", "mixer_comm_us", "ffn_router_us", "ffn_expert_us",
            "ffn_shared_us", "ffn_comm_us",
        )
        total_us = sum(sum(row[key] for key in phase_keys) for row in budgets) + lm_head + overhead_us
        latency_s = total_us * 1e-6
        self._step_components = dict(category)
        for key, value in category.items():
            self.stats.record_component(key, value * 1e-6)
        self.stats.mixer_seconds[SLIDING] += sum(row["mixer_core_us"] for row in budgets) * 1e-6
        self.stats.busy_seconds += latency_s
        self.stats.work_totals.update(self._step_work)
        energy = self._step_energy(latency_s)
        self.last_step = {
            "tokens": tokens,
            "prefill_tokens": tokens - len(decode_kvs),
            "decode_tokens": len(decode_kvs),
            "context_chunks": sum(not is_decode_step(req) for req in requests),
            "decode_contexts": decode_kvs,
            "components_us": dict(category),
            "layer_phase_budget_us": budgets,
            "step_overhead_budget_us": overhead_us,
            "lm_head_budget_us": lm_head,
            "moe_expert_union_per_layer": {
                str(layer): count for layer, count in self._step_moe_union.items()
            },
            "sparse_access_source": "pinned_v4_structure_analytical_synthetic_index_and_hash",
            "sparse_selection_policy": sparse.selection_policy,
            "conversion_status": "grade_D_dynamic_FP8_activation_quant_FP4_pack_BF16_to_FP32_compressor_in_gemm_proxy",
            "sparse_history_bytes_per_token_approx": sparse.approximate_history_bytes_per_token(
                self.model.kv_cache_dtype
            ),
            "energy_j": energy,
            **{key: float(value) for key, value in self._step_work.items()},
        }
        return latency_s
