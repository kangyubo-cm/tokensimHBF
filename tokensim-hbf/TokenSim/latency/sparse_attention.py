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
from TokenSim.hardware.campaign_memory import HbfSramMemorySystem
from TokenSim.operator_data.sparse_work import sparse_range_work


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
        if (self.model.sparse_attention.kv_source_layers
                or self.model.sparse_attention.encoder_layers) and type(self) is SparseAttentionLatencyBackend:
            raise ConfigurationError(
                "source-owned CED/CSA2 sparse attention needs its separate M6 runtime"
            )
        if self.ep_enabled:
            raise ConfigurationError("first sparse research mapping is TP-only, EP=1")
        self.internal_token_tile_limit: int | None = None
        self.score_stack_count = 8  # first-round default; worker sets actual profile stacks
        self.score_comm_schedule: dict[tuple[int, int, int, int, int, int], float] = {}
        self._w4a16_dequant_us = 0.0
        self._indexer_fp4_unpack_us = 0.0
        self._indexer_fp4_unpack_vectors = 0
        self._indexer_fp4_unpack_subtiles = 0
        self._w4a16_packed_per_expert = 0.0
        self._w4a16_scale_per_expert = 0.0
        self._w4a16_dequant_by_layer_bin: dict[int, tuple[float, ...]] = {}
        self._w4a16_active_by_layer_bin: dict[int, tuple[int, ...]] = {}
        self._w4a16_fragments_by_layer_bin: dict[int, tuple[int, ...]] = {}
        if self._routed_expert_execution_dtype() == "nvfp4_wo":
            if int(self.device.analytical.get("w4a16_dequant_workspace_bytes_per_stack", 0)) <= 0:
                raise ConfigurationError("FP4 weight-only execution needs finite decoded-fragment workspace")
            packed = [part for part in self.model.weight_components
                      if part.access_pattern == "routed_expert"
                      and part.dtype == "nvfp4" and part.scale_bytes > 0]
            if len(packed) != 1 or packed[0].tp_partition != "sharded":
                raise ConfigurationError(
                    "FP4 weight-only execution needs one packed, TP-sharded expert/scale component"
                )
            instances = self.moe_layers_local * self.model.moe.num_experts
            if instances < 1:
                raise ConfigurationError("FP4 weight-only execution needs routed experts")
            scale_rank = packed[0].scale_bytes / self.tp
            packed_rank = packed[0].rank_stored_bytes(self.tp, 1) - scale_rank
            self._w4a16_packed_per_expert = packed_rank / instances
            self._w4a16_scale_per_expert = scale_rank / instances

    def _routed_expert_execution_dtype(self) -> str:
        source = self.model.module_dtype("routed_expert")
        if source == "nvfp4_a8" and "nvfp4" not in self.device.peak_compute:
            return "nvfp4_wo"
        return source

    def _moe_layers_stratified(self, requests) -> float:
        baseline_us = super()._moe_layers_stratified(requests)
        if self._routed_expert_execution_dtype() != "nvfp4_wo":
            return baseline_us
        efficiency = max(0.01, float(self.device.analytical.get("memory_efficiency", 0.8)))
        fp32_peak = self.device.peak_compute_for("fp32").value * efficiency
        memory_peak = self.device.memory_bandwidth_bytes_per_s.value * efficiency
        fragment_bytes = int(self.device.analytical["w4a16_dequant_workspace_bytes_per_stack"])
        limit = self.internal_token_tile_limit or sum(step_tokens(req) for req in requests)
        bins = HbfSramMemorySystem._token_bins(requests, limit)
        extra_us = 0.0
        fragments_per_expert = math.ceil(
            self._w4a16_packed_per_expert * 4 / fragment_bytes
        )
        for layer in self._step_moe_union:
            by_bin_us = []
            by_bin_active = []
            by_bin_fragments = []
            whole_union: set[int] = set()
            for members, _ in bins:
                active: set[int] = set()
                for req, count, position in members:
                    active.update(self.expert_routing.synthetic_histogram_for_range(
                        req, position, count, layer,
                    ))
                whole_union.update(active)
                count = len(active)
                packed_bytes = count * self._w4a16_packed_per_expert
                scale_bytes = count * self._w4a16_scale_per_expert
                unpack_flops = packed_bytes * 2 * 2
                bin_us = max(unpack_flops / fp32_peak,
                             scale_bytes / memory_peak) * 1e6
                by_bin_us.append(bin_us)
                by_bin_active.append(count)
                by_bin_fragments.append(count * fragments_per_expert)
                self._step_work["flops"] += unpack_flops
                self._step_work["fp4_w4a16_unpack_flops"] += unpack_flops
                self._step_work["fp4_w4a16_packed_consumed_bytes"] += packed_bytes
                self._step_work["fp4_w4a16_scale_consumed_bytes"] += scale_bytes
                self._step_work["fp4_w4a16_fragment_consumptions"] += (
                    count * fragments_per_expert
                )
            if whole_union != set(self.moe_expert_ids_by_layer[layer]):
                raise ConfigurationError("whole-step and token-bin expert unions differ")
            layer_us = sum(by_bin_us)
            self._step_moe_cost_us[layer] += layer_us
            self._w4a16_dequant_by_layer_bin[layer] = tuple(by_bin_us)
            self._w4a16_active_by_layer_bin[layer] = tuple(by_bin_active)
            self._w4a16_fragments_by_layer_bin[layer] = tuple(by_bin_fragments)
            extra_us += layer_us
        self._w4a16_dequant_us = extra_us
        self.moe_stats.moe_compute_latency += extra_us * 1e-6
        self.stats.record("fp4_weight_only_dequant", "analytical")
        return baseline_us + extra_us

    def _communication(self, tokens: int, moe_comm_bytes: int) -> float:
        """Source RowParallelLinear/MoE cast their reduction tensors to FP32."""
        if self.communicator is None or self.tp <= 1:
            return 0.0
        self.communicator.record_tp_shard()
        payload = int(tokens * self.model.hidden_size * 4)
        count = self.mixer_layers_local + self.moe_layers_local
        latency = self.communicator.estimate_tp_collective(payload, count=count)
        self._step_work["comm_bytes"] += payload * count
        return latency

    def _ranges_for(self, requests):
        limit = self.internal_token_tile_limit or sum(step_tokens(req) for req in requests)
        return [member for members, _ in HbfSramMemorySystem._token_bins(requests, limit)
                for member in members]

    def _score_subtiles(self, start: int, count: int, ratio: int):
        groups = (start + count) // ratio
        if not groups:
            return ()
        sparse = self.model.sparse_attention
        capacity = sparse.score_workspace_bytes_per_stack * self.score_stack_count
        per_query = self._score_bytes_per_query(groups)
        if per_query > capacity:
            raise ConfigurationError(
                f"one indexer score/top-k query needs {per_query} B, "
                f"but bounded workspace has {capacity} B"
            )
        limit = max(1, capacity // per_query)
        return tuple((start + offset, min(limit, count - offset), groups)
                     for offset in range(0, count, limit))

    def _score_bytes_per_query(self, groups: int) -> int:
        sparse = self.model.sparse_attention
        return groups * 2 + sparse.indexer_topk * (2 + 4)

    def _index_score_payload_bytes(self, requests, ratio: int) -> int:
        # Indexer scores are BF16 in the reference: unlike row-parallel GEMM,
        # no .float() occurs before dist.all_reduce(index_score). The source
        # all-reduces the full q_len x completed-group score matrix before
        # causal masking/top-k, even for prefill.
        return int(sum(count * ((start + count) // ratio) * 2
                       for _, count, start in self._ranges_for(requests)))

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

    def _context_parts(self, requests, ratio: int, *, indexer: bool,
                       selected_indexed: bool | None = None) -> tuple[float, float, float, float, float]:
        """Causal window/selected work and the source's dense index score work."""
        sparse = self.model.sparse_attention
        heads_local = math.ceil(self.model.num_attention_heads / self.tp)
        window_flops = selected_flops = 0.0
        window_reads = selected_reads = 0.0
        index_flops = 0.0

        for _, count, start in self._ranges_for(requests):
            work = sparse_range_work(
                start, count, ratio=ratio, window=sparse.window_size,
                topk=sparse.indexer_topk,
                indexed=indexer if selected_indexed is None else selected_indexed,
            )
            window_flops += 4.0 * work.window_positions * heads_local * self.model.head_dim
            selected_flops += 4.0 * work.selected_positions * heads_local * self.model.head_dim
            window_reads += work.window_positions * (
                sparse.window_entry_bytes or sparse.compressed_dim * 2
            )
            selected_reads += work.selected_positions * (
                sparse.compressed_entry_bytes or sparse.compressed_dim * 2
            )
            if indexer:
                index_flops += (2.0 * work.score_cells
                                * math.ceil(sparse.index_n_heads / self.tp)
                                * sparse.indexer_dim)
        return window_flops, window_reads, selected_flops, selected_reads, index_flops

    def _context_work(self, requests, ratio: int, *, indexer: bool) -> tuple[float, float, float]:
        window_flops, window_reads, selected_flops, selected_reads, index_flops = (
            self._context_parts(requests, ratio, indexer=indexer)
        )
        return window_flops + selected_flops, window_reads + selected_reads, index_flops

    def _engram_budget(self, layer: int, padded: int, tokens: int) -> tuple[float, float, float]:
        return 0.0, 0.0, 0.0

    def estimate_step_latency(self, requests) -> float:
        if not requests:
            return 0.0
        sparse = self.model.sparse_attention
        source_owned = bool(sparse.kv_source_layers)
        kv_sources = set(sparse.actual_kv_source_layers)
        index_key_sources = set(sparse.actual_index_cache_source_layers)
        self.stats.step_count += 1
        self._step_work = Counter()
        self._step_moe_union = {}
        self.moe_expert_ids_by_layer = {}
        self._step_moe_cost_us = {}
        self.score_comm_schedule = {}
        self._w4a16_dequant_us = 0.0
        self._indexer_fp4_unpack_us = 0.0
        self._indexer_fp4_unpack_vectors = 0
        self._indexer_fp4_unpack_subtiles = 0
        self._w4a16_dequant_by_layer_bin = {}
        self._w4a16_active_by_layer_bin = {}
        self._w4a16_fragments_by_layer_bin = {}
        indexer_comm_us_total = 0.0
        engram_comm_us_total = 0.0
        indexer_score_subtiles = 0
        tokens = sum(step_tokens(req) for req in requests)
        padded = self._padded_tokens(tokens)
        decode_kvs = [step_kv_len(req) for req in requests if is_decode_step(req)]
        sampling = sum(1 for req in requests if is_decode_step(req) or
                       (int(req.num_computed_tokens) + step_tokens(req) >= req.context_len))
        h = self.model.hidden_size
        q_local = math.ceil(self.model.num_attention_heads / self.tp) * self.model.head_dim
        index_q_local = math.ceil(sparse.index_n_heads / self.tp) * sparse.indexer_dim
        shared_width = (self.model.shared_expert_width
                        if self.model.shared_expert_tp_partition == "replicated"
                        else math.ceil(self.model.shared_expert_width / self.tp))
        # The helper removes its caller's layer multiplier when accounting
        # each explicit MoE layer. Match the generic composition caller so
        # 43 layers of FLOPs/bytes do not collapse to one layer of work.
        with self._scaled(self.moe_layers_local):
            moe_us = self._moe_layers_stratified(requests)
        budgets = []
        category = Counter()
        for layer, ratio in enumerate(sparse.compress_ratios):
            engram_dequant_us, engram_us, engram_comm_us = self._engram_budget(
                layer, padded, tokens
            )
            category["engram"] += engram_dequant_us + engram_us
            engram_comm_us_total += engram_comm_us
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

            compressor_projection_us = compressor_pool_us = compressor_quant_us = 0.0
            indexer_projection_us = indexer_key_us = indexer_pool_us = 0.0
            indexer_score_us = indexer_topk_us = 0.0
            candidate_select_us = candidate_mask_us = 0.0
            indexer_comm_us = 0.0
            if ratio:
                kv_owner = layer in kv_sources
                index_source = layer in sparse.indexer_layers
                index_key_owner = layer in index_key_sources
                completed_groups = sum(
                    sparse_range_work(start, count, ratio=ratio,
                                      window=sparse.window_size,
                                      topk=sparse.indexer_topk,
                                      indexed=index_source).completed_groups
                    for _, count, start in self._ranges_for(requests)
                ) if kv_owner else 0
                copies = 2 if index_source and not source_owned else 1
                if kv_owner:
                    compressor_projection_us = (
                        2 * self._gemm(padded, sparse.compressed_dim, h, dtype="fp32")
                        if source_owned and ratio > 1 else
                        self._gemm(padded, sparse.compressed_dim, h, dtype="bf16")
                        if source_owned else
                        2 * self._gemm(padded, copies * sparse.compressed_dim, h, dtype="fp32")
                    )
                if completed_groups and (ratio > 1 or not source_owned):
                    compressor_pool_us = self._roof_us(
                        flops=completed_groups * ratio * copies * sparse.compressed_dim * 6,
                        bytes_=completed_groups * 2 * (copies * ratio)
                                * (copies * sparse.compressed_dim) * 4,
                        dtype="fp32", family="sparse_compressor_pool", launches=2,
                        traffic="state_bytes",
                    ) + self._elementwise("rmsnorm", completed_groups, sparse.compressed_dim)
                elif completed_groups and source_owned:
                    # The ratio-1 source still normalizes every completed
                    # BF16 latent before its index key is projected.
                    compressor_pool_us = self._elementwise(
                        "rmsnorm", completed_groups, sparse.compressed_dim
                    )
                if source_owned and completed_groups:
                    compressor_quant_us = self._roof_us(
                        flops=completed_groups * sparse.compressed_dim * 6,
                        bytes_=completed_groups * (
                            sparse.compressed_dim * 2 + sparse.compressed_entry_bytes
                        ),
                        dtype="fp32", family="ced_main_latent_fp4_pack", launches=1,
                        traffic="kv_bytes",
                    )
                if index_source:
                    (_, _, selected_flops, _, index_flops) = self._context_parts(
                        requests, ratio, indexer=True, selected_indexed=True
                    )
                    score_cells = round(index_flops / max(1, 2 * math.ceil(sparse.index_n_heads / self.tp)
                                                         * sparse.indexer_dim))
                    score_tiles = [
                        (req.id, start, count, substart, subcount, groups)
                        for req, count, start in self._ranges_for(requests)
                        for substart, subcount, groups in self._score_subtiles(start, count, ratio)
                    ]
                    indexer_score_subtiles += len(score_tiles)
                    if not source_owned or score_cells:
                        indexer_projection_us = (
                            self._gemm(padded, index_q_local, sparse.q_lora_rank,
                                       dtype="fp8_block")
                            + self._gemm(padded, math.ceil(sparse.index_n_heads / self.tp),
                                         h, dtype="bf16")
                        )
                    if source_owned:
                        if index_key_owner and completed_groups:
                            indexer_key_us = (
                                self._gemm(completed_groups, sparse.indexer_dim,
                                           sparse.compressed_dim, dtype="bf16")
                                + self._elementwise("rmsnorm", completed_groups,
                                                    sparse.indexer_dim)
                                + self._roof_us(
                                    flops=completed_groups * sparse.indexer_dim * 6,
                                    bytes_=completed_groups * (
                                        sparse.indexer_dim * 2
                                        + sparse.indexer_entry_bytes
                                    ), dtype="fp32", family="ced_index_key_fp4_pack",
                                    launches=1, traffic="kv_bytes",
                                )
                            )
                    else:
                        indexer_projection_us += 2 * self._gemm(
                            padded, 2 * sparse.indexer_dim, h, dtype="fp32"
                        )
                    if completed_groups and not source_owned:
                        indexer_pool_us = self._roof_us(
                            flops=completed_groups * ratio * 2 * sparse.indexer_dim * 6,
                            bytes_=completed_groups * 2 * (2 * ratio)
                                    * (2 * sparse.indexer_dim) * 4,
                            dtype="fp32", family="sparse_indexer_pool", launches=2,
                            traffic="state_bytes",
                        )
                    if index_flops:
                        score_dtype = (
                            "bf16" if "nvfp4" not in self.device.peak_compute
                            else "nvfp4"
                        )
                        indexer_score_us = self._roof_us(
                            flops=index_flops,
                            bytes_=score_cells * (
                                sparse.indexer_entry_bytes or sparse.indexer_dim * 2
                            ),
                            dtype=score_dtype, family="sparse_indexer_score",
                            launches=len(score_tiles),
                            traffic="kv_bytes",
                        )
                        packed_index_key = bool(
                            sparse.indexer_entry_bytes
                            and sparse.indexer_entry_bytes < sparse.indexer_dim * 2
                        )
                        if score_dtype == "bf16" and packed_index_key:
                            # A decoded key fragment is consumed once per
                            # query subtile, then reused by its queries.
                            vectors = sum(groups for _, _, _, _, _, groups
                                          in score_tiles)
                            unpack_us = self._roof_us(
                                flops=vectors * sparse.indexer_dim * 2,
                                bytes_=0,
                                dtype="fp32", family="sparse_indexer_fp4_unpack",
                                launches=0,
                            )
                            indexer_score_us += unpack_us
                            self._indexer_fp4_unpack_us += unpack_us
                            self._indexer_fp4_unpack_vectors += vectors
                            self._indexer_fp4_unpack_subtiles += len(score_tiles)
                    if score_cells:
                        indexer_topk_us = self._roof_us(
                            flops=score_cells * 16,
                            bytes_=score_cells * 2,
                            dtype="fp32", family="sparse_indexer_topk",
                            launches=len(score_tiles),
                        )
                        if source_owned and layer >= sparse.candidate_source_layer >= 0:
                            candidate_cells = min(
                                score_cells,
                                sum(count * min(
                                    math.ceil(((start + count) // ratio)
                                              / sparse.candidate_block_size),
                                    sparse.candidate_topk_blocks,
                                ) * sparse.candidate_block_size
                                    for _, count, start in self._ranges_for(requests)),
                            )
                            if layer == sparse.candidate_source_layer:
                                candidate_select_us = self._roof_us(
                                    flops=(score_cells + candidate_cells) * 8,
                                    bytes_=(score_cells + candidate_cells) * 2,
                                    dtype="fp32", family="ced_candidate_block_select",
                                    launches=len(score_tiles),
                                )
                            else:
                                candidate_mask_us = self._roof_us(
                                    flops=score_cells,
                                    bytes_=score_cells,
                                    dtype="fp32", family="ced_candidate_mask_apply",
                                    launches=len(score_tiles),
                                )
                            category["sparse_candidate"] += (
                                candidate_select_us + candidate_mask_us
                            )
                    for req_id, start, count, substart, subcount, groups in score_tiles:
                        score_payload = subcount * groups * 2
                        tile_comm_us = (
                            self.communicator.estimate_tp_collective(score_payload) * 1e6
                            if self.communicator is not None else 0.0
                        )
                        self.score_comm_schedule[(layer, req_id, start, count,
                                                  substart, subcount)] = tile_comm_us * 1e-6
                        indexer_comm_us += tile_comm_us
                        self._step_work["comm_bytes"] += score_payload
                    indexer_comm_us_total += indexer_comm_us
            category["sparse_compressor"] += (compressor_projection_us
                                               + compressor_pool_us + compressor_quant_us)
            category["sparse_indexer"] += (indexer_projection_us + indexer_key_us
                                            + indexer_pool_us
                                            + indexer_score_us + indexer_topk_us
                                            + candidate_select_us + candidate_mask_us)

            window_flops, window_bytes, selected_flops, selected_bytes, _ = self._context_parts(
                requests, ratio, indexer=layer in sparse.indexer_layers,
                selected_indexed=bool(ratio) if source_owned else None,
            )
            window_positions_total = round(window_flops / max(
                1, 4 * math.ceil(self.model.num_attention_heads / self.tp) * self.model.head_dim
            ))
            selected_positions_total = round(selected_flops / max(
                1, 4 * math.ceil(self.model.num_attention_heads / self.tp) * self.model.head_dim
            ))
            mixer_core = self._roof_us(
                flops=window_flops + selected_flops,
                bytes_=window_bytes + selected_bytes, dtype="bf16",
                family="compressed_sparse_attention", launches=1,
                traffic="kv_bytes",
            )
            peak = self.device.peak_compute_for("bf16").value * float(
                self.device.analytical.get("attention_mfu", 0.45)
            )
            bandwidth = self.device.memory_bandwidth_bytes_per_s.value * float(
                self.device.analytical.get("memory_efficiency", 0.85)
            )
            window_work = max(window_flops / peak, window_bytes / bandwidth)
            selected_work = max(selected_flops / peak, selected_bytes / bandwidth)
            window_fraction = (window_work / (window_work + selected_work)
                               if window_work + selected_work else 1.0)
            mixer_window_us = mixer_core * window_fraction
            mixer_selected_us = mixer_core - mixer_window_us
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
            expert_quant_us = (
                0.0 if self._routed_expert_execution_dtype() == "nvfp4_wo"
                else self._roof_us(
                    flops=padded * self.model.moe.num_experts_per_tok * h * 4,
                    bytes_=padded * self.model.moe.num_experts_per_tok * h * 2,
                    dtype="fp32", family="fp4_activation_pack", launches=1,
                )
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
                "compressor_projection_us": compressor_projection_us,
                "compressor_pool_us": compressor_pool_us,
                "compressor_quant_us": compressor_quant_us,
                "indexer_projection_us": indexer_projection_us,
                "indexer_key_us": indexer_key_us,
                "indexer_pool_us": indexer_pool_us,
                "indexer_score_us": indexer_score_us,
                "indexer_comm_us": indexer_comm_us,
                "indexer_topk_us": indexer_topk_us,
                "candidate_select_us": candidate_select_us,
                "candidate_mask_us": candidate_mask_us,
                "mixer_window_us": mixer_window_us,
                "mixer_selected_us": mixer_selected_us,
                "window_positions_total": window_positions_total,
                "selected_positions_total": selected_positions_total,
                "indexer_score_cells_total": score_cells if ratio and layer in sparse.indexer_layers else 0,
                "completed_groups_total": completed_groups if ratio else 0,
                "mixer_post_us": mixer_post,
                "mixer_comm_us": 0.0,
                "ffn_router_us": ffn_router,
                "ffn_expert_us": self._step_moe_cost_us[layer] + expert_quant_us,
                "ffn_expert_dequant_us_by_bin": self._w4a16_dequant_by_layer_bin.get(layer, ()),
                "ffn_expert_dequant_active_by_bin": self._w4a16_active_by_layer_bin.get(layer, ()),
                "ffn_expert_dequant_fragments_by_bin": self._w4a16_fragments_by_layer_bin.get(layer, ()),
                "ffn_shared_us": shared,
                "ffn_comm_us": 0.0,
                "engram_us": engram_us,
                "engram_dequant_us": engram_dequant_us,
                "engram_comm_us": engram_comm_us,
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
            if component.access_pattern not in {"routed_expert", "engram_table"}
        )
        engram_scale_rank = (
            tokens * self.model.engram.hashes_per_token_per_layer
            * self.model.engram.scale_bytes_per_row
            * len(self.model.engram.layer_indices) / self.tp
            if self.model.engram is not None else 0
        )
        self._step_work["scale_bytes"] = round(
            fixed_scale_rank
            + engram_scale_rank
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
        category["comm"] = comm_us + indexer_comm_us_total + engram_comm_us_total
        overhead_us = self.device.step_overhead_us.value
        category["overhead"] = overhead_us
        phase_keys = (
            "mixer_pre_us", "compressor_projection_us", "compressor_pool_us",
            "compressor_quant_us", "indexer_projection_us", "indexer_key_us",
            "indexer_pool_us", "indexer_score_us",
            "indexer_comm_us", "indexer_topk_us", "candidate_select_us",
            "candidate_mask_us", "mixer_window_us", "mixer_selected_us",
            "mixer_post_us", "mixer_comm_us", "ffn_router_us", "ffn_expert_us",
            "ffn_shared_us", "ffn_comm_us", "engram_dequant_us", "engram_us",
            "engram_comm_us",
        )
        total_us = sum(sum(row[key] for key in phase_keys) for row in budgets) + lm_head + overhead_us
        latency_s = total_us * 1e-6
        self._step_components = dict(category)
        for key, value in category.items():
            self.stats.record_component(key, value * 1e-6)
        self.stats.mixer_seconds[SLIDING] += sum(
            row["mixer_window_us"] + row["mixer_selected_us"] for row in budgets
        ) * 1e-6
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
            "conversion_status": (
                "grade_D_Hopper_W4A16_fused_FP4_expert_optional_index_unpack_no_expert_FP8_pack"
                if self._routed_expert_execution_dtype() == "nvfp4_wo" else
                "grade_D_dynamic_FP8_activation_quant_FP4_pack_BF16_to_FP32_compressor_in_gemm_proxy"
            ),
            "routed_expert_execution_dtype": self._routed_expert_execution_dtype(),
            "fp4_w4a16_dequant_us": self._w4a16_dequant_us,
            "indexer_fp4_unpack_us": self._indexer_fp4_unpack_us,
            "indexer_fp4_unpack_vectors": self._indexer_fp4_unpack_vectors,
            "indexer_fp4_unpack_query_subtiles": self._indexer_fp4_unpack_subtiles,
            "indexer_fp4_unpack_accounting": (
                "one_key_decode_per_query_subtile;subset_of_sparse_indexer_and_indexer_score_phase;not_additive"
                if self._indexer_fp4_unpack_us else "not_used"
            ),
            "indexer_score_collective_dtype": "bf16",
            "row_parallel_collective_dtype": "fp32",
            "indexer_score_query_subtiles": indexer_score_subtiles,
            "sparse_history_bytes_per_token_approx": sparse.approximate_history_bytes_per_token(
                self.model.kv_cache_dtype
            ),
            "energy_j": energy,
            **{key: float(value) for key, value in self._step_work.items()},
        }
        return latency_s
