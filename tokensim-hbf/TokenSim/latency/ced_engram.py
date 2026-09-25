"""CED/CSA2 Engram analytical backend using source-owned sparse phase costs."""

from __future__ import annotations

from typing import Any

from TokenSim.errors import ConfigurationError
from TokenSim.latency.sparse_attention import SparseAttentionLatencyBackend


class CEDEngramLatencyBackend(SparseAttentionLatencyBackend):
    def __init__(self, **kwargs: Any) -> None:
        if kwargs.get("fallback") != "analytical_only":
            raise ConfigurationError("CED/Engram needs source-specific analytical costs")
        super().__init__(**kwargs)
        sparse = self.model.sparse_attention
        if (sparse is None or self.model.engram is None
                or not sparse.kv_source_layers or sparse.encoder_layers < 1
                or self.parallel_config.pipeline_parallel_size != 1
                or self.ep_enabled):
            raise ConfigurationError("CED/Engram first round needs source-owned sparse TP, PP=1, EP=1")

    def _score_bytes_per_query(self, groups: int) -> int:
        # BF16 scores and compact int32 top-k share bounded staging with a
        # one-byte-per-group transient mask when candidate blocks are used.
        return groups * 3 + self.model.sparse_attention.indexer_topk * (2 + 4)

    def estimate_step_latency(self, requests) -> float:
        latency = super().estimate_step_latency(requests)
        if requests:
            self.last_step["sparse_access_source"] = (
                "pinned_v41_ced_structure_analytical_compact_candidate_selection"
            )
            self.last_step["routed_expert_execution_dtype"] = (
                self.model.module_dtype("routed_expert")
            )
            self.last_step["engram_bucket_geometry"] = (
                "official_disjoint_prime_ranges_synthetic_hash_values"
            )
        return latency

    def _engram_budget(self, layer: int, padded: int, tokens: int) -> tuple[float, float, float]:
        eng = self.model.engram
        if layer not in eng.layer_indices:
            return 0.0, 0.0, 0.0
        lookup_width = eng.hashes_per_token_per_layer * eng.row_dim
        local_row_bytes = (tokens * eng.hashes_per_token_per_layer
                           * eng.row_stored_bytes / self.tp)
        self._step_work["engram_row_bytes"] += local_row_bytes
        self._step_work["engram_weight_bytes"] += (
            tokens * eng.hashes_per_token_per_layer * eng.row_dim / self.tp
        )
        projection_us = self._gemm(
            padded, self.model.hidden_size *
            (self.model.sparse_attention.hyperconnection_streams + 1),
            lookup_width, dtype="fp8_block",
        )
        dequant_us = self._roof_us(
            flops=local_row_bytes * 2,
            bytes_=local_row_bytes + local_row_bytes / eng.row_stored_bytes
                    * eng.row_dim * 2,
            dtype="fp32", family="engram_fp8_scale_dequant", launches=1,
        )
        gate_us = self._roof_us(
            flops=padded * self.model.hidden_size
                  * self.model.sparse_attention.hyperconnection_streams * 12,
            bytes_=padded * self.model.hidden_size * 4,
            dtype="fp32", family="engram_gate", launches=2,
        )
        payload = tokens * eng.allreduce_bf16_bytes_per_token_per_layer()
        comm_us = (self.communicator.estimate_tp_collective(payload) * 1e6
                   if self.communicator is not None and self.tp > 1 else 0.0)
        self._step_work["comm_bytes"] += payload
        return dequant_us, projection_us + gate_us, comm_us
