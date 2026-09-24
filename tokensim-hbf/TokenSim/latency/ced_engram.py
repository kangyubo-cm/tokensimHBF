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

    def _engram_budget(self, layer: int, padded: int, tokens: int) -> tuple[float, float]:
        eng = self.model.engram
        if layer not in eng.layer_indices:
            return 0.0, 0.0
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
        gate_us = self._roof_us(
            flops=padded * self.model.hidden_size
                  * self.model.sparse_attention.hyperconnection_streams * 12,
            bytes_=padded * (self.model.hidden_size * 4 + lookup_width * 2),
            dtype="fp32", family="engram_gate_and_dequant", launches=3,
        )
        payload = tokens * eng.allreduce_bf16_bytes_per_token_per_layer()
        comm_us = (self.communicator.estimate_tp_collective(payload) * 1e6
                   if self.communicator is not None and self.tp > 1 else 0.0)
        self._step_work["comm_bytes"] += payload
        return projection_us + gate_us, comm_us
