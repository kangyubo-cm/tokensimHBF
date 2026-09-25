"""Finite HBF/near-cache execution for explicit dense full-attention weights."""

from __future__ import annotations

from TokenSim.config.layers import FULL
from TokenSim.errors import ConfigurationError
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
