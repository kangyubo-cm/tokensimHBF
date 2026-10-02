"""Finite HBF/cache path for all-MLA MoE with active expert components."""

from __future__ import annotations

from TokenSim.config.layers import FULL
from TokenSim.errors import ConfigurationError
from TokenSim.hardware.hybrid_moe_memory import HybridMoeMemorySystem


class MLAMoeMemorySystem(HybridMoeMemorySystem):
    def __init__(self, profile, model, device, *, tensor_parallel_size: int,
                 tp_rank: int) -> None:
        if (not model.is_moe or not model.is_mla
                or any(mixer != FULL for mixer in model.layer_mixers)
                or model.moe.routing.synthetic_mode != "token_layer_uniform"):
            raise ConfigurationError("finite MLA MoE needs all-full MLA and token-layer routing")
        super().__init__(
            profile, model, device, tensor_parallel_size=tensor_parallel_size,
            tp_rank=tp_rank, _mla_moe_path=True,
        )
