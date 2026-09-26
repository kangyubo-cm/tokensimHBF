from __future__ import annotations

from TokenSim.config.model_config import ModelSpec
from TokenSim.config.parallel_config import ParallelConfig, ParallelRankInfo
from TokenSim.errors import ConfigurationError
from TokenSim.hardware.device import DeviceSpec
from TokenSim.latency.base import LatencyBackend, backend_prefill_len
from TokenSim.latency.operator_table import (
    FALLBACK_POLICIES,
    OperatorStats,
    OperatorTableLatencyBackend,
)
from TokenSim.latency.sparse_attention import SparseAttentionLatencyBackend
from TokenSim.latency.ced_engram import CEDEngramLatencyBackend
from TokenSim.latency.mla_moe_int4 import MLAMoeInt4LatencyBackend
from TokenSim.latency.dense_mixed_fp8 import DenseMixedFP8LatencyBackend
from TokenSim.moe.placement import ExpertPlacement
from TokenSim.operator_data.coverage import MissingShapeReport
from TokenSim.operator_data.package import OperatorDataPackage
from TokenSim.parallel import ParallelCommunicator

BACKEND_TYPES = ("operator_table", "analytical", "hbf_service")


def build_latency_backend(
    backend_type: str,
    *,
    device: DeviceSpec,
    model: ModelSpec,
    package: OperatorDataPackage | None = None,
    table_device: DeviceSpec | None = None,
    parallel_config: ParallelConfig | None = None,
    rank_info: ParallelRankInfo | None = None,
    communicator: ParallelCommunicator | None = None,
    expert_placement: ExpertPlacement | None = None,
    fallback: str = "table_first",
    decode_context_bucket: int = 128,
    decode_attention_grouping: str = "bucketed",
    cuda_graph_sizes: tuple[int, ...] = (),
    random_seed: int = 0,
    missing_report: MissingShapeReport | None = None,
    service_profile: str | None = None,
) -> LatencyBackend:
    """Create the latency backend for one worker.

    ``operator_table`` composes per-operator tables with analytical fallback
    (``fallback`` selects ``table_first``, ``table_only`` or ``analytical_only``);
    ``analytical`` is shorthand for ``operator_table`` with ``analytical_only``.
    ``missing_report`` lets the worker share one missing-shape checklist between
    this backend and its collective model.
    """
    if backend_type == "hbf_service":
        if service_profile is None:
            raise ConfigurationError("hbf_service requires an explicit source-bound service profile")
        from hbf_micro.system_backend import FastHybridBackend
        return FastHybridBackend(service_profile, communicator=communicator, model=model)
    if backend_type == "analytical":
        backend_type, fallback = "operator_table", "analytical_only"
    if backend_type not in BACKEND_TYPES:
        raise ConfigurationError(
            f"unsupported latency backend {backend_type!r}; expected one of {BACKEND_TYPES}"
        )
    if fallback not in FALLBACK_POLICIES:
        raise ConfigurationError(f"unsupported fallback policy {fallback!r}; expected one of {FALLBACK_POLICIES}")
    backend_class = (
        CEDEngramLatencyBackend
        if model.sparse_attention is not None and model.sparse_attention.kv_source_layers
        else SparseAttentionLatencyBackend
        if model.sparse_attention is not None else MLAMoeInt4LatencyBackend
        if model.is_mla and model.is_moe and model.module_dtype("routed_expert") == "int4_wo"
        and model.weight_components else DenseMixedFP8LatencyBackend
        if not model.is_moe and model.dense_ffn_dtypes
        and "fp8_block" in model.dense_ffn_dtypes
        and model.weight_components else OperatorTableLatencyBackend
    )
    return backend_class(
        device=device,
        model=model,
        parallel_config=parallel_config,
        rank_info=rank_info,
        communicator=communicator,
        expert_placement=expert_placement,
        package=package,
        table_device=table_device,
        fallback=fallback,
        decode_context_bucket=decode_context_bucket,
        decode_attention_grouping=decode_attention_grouping,
        cuda_graph_sizes=cuda_graph_sizes,
        random_seed=random_seed,
        missing_report=missing_report,
    )


def effective_fallback(backend_type: str, fallback: str) -> str:
    """The table policy a worker actually runs under (``analytical`` forces formulas)."""
    return "analytical_only" if backend_type in {"analytical", "hbf_service"} else fallback


__all__ = [
    "BACKEND_TYPES",
    "FALLBACK_POLICIES",
    "LatencyBackend",
    "OperatorStats",
    "OperatorTableLatencyBackend",
    "backend_prefill_len",
    "build_latency_backend",
    "effective_fallback",
]
