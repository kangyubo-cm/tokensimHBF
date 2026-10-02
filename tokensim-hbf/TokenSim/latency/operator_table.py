"""Latency backend that composes per-operator table lookups into a step time.

For every scheduler step the backend decomposes the transformer layers owned
by this rank into GEMM, attention-core, MoE, elementwise and collective
operators, resolves each operator against the device's operator tables (exact
match, controlled interpolation, bounded extrapolation) and falls back to the
device family's analytical model when a table has no usable data. Every
estimate records where it came from, so results can report how much of the
simulated time rests on measurements versus formulas.
"""

from __future__ import annotations

import logging
import math
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping

from TokenSim.comm.collectives import CollectiveModel
from TokenSim.config.cache_config import local_kv_heads, stage_layer_count, stage_layer_range
from TokenSim.config.layers import DENSE_FFN, FULL, LINEAR, MOE_FFN, NO_FFN, SLIDING
from TokenSim.config.model_config import ModelSpec
from TokenSim.config.parallel_config import ParallelConfig, ParallelRankInfo
from TokenSim.errors import ConfigurationError
from TokenSim.operator_data.ragged import RaggedAttentionProfile
from TokenSim.hardware.device import DeviceSpec, dtype_bytes
from TokenSim.latency.base import LatencyBackend, is_decode_step, step_kv_len, step_tokens
from TokenSim.llm.llm_request import Request
from TokenSim.moe.placement import ExpertPlacement
from TokenSim.moe.routing import ExpertRouting
from TokenSim.moe.stats import MoEStats
from TokenSim.operator_data.analytical import Calibration, analytical_model_for
from TokenSim.operator_data.coverage import MissingShapeReport
from TokenSim.operator_data.lookup import (
    FALLBACK_POLICIES,
    LookupPolicy,
    MissingOperatorDataError,
    OperatorLookup,
)
from TokenSim.operator_data.package import OperatorDataPackage
from TokenSim.operator_data.workload import (
    OperatorWork,
    activation_bytes_for,
    context_attention_work,
    work_for_table,
)
from TokenSim.parallel import ParallelCommunicator

logger = logging.getLogger(__name__)

COMPONENTS = (
    "gemm", "attention", "sparse_compressor", "sparse_indexer", "hyperconnection", "conversion",
    "moe", "shared_expert", "elementwise", "lm_head", "comm", "overhead",
)

# vLLM V1's default CUDA-graph capture sizes (max_num_seqs=256, compile range
# up to 512 tokens): a step's token count is padded up to the next size.
VLLM_CUDA_GRAPH_SIZES = tuple([1, 2, 4] + list(range(8, 257, 8)) + list(range(272, 513, 16)))

# How decode tokens of one step are priced against the generation_attention
# table: "bucketed" sums one lookup per context bucket (each pays a kernel's
# fixed cost); "ragged" prices the whole decode batch as one kernel at the
# batch's mean context, which keeps total KV traffic but pays the fixed cost once.
DECODE_ATTENTION_GROUPINGS = ("bucketed", "ragged")

_MOE_DISTRIBUTION_CANDIDATES = {
    "uniform": ("uniform", "balanced", "power_law_1.01"),
    "balanced": ("balanced", "uniform", "power_law_1.01"),
    "skew": ("power_law_1.2", "skew", "uniform", "balanced"),
    "hot": ("power_law_1.2", "hot", "uniform", "balanced"),
    "burst": ("power_law_1.2", "burst", "uniform", "balanced"),
}


@dataclass
class OperatorStats:
    """Aggregated provenance and time breakdown of every operator estimate.

    ``missing`` is the collection checklist of shapes no table answered. The
    worker shares the same report with its collective model, so communication
    misses (collective, ep_all2all) land in the same list as compute misses.
    """

    match_type_counts: Counter = field(default_factory=Counter)
    table_match_counts: dict[str, Counter] = field(default_factory=dict)
    component_seconds: Counter = field(default_factory=Counter)
    missing: MissingShapeReport = field(default_factory=MissingShapeReport)
    step_count: int = 0
    # Table estimates rescaled from the measured device to a derived device.
    variant_scaled_counts: Counter = field(default_factory=Counter)
    # Token-mixer time split by layer type (full / sliding / linear attention).
    mixer_seconds: Counter = field(default_factory=Counter)
    # Busy time and energy of the steps (devices with a power model only).
    busy_seconds: float = 0.0
    energy_joules: float = 0.0
    # FLOPs and bytes moved by every operator of every step (from the work
    # formulas, whichever source priced the latency): weight / kv (KV cache and
    # linear-attention state) / activation bytes, and collective payloads.
    work_totals: Counter = field(default_factory=Counter)

    def record(self, table: str, match_type: str) -> None:
        self.match_type_counts[match_type] += 1
        self.table_match_counts.setdefault(table, Counter())[match_type] += 1

    def record_missing(self, error: MissingOperatorDataError) -> None:
        self.missing.record_error(error)

    def record_component(self, component: str, seconds: float) -> None:
        self.component_seconds[component] += seconds

    def aggregate(self, other: "OperatorStats") -> "OperatorStats":
        result = OperatorStats(missing=self.missing.merge(other.missing))
        result.match_type_counts = self.match_type_counts + other.match_type_counts
        for table, counter in list(self.table_match_counts.items()) + list(other.table_match_counts.items()):
            result.table_match_counts[table] = result.table_match_counts.get(table, Counter()) + counter
        result.component_seconds = self.component_seconds + other.component_seconds
        result.step_count = self.step_count + other.step_count
        result.variant_scaled_counts = self.variant_scaled_counts + other.variant_scaled_counts
        result.mixer_seconds = self.mixer_seconds + other.mixer_seconds
        result.work_totals = self.work_totals + other.work_totals
        result.busy_seconds = self.busy_seconds + other.busy_seconds
        result.energy_joules = self.energy_joules + other.energy_joules
        return result

    def as_dict(self) -> dict[str, Any]:
        total = sum(self.match_type_counts.values())
        return {
            "operator_query_count": total,
            "operator_match_type_counts": dict(self.match_type_counts),
            "operator_table_match_counts": {
                table: dict(counter) for table, counter in sorted(self.table_match_counts.items())
            },
            "operator_component_seconds": {k: self.component_seconds.get(k, 0.0) for k in COMPONENTS},
            "operator_missing_shape_count": self.missing.shape_count,
            "operator_missing_shape_groups": self.missing.group_count,
            "operator_missing_per_table": self.missing.per_table(),
            "operator_step_count": self.step_count,
            "operator_variant_scaled_counts": dict(self.variant_scaled_counts),
            "operator_mixer_seconds": dict(self.mixer_seconds),
            "operator_work_totals": dict(self.work_totals),
        }

    def missing_shape_records(self) -> list[dict[str, Any]]:
        """Missing shapes grouped by table and discrete key, most frequent first."""
        return self.missing.records()


@dataclass(frozen=True)
class OperatorEstimate:
    latency_us: float
    match_type: str
    source_id: str


class OperatorTableLatencyBackend(LatencyBackend):
    _CACHE_LIMIT = 262144

    def __init__(
        self,
        *,
        device: DeviceSpec,
        model: ModelSpec,
        parallel_config: ParallelConfig | None = None,
        rank_info: ParallelRankInfo | None = None,
        communicator: ParallelCommunicator | None = None,
        expert_placement: ExpertPlacement | None = None,
        package: OperatorDataPackage | None = None,
        table_device: DeviceSpec | None = None,
        fallback: str = "table_first",
        lookup_policy: LookupPolicy | None = None,
        decode_context_bucket: int = 128,
        decode_attention_grouping: str = "bucketed",
        cuda_graph_sizes: tuple[int, ...] = (),
        random_seed: int = 0,
        missing_report: MissingShapeReport | None = None,
    ) -> None:
        if fallback not in FALLBACK_POLICIES:
            raise ConfigurationError(f"fallback must be one of {FALLBACK_POLICIES}, got {fallback!r}")
        if fallback != "analytical_only" and package is None and fallback == "table_only":
            raise ConfigurationError(
                f"latency backend 'table_only' requires operator data for device {device.device_id!r}"
            )
        if model.sparse_attention is not None and type(self) is OperatorTableLatencyBackend:
            raise ConfigurationError(
                f"model {model.model_id!r}: compressed sparse attention execution is not yet modeled; "
                "a sliding-window or generic MLA proxy would omit compressor and indexer work"
            )
        self.device = device
        self.model = model
        self.parallel_config = parallel_config or ParallelConfig.default()
        self.rank_info = rank_info or ParallelRankInfo()
        self.communicator = communicator
        if expert_placement is None and model.is_moe:
            from TokenSim.moe.placement import build_expert_placement

            expert_placement = build_expert_placement(
                model.moe, self.parallel_config, total_layers=model.num_layers
            )
        self.expert_placement = expert_placement
        self.package = package if fallback != "analytical_only" else None
        self.fallback = fallback
        self.analytical = analytical_model_for(device.family)
        # Device the tables were measured on. For a derived device (e.g. a
        # memory-system variant) it is the base device, and every table
        # estimate is multiplied by analytical(device) / analytical(table
        # device): the measured kernel behavior is kept and only the change
        # of the hardware parameters is taken from the formulas.
        self.table_device = (
            table_device
            if self.package is not None
            and table_device is not None
            and table_device.device_id != device.device_id
            else None
        )
        if self.table_device is not None and self.table_device.family != device.family:
            raise ConfigurationError(
                f"device {device.device_id!r} cannot use tables of {self.table_device.device_id!r} "
                + "from a different device family"
            )
        # Out-of-range table queries keep the boundary row's measured efficiency
        # and follow the analytical model's growth (see LookupPolicy).
        if lookup_policy is None and self.package is not None:
            lookup_policy = LookupPolicy(**self.package.meta.extra.get("lookup_policy", {}))
        self.lookup_policy = lookup_policy or LookupPolicy()
        self.lookup = (
            OperatorLookup(self.package, self.lookup_policy, analytical_scaler=self._analytical_reference_us)
            if self.package is not None
            else None
        )
        self.decode_context_bucket = max(1, int(decode_context_bucket))
        if decode_attention_grouping not in DECODE_ATTENTION_GROUPINGS:
            raise ConfigurationError(
                f"decode_attention_grouping must be one of {DECODE_ATTENTION_GROUPINGS}, "
                + f"got {decode_attention_grouping!r}"
            )
        self.decode_attention_grouping = decode_attention_grouping
        # Token counts of captured CUDA graphs: GEMM / elementwise / collective
        # work of a step runs at the next captured size (empty = no padding).
        self.cuda_graph_sizes = tuple(sorted(int(s) for s in cuda_graph_sizes))
        self.runtime_requirements = self.package.meta.extra.get("runtime_requirements", {}) if self.package else {}
        required_graphs = self.runtime_requirements.get("cuda_graph_sizes")
        if required_graphs is not None and tuple(required_graphs) != self.cuda_graph_sizes:
            raise ConfigurationError("operator package requires the CUDA graph sizes recorded by its serving run")
        # Serving engines fuse the residual add into the following RMSNorm
        # (vLLM ``fused_add_rms_norm``). Packages that measured that kernel
        # carry ``add_rmsnorm`` rows; older ones price separate kernels.
        self.fused_add_norm = bool(
            self.package is not None
            and any(row.get("op_name") == "add_rmsnorm" for row in self.package.tables.get("elementwise", ()))
        )
        # Measured decode rows of mixed steps (FlashAttention 2 varlen layout);
        # without the table they are priced like a decode-only batch.
        self.mixed_decode_attention = bool(
            self.package is not None and not model.is_mla and self.package.tables.get("mixed_decode_attention")
        )
        self.attention_dispatch_by_query_length = bool(
            self.package and self.package.meta.extra.get("attention_dispatch_by_query_length", False)
        )
        self.stats = OperatorStats(missing=missing_report or MissingShapeReport())
        self.moe_stats = MoEStats(
            effective_moe_config=model.moe.to_dict(),
            expert_placement=expert_placement.to_dict() if expert_placement else None,
        )
        self.expert_routing = ExpertRouting(model.moe, seed=random_seed)
        self._expert_to_rank: dict[int, int] | None = None
        self._cache: dict[tuple, OperatorEstimate] = {}
        # Work accounting: every operator query adds its work times the number
        # of layers it stands for (``_work_scale``) to the current step.
        self._work_cache: dict[tuple, OperatorWork | None] = {}
        self._work_scale = 1.0
        self._step_work: Counter = Counter()
        self.last_step: dict[str, Any] = {}
        self._calibrations = {
            table: Calibration.from_mapping(values)
            for table, values in (self.package.meta.calibration.items() if self.package else [])
        }
        self._init_dimensions()
        self.ragged_profile = None
        self.ragged_profile_counts = Counter()
        profile = self.package.meta.extra.get("ragged_attention_profile") if self.package else None
        if profile:
            if self.package.root is None:
                raise ConfigurationError("ragged attention profile requires a file-backed package")
            self.ragged_profile = RaggedAttentionProfile.load(self.package.root / profile["file"])
            if self.ragged_profile.source_id not in self.package.meta.sources:
                raise ConfigurationError("ragged attention profile source is not declared in its package")

    # -- dimensions -------------------------------------------------------------

    def _init_dimensions(self) -> None:
        model = self.model
        tp = self.parallel_config.tensor_parallel_size
        pp = self.parallel_config.pipeline_parallel_size
        self.tp = tp
        self.heads_local = math.ceil(model.num_attention_heads / tp)
        if model.is_mla:
            # MLA: queries/keys of qk_nope+qk_rope per head, values of
            # v_head_dim; the cache holds one replicated latent per token.
            self.kv_heads_local = 1
            self.q_dim_local = self.heads_local * model.qk_head_dim
            self.kv_dim_local = model.kv_cache_head_dim
            self.attn_out_dim_local = self.heads_local * model.v_head_dim
        else:
            self.kv_heads_local = local_kv_heads(model.num_key_value_heads, tp)
            self.q_dim_local = self.heads_local * model.head_dim
            self.kv_dim_local = self.kv_heads_local * model.head_dim
            self.attn_out_dim_local = self.q_dim_local
        self.inter_local = math.ceil(model.intermediate_size / tp)
        self.vocab_local = math.ceil(model.vocab_size / tp)
        self.layers_local = stage_layer_count(model.num_layers, pp, self.rank_info.pp_rank)
        self.is_last_stage = self.rank_info.pp_rank == pp - 1
        self.moe_layers_local = (
            len(self.expert_placement.moe_layers_for_pp_rank(self.rank_info.pp_rank))
            if model.is_moe and self.expert_placement is not None
            else 0
        )
        # Token mixers and FFNs of this stage's layers by type.
        stage = stage_layer_range(model.num_layers, pp, self.rank_info.pp_rank)
        mixers = model.mixer_counts(stage)
        self.full_layers_local = mixers[FULL]
        self.sliding_layers_local = mixers[SLIDING]
        self.linear_layers_local = mixers[LINEAR]
        self.attn_layers_local = self.full_layers_local + self.sliding_layers_local
        self.mixer_layers_local = self.attn_layers_local + self.linear_layers_local
        self.dense_layers_local = model.ffn_counts(stage)[DENSE_FFN]
        self.activation_bytes = activation_bytes_for(model.activation_dtype)
        ep_enabled = (
            self.parallel_config.enable_expert_parallel
            and self.expert_placement is not None
            and self.expert_placement.ep_rank_count > 1
        )
        self.ep_enabled = bool(ep_enabled)
        self.moe_tp = 1 if ep_enabled else tp
        self.moe_ep = self.expert_placement.ep_rank_count if ep_enabled else 1
        # Every DP replica inside this rank's expert-parallel group dispatches
        # into the same expert ranks; assume lockstep steps, so the group sees
        # ``replicas_per_group`` times this rank's tokens (1 with per-DP EP).
        self.moe_token_multiplier = (
            self.parallel_config.expert_parallel_replicas_per_group if ep_enabled else 1
        )
        routing = model.moe.routing.distribution if model.moe.routing else "uniform"
        self.moe_distributions = _MOE_DISTRIBUTION_CANDIDATES.get(routing, ("uniform", "balanced"))

    # -- public API -------------------------------------------------------------

    def estimate_step_latency(self, requests: list[Request]) -> float:
        """Latency of one step: decode tokens and prefill/recompute chunks may mix."""
        if not requests:
            return 0.0
        self.stats.step_count += 1
        self._step_work = Counter()
        self._step_moe_union: dict[int, int] = {}
        self.moe_expert_ids_by_layer: dict[int, tuple[int, ...]] = {}
        self._step_moe_cost_us: dict[int, float] = {}
        self._step_layer_phase_budget_us: list[dict[str, Any]] = []
        self._step_overhead_budget_us = 0.0
        self._attention_phase_parts = (0.0, 0.0)
        self._linear_phase_parts = (0.0, 0.0)
        self._step_ragged_factor = 1.0
        self._step_ragged_status = "not_used"
        tokens = 0
        sampling = 0
        context_groups: Counter = Counter()
        decode_buckets: Counter = Counter()
        decode_kvs: list[int] = []
        for req in requests:
            q_len = step_tokens(req)
            kv_len = step_kv_len(req)
            maximum_context = self.runtime_requirements.get("max_sequence_length")
            if maximum_context is not None and kv_len > maximum_context:
                raise ConfigurationError("request exceeds the operator package's measured serving context limit")
            tokens += q_len
            if is_decode_step(req):
                decode_buckets[self._bucket(kv_len)] += 1
                decode_kvs.append(kv_len)
                sampling += 1
            else:
                # Chunk of a context build: q_len new tokens attending to the
                # kv_len tokens present after this step (cached prefix, earlier
                # chunks and the chunk itself).
                context_groups[(q_len, kv_len)] += 1
                if kv_len >= req.context_len:
                    sampling += 1  # last chunk: logits for the next token
        # Token-mixer core per layer type, only for types this stage has.
        mixer_us = {FULL: 0.0, SLIDING: 0.0, LINEAR: 0.0}
        if self.full_layers_local:
            with self._scaled(self.full_layers_local):
                mixer_us[FULL] = self._attention_core(context_groups, decode_buckets, decode_kvs, window=0)
        if self.sliding_layers_local:
            window = int(self.model.sliding_window)
            sliding_buckets = Counter(self._bucket(min(kv, window)) for kv in decode_kvs)
            with self._scaled(self.sliding_layers_local):
                mixer_us[SLIDING] = self._attention_core(
                    context_groups, sliding_buckets, [min(kv, window) for kv in decode_kvs], window=window
                )
        if self.linear_layers_local:
            with self._scaled(self.linear_layers_local):
                linear_us = sum(
                    self._linear_core("context", count, q_len) for (q_len, _), count in context_groups.items()
                )
                if decode_kvs:
                    linear_us += self._linear_core("generation", len(decode_kvs), 1)
            mixer_us[LINEAR] = linear_us
        latency_s = self._compose(tokens=tokens, requests=max(1, sampling), mixer_us=mixer_us, requests_list=requests)
        self.stats.work_totals.update(self._step_work)
        self.stats.busy_seconds += latency_s
        step_energy = self._step_energy(latency_s)
        mean_decode_context = sum(decode_kvs) / len(decode_kvs) if decode_kvs else 0.0
        decode_context_cv = (
            math.sqrt(sum((k - mean_decode_context) ** 2 for k in decode_kvs) / len(decode_kvs))
            / mean_decode_context
            if mean_decode_context else 0.0
        )
        self.last_step = {
            "tokens": tokens,
            "decode_tokens": len(decode_kvs),
            "prefill_tokens": tokens - len(decode_kvs),
            "context_chunks": sum(context_groups.values()),
            "context_shapes": [
                {"batch": count, "query_len": q, "context_len": kv}
                for (q, kv), count in context_groups.items()
            ],
            "mean_decode_context": mean_decode_context,
            "decode_context_cv": decode_context_cv,
            "max_decode_context": max(decode_kvs) if decode_kvs else 0,
            "decode_contexts": decode_kvs,
            "ragged_attention_factor": self._step_ragged_factor,
            "ragged_attention_source": self.ragged_profile.source_id if self.ragged_profile else None,
            "ragged_attention_status": self._step_ragged_status,
            "mixer_us": {k: v for k, v in mixer_us.items() if v},
            "moe_expert_union_per_layer": {
                str(layer): count for layer, count in self._step_moe_union.items()
            },
            "components_us": dict(self._step_components),
            **({"layer_phase_budget_us": self._step_layer_phase_budget_us,
                "step_overhead_budget_us": self._step_overhead_budget_us,
                "lm_head_budget_us": self._step_components["lm_head"]}
               if self._step_layer_phase_budget_us else {}),
            "energy_j": step_energy,
            **{k: float(v) for k, v in self._step_work.items()},
        }
        return latency_s

    def _padded_tokens(self, tokens: int) -> int:
        """Token count a step executes with once padded to a captured CUDA graph."""
        sizes = self.cuda_graph_sizes
        if not sizes or tokens > sizes[-1]:
            return tokens
        for size in sizes:
            if size >= tokens:
                return size
        return tokens

    def _step_energy(self, latency_s: float) -> float | None:
        """Energy of one step from the device power model and the step's roofline utilization."""
        device = self.device
        if not device.has_power_model or latency_s <= 0:
            return None
        dtype = self.model.dtype
        try:
            peak = device.peak_compute_for(dtype).value
        except ConfigurationError:
            peak = max(v.value for v in device.peak_compute.values())
        work = self._step_work
        bytes_moved = (work["weight_bytes"] + work["scale_bytes"] + work["kv_bytes"]
                       + work["state_bytes"] + work["activation_bytes"])
        utilization = max(
            work["flops"] / (peak * latency_s),
            bytes_moved / (device.memory_bandwidth_bytes_per_s.value * latency_s),
        )
        energy = device.step_power_w(utilization) * latency_s
        self.stats.energy_joules += energy
        return energy

    @contextmanager
    def _scaled(self, layers: float):
        """Attribute the work of the queries inside to ``layers`` layers."""
        previous = self._work_scale
        self._work_scale = previous * layers
        try:
            yield
        finally:
            self._work_scale = previous

    def _account(self, table: str, key: Mapping[str, Any], identity: tuple, **context: Any) -> None:
        if not self._work_scale:
            return
        work = self._work_cache.get(identity, False)
        if work is False:
            try:
                work = work_for_table(table, key, **context)
            except (KeyError, ValueError):
                work = None
            if len(self._work_cache) >= self._CACHE_LIMIT:
                self._work_cache.clear()
            self._work_cache[identity] = work
        if work is None:
            return
        scale = self._work_scale
        self._step_work["flops"] += work.flops * scale
        self._step_work["weight_bytes"] += work.weight_bytes * scale
        self._step_work["kv_bytes"] += work.kv_bytes * scale
        self._step_work["state_bytes"] += work.state_bytes * scale
        self._step_work["activation_bytes"] += work.activation_bytes * scale

    def _attention_core(
        self, context_groups: Counter, decode_buckets: Counter, decode_kvs: list[int], *, window: int
    ) -> float:
        """Attention-core time of one layer for this step's chunks and decode tokens."""
        if self.attention_dispatch_by_query_length and not self.model.is_mla:
            one_token = [(kv, count) for (q, kv), count in context_groups.items() if q == 1]
            if one_token:
                context_groups = Counter({shape: count for shape, count in context_groups.items() if shape[0] != 1})
                decode_kvs = list(decode_kvs)
                for kv, count in one_token:
                    decode_kvs.extend([min(kv, window) if window else kv] * count)
                decode_buckets = Counter(self._bucket(kv) for kv in decode_kvs)
        attention_us = sum(
            self._attention_prefill(count, q_len, kv_len, window)
            for (q_len, kv_len), count in context_groups.items()
        )
        decode_count = sum(decode_buckets.values())
        prefill_tokens = sum(q_len * count for (q_len, _), count in context_groups.items())
        if self.mixed_decode_attention and decode_count and prefill_tokens:
            # The step runs one varlen call; its decode rows lose the decode layout.
            attention_us += self._attention_mixed_decode(
                decode_count, max(1, round(sum(decode_kvs) / decode_count)), prefill_tokens, window
            )
        elif self.decode_attention_grouping == "ragged" and decode_buckets:
            # One kernel at the exact mean context; measured tables interpolate
            # the query without charging a separate launch for each bucket.
            decode_us = self._attention_decode(
                decode_count, max(1, round(sum(decode_kvs) / decode_count)), window
            )
            if self.ragged_profile is not None:
                geometry = {
                    "attn_dtype": self.model.activation_dtype,
                    "kv_cache_dtype": self.model.kv_cache_dtype,
                    "num_heads": self.heads_local, "num_kv_heads": self.kv_heads_local,
                    "head_dim": self.model.kv_cache_head_dim, "window_size": window,
                    "cuda_graph_sizes": list(self.cuda_graph_sizes),
                }
                factor, status = self.ragged_profile.factor(decode_kvs, geometry)
                self.ragged_profile_counts[status] += 1
                self._step_ragged_factor, self._step_ragged_status = factor, status
                decode_us *= factor
            attention_us += decode_us
        else:
            attention_us += sum(
                self._attention_decode(count, context, window) for context, count in decode_buckets.items()
            )
        return attention_us

    def describe(self) -> dict[str, Any]:
        return {
            "backend": "operator_table",
            "fallback": self.fallback,
            "device_id": self.device.device_id,
            "device_family": self.device.family,
            "table_device_id": (self.table_device or self.device).device_id if self.package else None,
            "model_id": self.model.model_id,
            "dataset_version": self.package.dataset_version if self.package else None,
            "operator_backend": self.package.backend if self.package else "analytical",
            "tables": {name: len(rows) for name, rows in self.package.tables.items()} if self.package else {},
            "analytical_model": type(self.analytical).__name__,
            "decode_context_bucket": self.decode_context_bucket,
            "decode_attention_grouping": self.decode_attention_grouping,
            "attention_dispatch_by_query_length": self.attention_dispatch_by_query_length,
            "lookup_axis_scale": self.lookup_policy.axis_scale_override,
            "ragged_attention_profile": (
                {"source_id": self.ragged_profile.source_id, "coverage": dict(self.ragged_profile_counts)}
                if self.ragged_profile else None
            ),
            "cuda_graph_sizes": list(self.cuda_graph_sizes),
        }

    def stats_dict(self) -> dict[str, Any]:
        return self.stats.as_dict()

    # -- step composition -------------------------------------------------------

    def _bucket(self, context_len: int) -> int:
        step = self.decode_context_bucket
        return int(math.ceil(context_len / step) * step)

    def _compose(self, *, tokens: int, requests: int, mixer_us: Mapping[str, float], requests_list: list[Request]) -> float:
        """Sum every operator of the layers on this rank for a step of ``tokens`` tokens.

        ``requests`` is the number of sequences sampling a token this step (LM
        head rows); ``mixer_us`` is the token-mixer core of one layer of each
        type (full / sliding / linear attention), resolved per shape by the caller.
        """
        model = self.model
        h = model.hidden_size
        T = self._padded_tokens(tokens)
        stats = self.stats

        # Token-mixer blocks (projections, norms) shared by dense and MoE layers.
        attn_gemm_us, attn_elem_us = (0.0, 0.0)
        if self.attn_layers_local:
            with self._scaled(self.attn_layers_local):
                attn_gemm_us, attn_elem_us = self._attention_projections(T)
        linear_gemm_us, linear_elem_us = (0.0, 0.0)
        if self.linear_layers_local:
            with self._scaled(self.linear_layers_local):
                linear_gemm_us, linear_elem_us = self._linear_projections(T)
        dense_ffn_gemm_us = 0.0
        dense_ffn_elem_us = 0.0
        dense_ffn_gemm_by_layer_us: dict[int, float] = {}
        if self.dense_layers_local:
            if model.dense_ffn_dtypes:
                stage = stage_layer_range(model.num_layers,
                                          self.parallel_config.pipeline_parallel_size,
                                          self.rank_info.pp_rank)
                dense_layers = [layer for layer in stage
                                if model.layer_ffns[layer] == DENSE_FFN]
                counts = Counter(model.dense_ffn_dtype(layer) for layer in dense_layers)
                cost_by_dtype = {}
                for dtype, count in counts.items():
                    with self._scaled(count):
                        gemm_us = (
                            self._gemm(T, model.ffn_projection_count * self.inter_local,
                                       h, dtype=dtype)
                            + self._gemm(T, h, self.inter_local, dtype=dtype)
                        )
                    cost_by_dtype[dtype] = gemm_us + self._dense_ffn_extra_us(T, dtype, count)
                dense_ffn_gemm_by_layer_us = {
                    layer: cost_by_dtype[model.dense_ffn_dtype(layer)]
                    for layer in dense_layers
                }
                dense_ffn_gemm_us = (
                    sum(dense_ffn_gemm_by_layer_us.values()) / self.dense_layers_local
                )
            else:
                with self._scaled(self.dense_layers_local):
                    dense_ffn_gemm_us = (
                        self._gemm(T, model.ffn_projection_count * self.inter_local, h)
                        + self._gemm(T, h, self.inter_local)
                    )
            with self._scaled(self.dense_layers_local):
                norm_us, residual_us = self._pre_norm(T, h)
                dense_ffn_elem_us = norm_us + residual_us
                if model.gated:
                    dense_ffn_elem_us += self._elementwise("situ" if model.activation == "situ" else "swiglu", T, self.inter_local)

        moe_us = 0.0
        shared_expert_us = 0.0
        router_us = 0.0
        moe_elem_us = 0.0
        moe_comm_bytes = 0
        if self.moe_layers_local:
            with self._scaled(self.moe_layers_local):
                router_us = self._gemm(T, model.moe.num_experts, h,
                                       dtype=model.module_dtype("router"))
                router_us += self._router_extra_us(T)
                norm_us, residual_us = self._pre_norm(T, h)
                moe_elem_us = norm_us + residual_us
                moe_us = self._moe_layers(T, requests_list)
                if model.explicit_shared_expert_runtime and model.moe.num_shared_experts:
                    shared_width = (model.shared_expert_width
                                    if model.shared_expert_tp_partition == "replicated"
                                    else math.ceil(model.shared_expert_width / self.tp))
                    with self._scaled(model.moe.num_shared_experts):
                        shared_layer_us = (
                            self._gemm(T, model.ffn_projection_count * shared_width, h,
                                       dtype=model.module_dtype("shared_expert"))
                            + self._gemm(T, h, shared_width,
                                         dtype=model.module_dtype("shared_expert"))
                        )
                        if model.gated:
                            shared_layer_us += self._elementwise("situ" if model.activation == "situ" else "swiglu", T, shared_width)
                    if model.shared_expert_output_gate:
                        shared_layer_us += self._gemm(T, 1, h, dtype=model.module_dtype("router"))
                    shared_expert_us = (
                        shared_layer_us * self.moe_layers_local * model.moe.num_shared_experts
                    )
            if self.ep_enabled:
                moe_comm_bytes = int(T * model.moe.num_experts_per_tok * h * self.activation_bytes)

        layer_gemm_us = (
            self.attn_layers_local * attn_gemm_us
            + self.linear_layers_local * linear_gemm_us
            + self.dense_layers_local * dense_ffn_gemm_us
            + self.moe_layers_local * router_us
        )
        layer_elem_us = (
            self.attn_layers_local * attn_elem_us
            + self.linear_layers_local * linear_elem_us
            + self.dense_layers_local * dense_ffn_elem_us
            + self.moe_layers_local * moe_elem_us
        )
        layer_attention_us = (
            self.full_layers_local * mixer_us[FULL]
            + self.sliding_layers_local * mixer_us[SLIDING]
            + self.linear_layers_local * mixer_us[LINEAR]
        )
        for mixer, count in ((FULL, self.full_layers_local), (SLIDING, self.sliding_layers_local), (LINEAR, self.linear_layers_local)):
            if count:
                stats.mixer_seconds[mixer] += count * mixer_us[mixer] * 1e-6

        lm_head_us = 0.0
        if self.is_last_stage:
            # The final norm runs over every token of the step (fused with the
            # last residual add) when the package has the fused kernel.
            final_norm_us = (
                self._elementwise("add_rmsnorm", T, h)
                if self.fused_add_norm
                else self._elementwise("rmsnorm", max(1, requests), h)
            )
            lm_head_us = self._gemm(
                max(1, requests), self.vocab_local, h,
                dtype=model.module_dtype("lm_head"),
            ) + final_norm_us

        with self._scaled(self.moe_layers_local):
            self._step_latent_post_us = self._latent_post_us(T)
        latent_post_us = self._step_latent_post_us * self.moe_layers_local
        self._step_attn_res_us = {}
        final_attn_res_us = 0.0
        if model.attn_res_block_size:
            b = model.attn_res_block_size
            for layer in stage_layer_range(model.num_layers, 1, 0):
                self._step_attn_res_us[layer] = (
                    self._attn_res_us(T, math.ceil(layer / b) + 1) if layer else 0.0,
                    self._attn_res_us(T, layer // b + 2),
                )
            final_attn_res_us = self._attn_res_us(T, math.ceil(model.num_layers / b) + 1)
        attn_res_us = sum(a + b for a, b in self._step_attn_res_us.values())
        lm_head_us += final_attn_res_us
        overhead_us = self.device.step_overhead_us.value
        self._step_components = {
            "gemm": layer_gemm_us,
            "attention": layer_attention_us,
            "elementwise": layer_elem_us,
            "moe": moe_us,
            "shared_expert": shared_expert_us,
            "lm_head": lm_head_us,
            "overhead": overhead_us,
        }

        stats.record_component("gemm", layer_gemm_us * 1e-6)
        stats.record_component("attention", layer_attention_us * 1e-6)
        stats.record_component("elementwise", layer_elem_us * 1e-6)
        stats.record_component("moe", moe_us * 1e-6)
        stats.record_component("shared_expert", shared_expert_us * 1e-6)
        stats.record_component("lm_head", lm_head_us * 1e-6)
        stats.record_component("overhead", overhead_us * 1e-6)
        if model.routed_expert_hidden_size:
            stats.record_component("latent_moe_post", latent_post_us * 1e-6)
            self._step_components["latent_moe_post"] = latent_post_us
        if model.attn_res_block_size:
            stats.record_component("attention_residual", attn_res_us * 1e-6)
            self._step_components["attention_residual"] = attn_res_us

        compute_s = (
            layer_gemm_us + layer_attention_us + layer_elem_us + moe_us
            + shared_expert_us + lm_head_us + overhead_us + latent_post_us + attn_res_us
        ) * 1e-6
        comm_s = self._communication(T, moe_comm_bytes)
        stats.record_component("comm", comm_s)
        self._step_components["comm"] = comm_s * 1e6
        phased_moe = (
            model.is_moe and model.moe.routing.synthetic_mode == "token_layer_uniform"
            and (model.is_hybrid or (model.is_mla and model.weight_components
                 and all(mixer == FULL for mixer in model.layer_mixers)))
        )
        phased_dense = (not model.is_moe and model.weight_components
                        and all(mixer == FULL for mixer in model.layer_mixers))
        if ((phased_moe or phased_dense)
                and self.parallel_config.pipeline_parallel_size == 1 and not self.ep_enabled):
            self._build_layer_phase_budget(
                mixer_us=mixer_us,
                attn_gemm_us=attn_gemm_us, attn_elem_us=attn_elem_us,
                linear_gemm_us=linear_gemm_us, linear_elem_us=linear_elem_us,
                dense_ffn_gemm_us=dense_ffn_gemm_us,
                dense_ffn_gemm_by_layer_us=dense_ffn_gemm_by_layer_us,
                dense_ffn_elem_us=dense_ffn_elem_us,
                router_us=router_us, moe_elem_us=moe_elem_us,
                shared_expert_us=shared_expert_us,
                lm_head_us=lm_head_us, overhead_us=overhead_us,
                comm_us=comm_s * 1e6,
                total_us=(compute_s + comm_s) * 1e6,
            )
        return compute_s + comm_s

    def _build_layer_phase_budget(self, **parts: float | Mapping[str, float]) -> None:
        model = self.model
        comm_count = (
            self.mixer_layers_local + self.dense_layers_local + self.moe_layers_local
            if self.tp > 1 else 0
        )
        per_collective_us = (parts["comm_us"] - getattr(self, "_step_latent_comm_us", 0.0) * self.moe_layers_local) / comm_count if comm_count else 0.0
        shared_per_layer_us = (
            parts["shared_expert_us"] / self.moe_layers_local
            if self.moe_layers_local else 0.0
        )
        budgets = []
        for layer in stage_layer_range(model.num_layers, 1, 0):
            mixer = model.layer_mixers[layer]
            ffn = model.layer_ffns[layer]
            if mixer == LINEAR:
                mixer_pre, mixer_post = self._linear_phase_parts
                mixer_core = parts["mixer_us"][LINEAR]
            elif mixer in {FULL, SLIDING}:
                mixer_pre, mixer_post = self._attention_phase_parts
                mixer_core = parts["mixer_us"][mixer]
            else:
                mixer_pre = mixer_core = mixer_post = 0.0
            budgets.append({
                **({"attn_res_pre_us": self._step_attn_res_us[layer][0], "attn_res_post_us": self._step_attn_res_us[layer][1]} if model.attn_res_block_size else {}),
                **({"ffn_latent_post_us": self._step_latent_post_us if ffn == MOE_FFN else 0.0, "ffn_latent_comm_us": getattr(self, "_step_latent_comm_us", 0.0) if ffn == MOE_FFN else 0.0} if model.routed_expert_hidden_size else {}),
                "layer": layer,
                "mixer_kind": mixer,
                "ffn_kind": ffn,
                "mixer_pre_us": mixer_pre,
                "mixer_core_us": mixer_core,
                "mixer_post_us": mixer_post,
                "mixer_compute_us": mixer_pre + mixer_core + mixer_post,
                "mixer_comm_us": per_collective_us if self.tp > 1 and mixer != "none" else 0.0,
                "ffn_router_us": (
                    parts["router_us"] + parts["moe_elem_us"] if ffn == MOE_FFN else 0.0
                ),
                "ffn_expert_us": self._step_moe_cost_us.get(layer, 0.0) if ffn == MOE_FFN else 0.0,
                "ffn_shared_us": shared_per_layer_us if ffn == MOE_FFN else 0.0,
                "ffn_dense_us": (
                    parts["dense_ffn_gemm_by_layer_us"].get(
                        layer, parts["dense_ffn_gemm_us"]
                    ) + parts["dense_ffn_elem_us"]
                    if ffn == DENSE_FFN else 0.0
                ),
                "ffn_comm_us": per_collective_us if self.tp > 1 and ffn != NO_FFN else 0.0,
            })
        allocated = sum(
            sum(value for key, value in budget.items()
                if key.endswith("_us") and key != "mixer_compute_us")
            for budget in budgets
        ) + parts["lm_head_us"] + parts["overhead_us"]
        residual = parts["total_us"] - allocated
        if not math.isclose(residual, 0.0, abs_tol=1e-6, rel_tol=1e-9):
            raise ConfigurationError(f"layer phase budget does not conserve step latency: {residual} us")
        self._step_layer_phase_budget_us = budgets
        self._step_overhead_budget_us = max(0.0, parts["overhead_us"] + residual)

    def _attention_projections(self, T: int) -> tuple[float, float]:
        """GEMM and elementwise time of one layer's attention block outside the core."""
        model = self.model
        h = model.hidden_size
        if not model.is_mla:
            attention_dtype = model.module_dtype("attention")
            local_q_projected = self.q_dim_local * (2 if model.attn_output_gate else 1)
            pre_gemm = self._gemm(T, local_q_projected + 2 * self.kv_dim_local, h,
                                  dtype=attention_dtype)
            post_gemm = self._gemm(T, h, self.q_dim_local, dtype=attention_dtype)
            norm_us, residual_us = self._pre_norm(T, h)
            pre_elem = norm_us + self._elementwise("rope", T, self.q_dim_local + self.kv_dim_local)
            if model.qk_norm:
                # Per-head RMSNorm of q and k: same bytes as one row per token.
                pre_elem += self._elementwise("rmsnorm", T, self.q_dim_local) + self._elementwise("rmsnorm", T, self.kv_dim_local)
            self._attention_phase_parts = (pre_gemm + pre_elem, post_gemm + residual_us)
            return pre_gemm + post_gemm, pre_elem + residual_us
        # MLA (vLLM DeepseekV2MLAAttention): q_a/kv_a are replicated, q_b,
        # kv_b and o_proj are sharded by heads. kv_b is priced as one GEMM;
        # the absorbed decode path does the same FLOPs as per-head BMMs.
        lora_q = model.q_lora_rank
        pre_gemm = (
            self._gemm(T, lora_q, h) + self._gemm(T, self.q_dim_local, lora_q)
            if lora_q
            else self._gemm(T, self.q_dim_local, h)
        )
        pre_gemm += self._gemm(T, model.kv_lora_rank + model.qk_rope_head_dim, h)
        pre_gemm += self._gemm(T, self.heads_local * (model.qk_nope_head_dim + model.v_head_dim), model.kv_lora_rank)
        post_gemm = self._gemm(T, h, self.attn_out_dim_local)
        gate_gemm = self._gemm(T, self.attn_out_dim_local, h) if model.mla_output_gate else 0.0
        post_gemm += gate_gemm
        norm_us, residual_us = self._pre_norm(T, h)
        pre_elem = (
            norm_us
            + self._elementwise("rmsnorm", T, model.kv_lora_rank)
            + (self._elementwise("rmsnorm", T, lora_q) if lora_q else 0.0)
            + (0.0 if model.mla_nope else self._elementwise("rope", T, (self.heads_local + 1) * model.qk_rope_head_dim))
        )
        gate_elem = self._elementwise("sigmoid", T, self.attn_out_dim_local) + self._elementwise("multiply", T, self.attn_out_dim_local) if model.mla_output_gate else 0.0
        self._attention_phase_parts = (pre_gemm + pre_elem, post_gemm + residual_us + gate_elem)
        return pre_gemm + post_gemm, pre_elem + residual_us + gate_elem

    def _linear_projections(self, T: int) -> tuple[float, float]:
        """GEMM and elementwise time of one linear-attention layer outside its recurrent core."""
        spec = self.model.linear_attention
        h = self.model.hidden_size
        large_dtype = self.model.module_dtype("gdn_large")
        gate_dtype = self.model.module_dtype("gdn_gate")
        if spec.kind == "gdn" and "gdn_gate" in self.model.module_dtypes:
            _, local_values = spec.local(self.tp)
            gate_width = 2 * local_values
            pre_gemm = (
                self._gemm(T, spec.input_projection_features(self.tp) - gate_width,
                           h, dtype=large_dtype)
                + self._gemm(T, gate_width, h, dtype=gate_dtype)
            )
        else:
            pre_gemm = self._gemm(T, spec.input_projection_features(self.tp) - (spec.output_projection_features(self.tp) if spec.full_rank_output_gate else 0), h,
                                  dtype=large_dtype)
        for n, k in spec.low_rank_gate_gemms(self.tp):
            pre_gemm += self._gemm(T, n, k, dtype=gate_dtype)
        post_gemm = self._gemm(T, h, spec.output_projection_features(self.tp),
                               dtype=large_dtype)
        if spec.full_rank_output_gate:
            post_gemm += self._gemm(T, spec.output_projection_features(self.tp), h, dtype=gate_dtype)
        norm_us, residual_us = self._pre_norm(T, h)
        post_elem = (
            self._elementwise("rmsnorm", T, spec.output_projection_features(self.tp))
            + residual_us
        )
        if spec.full_rank_output_gate:
            post_elem += self._elementwise("sigmoid", T, spec.output_projection_features(self.tp)) + self._elementwise("multiply", T, spec.output_projection_features(self.tp))
        self._linear_phase_parts = (pre_gemm + norm_us, post_gemm + post_elem)
        return pre_gemm + post_gemm, norm_us + post_elem

    def _linear_core(self, phase: str, batch: int, tokens: int) -> float:
        """Recurrent core (conv + scan / state update) of one linear-attention layer."""
        spec = self.model.linear_attention
        nk, nv = spec.local(self.tp)
        key = {
            "kind": spec.kind,
            "phase": phase,
            "batch_size": int(batch),
            "num_k_heads": nk,
            "head_k_dim": spec.head_k_dim,
            "num_v_heads": nv,
            "head_v_dim": spec.head_v_dim,
            "chunk_size": spec.chunk_size,
            "conv_channels": spec.conv_channel_count(self.tp),
            "conv_kernel": spec.conv_kernel,
            "state_dtype": spec.state_dtype,
            "act_dtype": self.model.activation_dtype,
        }
        if phase == "context":
            key["input_seq_len"] = int(tokens)
        return self._query("linear_attention", key).latency_us

    def _communication(self, tokens: int, moe_comm_bytes: int) -> float:
        if self.communicator is None:
            return 0.0
        hidden_bytes = int(tokens * self.model.hidden_size * self.activation_bytes)
        latency = 0.0
        self._step_latent_comm_us = 0.0
        if self.tp > 1:
            self.communicator.record_tp_shard()
            # Row-parallel output projection and FFN down projection each
            # synchronize the hidden state: one all-reduce after attention in
            # every layer, one after the FFN in dense layers and in MoE layers
            # sharded with pure TP. Expert-parallel MoE layers replace the
            # FFN all-reduce with dispatch/combine all-to-all below.
            allreduce_count = self.mixer_layers_local + self.dense_layers_local
            if not self.ep_enabled:
                allreduce_count += self.moe_layers_local
            latency += self.communicator.estimate_tp_collective(hidden_bytes, count=allreduce_count)
            self._step_work["comm_bytes"] += hidden_bytes * allreduce_count
            if self.model.routed_expert_hidden_size and not self.ep_enabled:
                latent_bytes = int(tokens * self.model.routed_expert_hidden_size * self.activation_bytes)
                extra = self.communicator.estimate_tp_collective(latent_bytes, count=self.moe_layers_local)
                self._step_latent_comm_us = extra * 1e6 / self.moe_layers_local
                latency += extra
                self._step_work["comm_bytes"] += latent_bytes * self.moe_layers_local
        if self.ep_enabled and moe_comm_bytes > 0 and self.moe_layers_local:
            # One dispatch + one combine per MoE layer; measured DeepEP rows are
            # keyed by this rank's token count and the expert configuration.
            latency += self.communicator.estimate_ep_all2all(
                moe_comm_bytes,
                count=self.moe_layers_local,
                num_tokens=tokens,
                hidden_size=self.model.hidden_size,
                top_k=self.model.moe.num_experts_per_tok,
                num_experts=self.model.moe.num_experts,
                activation_bytes=self.activation_bytes,
            )
        if self.ep_enabled and moe_comm_bytes > 0 and self.moe_layers_local:
            self._step_work["comm_bytes"] += 2 * moe_comm_bytes * self.moe_layers_local
        if self.parallel_config.pipeline_parallel_size > 1:
            latency += self.communicator.estimate_pp_stage_transfer(hidden_bytes)
            self._step_work["comm_bytes"] += hidden_bytes
        return latency

    # -- operator queries -------------------------------------------------------

    def _gemm(self, m: int, n: int, k: int, *, dtype: str | None = None) -> float:
        if m <= 0 or n <= 0 or k <= 0:
            return 0.0
        return self._query(
            "gemm", {"dtype": dtype or self.model.dtype, "m": int(m), "n": int(n), "k": int(k)}
        ).latency_us

    def _pre_norm(self, tokens: int, hidden: int) -> tuple[float, float]:
        """(norm, residual add) time of a sublayer's pre-norm; the add is inside the norm when fused."""
        if self.fused_add_norm:
            return self._elementwise("add_rmsnorm", tokens, hidden), 0.0
        return self._elementwise("rmsnorm", tokens, hidden), self._elementwise("residual_add", tokens, hidden)

    def _elementwise(self, op_name: str, tokens: int, hidden: int) -> float:
        if tokens <= 0 or hidden <= 0:
            return 0.0
        return self._query(
            "elementwise",
            {"op_name": op_name, "dtype": self.model.activation_dtype, "num_tokens": int(tokens), "hidden_size": int(hidden)},
        ).latency_us

    def _attention_prefill(self, batch: int, q_len: int, kv_len: int, window: int = 0) -> float:
        model = self.model
        # MLA prefill runs regular attention over decompressed K/V
        # (heads x (qk_nope + qk_rope)); decode runs on the latent (below).
        kv_heads = self.heads_local if model.is_mla else self.kv_heads_local
        head_dim = model.qk_head_dim
        key = {
            "attn_dtype": model.activation_dtype,
            "kv_cache_dtype": model.kv_cache_dtype,
            "batch_size": int(batch),
            "input_seq_len": int(q_len),
            "num_heads": self.heads_local,
            "num_kv_heads": kv_heads,
            "head_dim": head_dim,
            "window_size": window,
        }
        if kv_len > q_len and not model.is_mla and self.package and self.package.tables.get("prefix_attention"):
            return self._query("prefix_attention", {**key, "cached_seq_len": int(kv_len - q_len)}).latency_us
        latency = self._query("context_attention", key).latency_us
        if kv_len > q_len:
            # Prefix-cache hit: queries attend to cached keys as well. Scale by
            # the analytical work ratio because tables assume kv_len == q_len.
            base = context_attention_work(batch, q_len, self.heads_local, kv_heads, head_dim, model.activation_dtype, model.kv_cache_dtype, window)
            full_keys = float(min(kv_len, window) if window else kv_len)
            # queries q_len each attend to (kv_len - q_len) cached keys + causal part of their own block
            full_flops = 4.0 * batch * q_len * ((kv_len - q_len) + 0.5 * q_len) * self.q_dim_local
            if window:
                full_flops = min(full_flops, 4.0 * batch * q_len * full_keys * self.q_dim_local)
            if base.flops > 0:
                latency *= max(1.0, full_flops / base.flops)
        return latency

    def _attention_decode(self, batch: int, context_len: int, window: int = 0) -> float:
        model = self.model
        key = {
            "attn_dtype": model.activation_dtype,
            "kv_cache_dtype": model.kv_cache_dtype,
            "batch_size": int(batch),
            "context_len": int(context_len),
            "num_heads": self.heads_local,
            "num_kv_heads": self.kv_heads_local,
            # MLA decode (FlashMLA): every head attends to the shared latent.
            "head_dim": model.kv_cache_head_dim,
            "window_size": window,
        }
        return self._query("generation_attention", key).latency_us

    def _attention_mixed_decode(self, batch: int, context_len: int, prefill_tokens: int, window: int = 0) -> float:
        model = self.model
        key = {
            "attn_dtype": model.activation_dtype,
            "kv_cache_dtype": model.kv_cache_dtype,
            "decode_batch": int(batch),
            "context_len": int(context_len),
            "prefill_tokens": int(prefill_tokens),
            "num_heads": self.heads_local,
            "num_kv_heads": self.kv_heads_local,
            "head_dim": model.kv_cache_head_dim,
            "window_size": window,
        }
        return self._query("mixed_decode_attention", key).latency_us

    def _moe_layers(self, tokens: int, requests: list[Request]) -> float:
        """Expert compute for all MoE layers on this rank, including straggler time."""
        model = self.model
        if self.expert_placement is None:
            return 0.0
        if model.moe.routing.synthetic_mode in {"token_layer_stratified", "token_layer_uniform", "token_hash_then_uniform"}:
            return self._moe_layers_stratified(requests)
        histogram = self.expert_routing.histogram_for_step(requests)
        per_rank_load = self._per_rank_load(histogram)
        imbalance = 1.0
        if per_rank_load:
            mean_load = sum(per_rank_load.values()) / max(1, self.expert_placement.ep_rank_count)
            max_load = max(per_rank_load.values())
            if mean_load > 0 and max_load > mean_load:
                imbalance = max_load / mean_load
        group_tokens = tokens * self.moe_token_multiplier
        base_key = {
            "dtype": self._routed_expert_execution_dtype(),
            "hidden_size": model.routed_expert_hidden_size or model.hidden_size,
            "inter_size": model.moe_intermediate_size,
            "top_k": model.moe.num_experts_per_tok,
            "num_experts": model.moe.num_experts,
            "tp_size": self.moe_tp,
            "ep_size": self.moe_ep,
        }
        balanced = self._query_moe({**base_key, "num_tokens": max(1, int(round(group_tokens)))})
        compute_s = balanced.latency_us * self.moe_layers_local * 1e-6
        straggler_s = 0.0
        if imbalance > 1.0:
            # The step waits for the busiest expert rank. Its load equals a
            # balanced layer fed with ``imbalance`` times as many tokens, which
            # keeps memory-bound small batches from being over-scaled.
            with self._scaled(0):  # the straggler estimate is not extra work
                busiest = self._query_moe({**base_key, "num_tokens": max(1, int(round(group_tokens * imbalance)))})
            straggler_s = max(0.0, busiest.latency_us - balanced.latency_us) * self.moe_layers_local * 1e-6
        all2all_s = 0.0  # recorded by the communicator separately
        self.moe_stats.record_step(
            histogram=histogram,
            per_rank_load=per_rank_load,
            compute_latency=compute_s,
            all2all_latency=all2all_s,
            straggler_latency=straggler_s,
            all2all_event_count=1 if (self.ep_enabled and self.moe_layers_local) else 0,
        )
        return (compute_s + straggler_s) * 1e6

    def _router_extra_us(self, tokens: int) -> float:
        width = self.model.routed_expert_hidden_size
        return self._gemm(tokens, width, self.model.hidden_size) if width else 0.0

    def _latent_post_us(self, tokens: int) -> float:
        width = self.model.routed_expert_hidden_size
        if not width:
            return 0.0
        return (self._elementwise("rmsnorm", tokens, width) if self.model.latent_moe_use_norm else 0.0) + self._gemm(tokens, self.model.hidden_size, math.ceil(width / self.tp))

    def _attn_res_us(self, tokens: int, candidates: int) -> float:
        # Explicit analytical fused reduction assumption, not a measured kernel.
        if not candidates:
            return 0.0
        h = self.model.hidden_size
        return (self._elementwise("rmsnorm", tokens * candidates, h)
                + self._gemm(tokens * candidates, 1, h)
                + self._elementwise("softmax", tokens, candidates)
                + self._gemm(tokens, h, candidates))


    def _routed_expert_execution_dtype(self) -> str:
        return self.model.module_dtype("routed_expert")

    def _dense_ffn_extra_us(self, tokens: int, dtype: str, layer_count: int) -> float:
        return 0.0

    def _moe_layers_stratified(self, requests: list[Request]) -> float:
        """Analytical MoE cost from the actual per-layer synthetic expert union.

        The shared token stream is keyed only by request/position/layer/seed,
        never TP rank or batch order. EP placement of that union needs a
        separate local-expert mapping and is deliberately rejected here;
        the approved M1/M2 first-round mapping is TP with EP=1.
        """
        if self.ep_enabled:
            raise ConfigurationError("token_layer_stratified routing currently requires EP=1")
        model = self.model
        layers = self.expert_placement.moe_layers_for_pp_rank(self.rank_info.pp_rank)
        actual_tokens = sum(int(req.step_tokens) for req in requests)
        if actual_tokens <= 0 or not layers:
            return 0.0
        total_us = 0.0
        for layer in layers:
            histogram = self.expert_routing.histogram_for_step(requests, layer_index=layer)
            active = len(histogram)
            self._step_moe_union[layer] = active
            self.moe_expert_ids_by_layer[layer] = tuple(sorted(histogram))
            key = {
                "dtype": self._routed_expert_execution_dtype(),
                "distribution": "uniform",
                "num_tokens": actual_tokens,
                "hidden_size": model.routed_expert_hidden_size or model.hidden_size,
                "inter_size": model.moe_intermediate_size,
                "top_k": model.moe.num_experts_per_tok,
                "num_experts": model.moe.num_experts,
                "tp_size": self.moe_tp,
                "ep_size": 1,
            }
            # The caller's _scaled(moe_layers_local) covers router/norm work;
            # each explicit layer's expert work needs scale one, not L again.
            with self._scaled(1 / self.moe_layers_local):
                self._account(
                    "moe", key, ("moe-stratified", tuple(sorted(key.items())), active),
                    gated=model.gated, active_experts=active,
                )
            estimate = self._analytical(
                "moe", key, gated=model.gated, active_experts=active
            )
            self.stats.record("moe", "analytical")
            situ_us = 0.0
            if model.activation == "situ":
                with self._scaled(1 / self.moe_layers_local):
                    situ_us = self._elementwise("situ", actual_tokens * model.moe.num_experts_per_tok, math.ceil(model.moe_intermediate_size / self.moe_tp))
            total_us += estimate.latency_us + situ_us
            self._step_moe_cost_us[layer] = estimate.latency_us + situ_us
            self.moe_stats.record_step(
                histogram=histogram,
                per_rank_load=self._per_rank_load(histogram),
                compute_latency=estimate.latency_us * 1e-6,
                all2all_latency=0.0,
                straggler_latency=0.0,
                all2all_event_count=0,
            )
        return total_us

    def _query_moe(self, base_key: Mapping[str, Any]) -> OperatorEstimate:
        work_key = {**base_key, "distribution": self.moe_distributions[0]}
        self._account("moe", work_key, ("moe-work", tuple(sorted(base_key.items()))), gated=self.model.gated)
        last_error: MissingOperatorDataError | None = None
        if self.lookup is not None and self.fallback != "analytical_only":
            for distribution in self.moe_distributions:
                key = {**base_key, "distribution": distribution}
                cached = self._cache.get(("moe", tuple(sorted(key.items()))))
                if cached is not None:
                    self.stats.record("moe", cached.match_type)
                    return cached
                try:
                    result = self.lookup.lookup("moe", key)
                except MissingOperatorDataError as exc:
                    last_error = exc
                    continue
                estimate = self._for_device(
                    "moe", key, OperatorEstimate(result.latency_us, result.match_type, result.source_id)
                )
                self._remember(("moe", tuple(sorted(key.items()))), estimate)
                self.stats.record("moe", estimate.match_type)
                return estimate
        key = {**base_key, "distribution": self.moe_distributions[0]}
        if last_error is None:
            last_error = MissingOperatorDataError("moe", key, "no moe table", kind="table_absent")
        if self.fallback == "table_only":
            raise last_error
        self.stats.record_missing(last_error)
        return self._analytical("moe", key, **self._context("moe"))

    def _query(self, table: str, key: Mapping[str, Any]) -> OperatorEstimate:
        identity = (table, tuple(sorted(key.items())))
        self._account(table, key, identity, **self._context(table))
        cached = self._cache.get(identity)
        if cached is not None:
            self.stats.record(table, cached.match_type)
            return cached
        estimate: OperatorEstimate | None = None
        if self.lookup is not None and self.fallback != "analytical_only":
            try:
                result = self.lookup.lookup(table, key)
                estimate = self._for_device(
                    table, key, OperatorEstimate(result.latency_us, result.match_type, result.source_id)
                )
            except MissingOperatorDataError as exc:
                if self.fallback == "table_only":
                    raise
                self.stats.record_missing(exc)
        if estimate is None:
            estimate = self._analytical(table, key, **self._context(table))
        self._remember(identity, estimate)
        self.stats.record(table, estimate.match_type)
        return estimate

    def _context(self, table: str) -> dict[str, Any]:
        """Model facts the analytical formulas need beyond the table key."""
        context: dict[str, Any] = {"gated": self.model.gated}
        if table == "generation_attention" and self.model.is_mla:
            context["kv_shared"] = True  # one latent serves as K and V
        return context

    def _analytical(self, table: str, key: Mapping[str, Any], **context: Any) -> OperatorEstimate:
        calibration = self._calibrations.get(table) or self._calibrations.get("default")
        result = self.analytical.estimate(table, key, self.device, calibration, **context)
        return OperatorEstimate(result.latency_us, "analytical", result.source_id)

    def _analytical_reference_us(self, table: str, key: Mapping[str, Any]) -> float | None:
        """Uncalibrated analytical latency used as the growth reference for extrapolation.

        Extrapolation happens on the device the tables were measured on; the
        result is moved to a derived device afterwards by ``_for_device``.
        """
        try:
            return self.analytical.estimate(
                table, key, self.table_device or self.device, Calibration(), **self._context(table)
            ).latency_us
        except Exception:
            return None

    def _for_device(self, table: str, key: Mapping[str, Any], estimate: OperatorEstimate) -> OperatorEstimate:
        """Move a table estimate from the measured device to ``self.device``."""
        if self.table_device is None:
            return estimate
        target = self.analytical.estimate(table, key, self.device, Calibration(), **self._context(table)).latency_us
        reference = self.analytical.estimate(
            table, key, self.table_device, Calibration(), **self._context(table)
        ).latency_us
        if reference <= 0:
            return estimate
        self.stats.variant_scaled_counts[table] += 1
        return OperatorEstimate(estimate.latency_us * target / reference, estimate.match_type, estimate.source_id)

    def _remember(self, identity: tuple, estimate: OperatorEstimate) -> None:
        if len(self._cache) >= self._CACHE_LIMIT:
            self._cache.clear()
        self._cache[identity] = estimate

    def _per_rank_load(self, histogram: Mapping[int, int]) -> dict[int, int]:
        if self.expert_placement is None:
            return {}
        if self._expert_to_rank is None:
            mapping: dict[int, int] = {}
            for ep_rank, experts in self.expert_placement.rank_to_experts.items():
                for expert_id in experts:
                    mapping[expert_id] = ep_rank
            self._expert_to_rank = mapping
        per_rank: dict[int, int] = {}
        for expert_id, count in histogram.items():
            ep_rank = self._expert_to_rank.get(expert_id)
            if ep_rank is None:
                continue
            per_rank[ep_rank] = per_rank.get(ep_rank, 0) + count
        return per_rank


def collective_model_for(
    device: DeviceSpec,
    placement,
    links,
    package: OperatorDataPackage | None,
    *,
    fallback: str = "table_first",
    missing_report: MissingShapeReport | None = None,
) -> CollectiveModel:
    """Build the collective model a worker on ``device`` should use.

    ``fallback`` and ``missing_report`` are the worker's operator-table policy
    and checklist, so communication misses are reported (or rejected under
    ``table_only``) exactly like compute misses.
    """
    has_comm_tables = package is not None and bool({"collective", "ep_all2all"} & set(package.tables))
    measured = OperatorLookup(package) if has_comm_tables else None
    launch_us = device.analytical.get("collective_launch_us")
    return CollectiveModel(
        placement.topology,
        links,
        family=device.family,
        measured_lookup=measured,
        launch_us=float(launch_us) if launch_us is not None else None,
        fallback=fallback,
        missing_report=missing_report,
    )
