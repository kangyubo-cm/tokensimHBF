from __future__ import annotations

import random
import os
import math
import hashlib
import numpy as np
from collections import Counter
from dataclasses import replace
from types import MappingProxyType
from typing import Any, Mapping

from TokenSim.errors import WorkloadValidationError
from TokenSim.llm.llm_request import Request
from TokenSim.moe.config import MoEModelConfig, RoutingConfig


def normalize_expert_histogram(
    value: Any,
    *,
    num_experts: int,
    request_id: int | None = None,
) -> dict[int, int]:
    if value is None:
        return {}
    items: list[tuple[Any, Any]]
    if isinstance(value, dict):
        items = list(value.items())
    elif isinstance(value, list):
        if all(isinstance(item, int) for item in value):
            counter = Counter(int(item) for item in value)
            items = list(counter.items())
        elif all(
            isinstance(item, (list, tuple)) and len(item) == 2 for item in value
        ):
            items = [(item[0], item[1]) for item in value]
        else:
            raise _invalid_histogram(request_id, "must be a dict or [expert, count] list")
    else:
        raise _invalid_histogram(request_id, "must be a dict or list")

    histogram: dict[int, int] = {}
    for expert_id_raw, count_raw in items:
        try:
            expert_id = int(expert_id_raw)
            count = int(count_raw)
        except (TypeError, ValueError) as exc:
            raise _invalid_histogram(request_id, "expert ids and counts must be integers") from exc
        if expert_id < 0 or expert_id >= num_experts:
            raise _invalid_histogram(
                request_id,
                f"expert id {expert_id} outside [0, {num_experts})",
            )
        if count < 0:
            raise _invalid_histogram(request_id, "expert counts must be non-negative")
        if count:
            histogram[expert_id] = histogram.get(expert_id, 0) + count
    return histogram


_MASK64 = (1 << 64) - 1
_REQUEST_SALT = 0xD1B54A32D192ED03
_LAYER_SALT = 0xABC98388FB8FAC03
_POSITION_SALT = 0x8CB92BA72F3D8DD7
_CHOICE_SALT = 0x9E3779B97F4A7C15
_ATTEMPT_SALT = 0xBF58476D1CE4E5B9


def _mix64_array(value: np.ndarray) -> np.ndarray:
    mask = np.uint64(_MASK64)
    value = (value + np.uint64(0x9E3779B97F4A7C15)) & mask
    value = ((value ^ (value >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)) & mask
    value = ((value ^ (value >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)) & mask
    return value ^ (value >> np.uint64(31))


def _uniform_topk_picks(base: np.ndarray, experts: int, top_k: int) -> list[np.ndarray]:
    """Per-element top-k without replacement; the one definition of the stream.

    Every element is independent: its picks depend only on its own base value,
    so evaluating more tokens/layers in one array never changes any token.
    """
    picks: list[np.ndarray] = []
    for choice in range(top_k):
        attempt = np.zeros(base.shape, dtype=np.uint64)
        choice_salt = np.uint64(choice * _CHOICE_SALT & _MASK64)
        candidate = _mix64_array(base ^ choice_salt ^ attempt) % experts
        collision = np.zeros(base.shape, dtype=bool)
        for previous in picks:
            collision |= candidate == previous
        while bool(collision.any()):
            attempt[collision] += np.uint64(1)
            candidate[collision] = (
                _mix64_array(
                    base[collision] ^ choice_salt
                    ^ attempt[collision] * np.uint64(_ATTEMPT_SALT)
                ) % experts
            )
            collision[:] = False
            for previous in picks:
                collision |= candidate == previous
        picks.append(candidate)
    return picks


class StepRouteTable:
    """All synthetic uniform top-k routes of one scheduler step, computed once.

    The route of a token is keyed only by (seed, request, position, layer),
    so one vectorized evaluation over every scheduled token and every uniform
    MoE layer answers any sub-range query (whole-step backend histogram or an
    internal memory token bin) with exactly the per-call result.
    """

    def __init__(self, *, seed: int, experts: int, top_k: int,
                 segments: list[tuple[int, int, int]], layers: list[int]) -> None:
        self.identity = (int(seed), int(experts), int(top_k))
        self.experts = int(experts)
        self.top_k = int(top_k)
        self.layer_column = {int(layer): column for column, layer in enumerate(layers)}
        self.rows: dict[int, tuple[int, int, int]] = {}
        rid_terms = []
        positions = []
        offset = 0
        for request_id, start, count in segments:
            if count <= 0 or request_id in self.rows:
                continue
            self.rows[int(request_id)] = (int(start), int(count), offset)
            rid_terms.append(np.full(count, int(request_id) * _REQUEST_SALT & _MASK64,
                                     dtype=np.uint64))
            positions.append(np.arange(start, start + count, dtype=np.uint64))
            offset += count
        self.token_count = offset
        if not offset or not layers:
            self.picks = np.zeros((offset, len(layers), top_k), dtype=np.int64)
            return
        rid = np.concatenate(rid_terms)
        position_terms = np.concatenate(positions) * np.uint64(_POSITION_SALT)
        layer_terms = np.array([int(layer) * _LAYER_SALT & _MASK64 for layer in layers],
                               dtype=np.uint64)
        base = (np.uint64(int(seed) & _MASK64)
                ^ rid[:, None] ^ layer_terms[None, :] ^ position_terms[:, None])
        if os.environ.get("TOKENSIM_CPU_KERNELS", "0") == "1":
            from TokenSim.hardware import _cpu_kernels
            self.picks = np.empty((*base.shape, self.top_k), dtype=np.int64)
            _cpu_kernels.uniform_topk(base, self.experts, self.top_k, self.picks)
        else:
            self.picks = np.stack(
                _uniform_topk_picks(base, self.experts, self.top_k), axis=-1
            ).astype(np.int64)

    def _slice(self, request_id: int, start: int, count: int, layer: int):
        column = self.layer_column.get(int(layer))
        row = self.rows.get(int(request_id))
        if column is None or row is None:
            return None
        first, length, offset = row
        if start < first or start + count > first + length:
            return None
        begin = offset + start - first
        return self.picks[begin:begin + count, column, :]

    def histogram(self, request_id: int, start: int, count: int,
                  layer: int) -> dict[int, int] | None:
        picks = self._slice(request_id, start, count, layer)
        if picks is None:
            return None
        if count == 1:
            return dict.fromkeys(sorted(picks[0].tolist()), 1)
        counts = np.bincount(picks.ravel(), minlength=self.experts)
        experts = np.flatnonzero(counts)
        return dict(zip(experts.tolist(), counts[experts].tolist()))

    def union(self, segments: list[tuple[int, int, int]], layer: int) -> list[int] | None:
        """Sorted distinct experts of several (request, start, count) ranges."""
        parts = []
        for request_id, start, count in segments:
            if count <= 0:
                continue
            picks = self._slice(request_id, start, count, layer)
            if picks is None:
                return None
            parts.append(picks.ravel())
        if not parts:
            return []
        return np.unique(np.concatenate(parts) if len(parts) > 1 else parts[0]).tolist()


class StepRouteHistogramCache:
    """Immutable synthetic routes shared only during one scheduler step.

    Backend and all TP memory peers use the exact request/token interval key.
    Internal prefill bins naturally receive different keys from a whole-step
    union. The caller clears and unbinds this cache even when a step fails.
    """

    def __init__(self) -> None:
        self._items: dict[tuple, Mapping[int, int]] = {}
        self._unions: dict[tuple, list[int]] = {}
        self.table: StepRouteTable | None = None
        self.hits = 0
        self.misses = 0

    def install_table(self, table: StepRouteTable) -> None:
        self.table = table

    def get(self, key: tuple) -> Mapping[int, int] | None:
        value = self._items.get(key)
        if value is not None:
            self.hits += 1
        return value

    def put(self, key: tuple, value: dict[int, int]) -> Mapping[int, int]:
        frozen = MappingProxyType(dict(value))
        self._items[key] = frozen
        self.misses += 1
        return frozen

    def clear(self) -> None:
        self._items.clear()
        self._unions.clear()
        self.table = None


class ExpertRouting:
    # Synthetic histograms are deterministic in route_count; cap the memo so
    # pathological prefill length diversity cannot grow it unboundedly.
    _SYNTHETIC_CACHE_LIMIT = 4096

    def __init__(
        self,
        moe_config: MoEModelConfig,
        *,
        seed: int = 0,
        routing_config: RoutingConfig | None = None,
    ) -> None:
        self.moe_config = moe_config
        self.routing_config = replace(routing_config or moe_config.routing or RoutingConfig())
        self.random = random.Random(seed)
        self._synthetic_cache: dict[int, dict[int, int]] = {}
        self._normalized_cache: dict[int, dict[int, int]] = {}
        self.step_cache: StepRouteHistogramCache | None = None

    def histogram_for_step(self, requests: list[Request], layer_index: int | None = None) -> dict[int, int]:
        histogram: dict[int, int] = {}
        if not self.moe_config.enabled or not requests:
            return histogram
        for request in requests:
            has_supplied = any(getattr(request, key, None) is not None for key in (
                "prefill_expert_histogram" if request.is_prefill else "decode_expert_histogram",
                "expert_histogram",
            ))
            mode = self.routing_config.synthetic_mode
            if not has_supplied and mode == "token_hash_then_uniform":
                request_histogram = self.synthetic_histogram_for_range(
                    request, int(request.num_computed_tokens), self._step_token_count(request),
                    layer_index or 0,
                )
            elif not has_supplied and mode == "token_layer_uniform":
                request_histogram = self._uniform_request_histogram(request, layer_index or 0)
            elif not has_supplied and mode == "token_layer_stratified":
                request_histogram = self._stratified_request_histogram(request, layer_index or 0)
            else:
                request_histogram = self._request_histogram(request)
            for expert_id, count in request_histogram.items():
                histogram[expert_id] = histogram.get(expert_id, 0) + count
        return histogram

    @staticmethod
    def _mix64(value: int) -> int:
        mask = (1 << 64) - 1
        value = (value + 0x9E3779B97F4A7C15) & mask
        value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & mask
        value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & mask
        return value ^ (value >> 31)

    @staticmethod
    def _mix64_array(value: np.ndarray) -> np.ndarray:
        return _mix64_array(value)

    def _uniform_request_histogram(self, request: Request, layer_index: int) -> Mapping[int, int]:
        """Counter-based independent uniform top-k, without replacement per token."""
        return self.synthetic_histogram_range(
            request.id, int(request.num_computed_tokens), self._step_token_count(request), layer_index
        )

    def synthetic_histogram_range(
        self, request_id: int, start: int, count: int, layer_index: int
    ) -> Mapping[int, int]:
        """Same route stream for a scheduler step or an internal memory tile."""
        if count <= 0:
            return {}
        experts = self.moe_config.num_experts
        top_k = self.moe_config.num_experts_per_tok
        cache = self.step_cache
        key = None
        if cache is not None:
            config = self.routing_config
            key = (
                config.synthetic_mode, config.distribution, config.seed,
                tuple(config.hot_experts or ()), config.hot_expert_fraction,
                experts, top_k, int(request_id), int(start), int(count), int(layer_index),
            )
            cached = cache.get(key)
            if cached is not None:
                return cached
            table = cache.table
            if table is not None and table.identity == (
                int(config.seed), int(experts), int(top_k)
            ):
                histogram = table.histogram(request_id, start, count, layer_index)
                if histogram is not None:
                    return cache.put(key, histogram)
        positions = np.arange(
            start, start + count,
            dtype=np.uint64,
        )
        base = (
            np.uint64(self.routing_config.seed & _MASK64)
            ^ np.uint64(request_id * _REQUEST_SALT & _MASK64)
            ^ np.uint64(layer_index * _LAYER_SALT & _MASK64)
            ^ positions * np.uint64(_POSITION_SALT)
        )
        picks = _uniform_topk_picks(base, experts, top_k)
        counts = np.bincount(np.concatenate(picks).astype(np.int64), minlength=experts)
        histogram = {int(expert): int(value) for expert, value in enumerate(counts) if value}
        return cache.put(key, histogram) if cache is not None else histogram

    def synthetic_union(
        self, segments: list[tuple[int, int, int]], layer_index: int,
    ) -> list[int]:
        """Sorted distinct uniform-route experts of several token ranges.

        Equal to the sorted union of synthetic_histogram_range over the same
        ranges; TP peers sharing one step cache evaluate each union once.
        """
        cache = self.step_cache
        key = None
        if cache is not None:
            config = self.routing_config
            key = (config.seed, self.moe_config.num_experts,
                   self.moe_config.num_experts_per_tok, int(layer_index), tuple(segments))
            cached = cache._unions.get(key)
            if cached is not None:
                cache.hits += 1
                return cached
            table = cache.table
            if table is not None and table.identity == (
                int(config.seed), int(self.moe_config.num_experts),
                int(self.moe_config.num_experts_per_tok),
            ):
                union = table.union(list(segments), layer_index)
                if union is not None:
                    cache._unions[key] = union
                    return union
        experts: set[int] = set()
        for request_id, start, count in segments:
            experts.update(self.synthetic_histogram_range(request_id, start, count, layer_index))
        union = sorted(experts)
        if cache is not None:
            cache._unions[key] = union
        return union

    def synthetic_histogram_for_range(
        self, request: Request, start: int, count: int, layer_index: int,
    ) -> dict[int, int]:
        """Source-graded token-identity hash for early layers; later layers uniform.

        Anonymous trace block hashes preserve repeated synthetic identities,
        but the checkpoint's actual tid2eid table values and token IDs are not
        available. This route stream is stable across request batching and TP.
        """
        config = self.routing_config
        if layer_index >= config.hash_router_layers:
            return self.synthetic_histogram_range(request.id, start, count, layer_index)
        if count <= 0:
            return {}
        histogram: Counter[int] = Counter()
        experts = self.moe_config.num_experts
        top_k = self.moe_config.num_experts_per_tok
        for position in range(start, start + count):
            token_id = self.synthetic_token_id(request, position)
            base = self._mix64(token_id ^ (layer_index * 0xABC98388FB8FAC03) ^ config.seed)
            chosen: set[int] = set()
            for choice in range(top_k):
                attempt = 0
                while True:
                    expert = self._mix64(base ^ (choice * 0x9E3779B97F4A7C15)
                                         ^ (attempt * 0xBF58476D1CE4E5B9)) % experts
                    if expert not in chosen:
                        chosen.add(expert)
                        histogram[expert] += 1
                        break
                    attempt += 1
        return dict(histogram)

    def synthetic_token_id(self, request: Request, position: int) -> int:
        """Stable pseudo token identity from a trace block hash and offset."""
        config = self.routing_config
        if config.synthetic_vocab_size < 1:
            raise WorkloadValidationError("synthetic token identity needs a positive vocabulary size")
        block_index, offset = divmod(position, request.block_size)
        if position < request.prefill_len and request.hash_ids and block_index < len(request.hash_ids):
            identity = f"prompt:{request.hash_ids[block_index]}"
        elif (position >= request.prefill_len and request.output_hash_ids
              and (position - request.prefill_len) // request.block_size < len(request.output_hash_ids)):
            out_index = (position - request.prefill_len) // request.block_size
            identity = f"output:{request.output_hash_ids[out_index]}"
            offset = (position - request.prefill_len) % request.block_size
        else:
            identity = f"request:{request.id}:block:{block_index}"
        digest = int.from_bytes(hashlib.sha256(identity.encode()).digest()[:8], "big")
        return self._mix64(digest ^ offset ^ config.seed) % config.synthetic_vocab_size

    def _affine_route(self, request_id: int, layer_index: int, group: int) -> tuple[int, int]:
        experts = self.moe_config.num_experts
        seed = self.routing_config.seed
        value = self._mix64(
            seed ^ (request_id * 0xD1B54A32D192ED03)
            ^ (layer_index * 0xABC98388FB8FAC03)
            ^ (group * 0x8CB92BA72F3D8DD7)
        )
        offset = value % experts
        step = (value >> 32) % experts or 1
        while math.gcd(step, experts) != 1:
            step = (step + 1) % experts or 1
        return step, offset

    def _stratified_request_histogram(self, request: Request, layer_index: int) -> dict[int, int]:
        """Stable top-k stream, cheap to aggregate over long prefill chunks.

        An affine permutation of expert IDs changes by request/layer and by
        groups of ceil(E/k) token positions. Every token gets k distinct
        experts. Full groups cover all E once, plus at most k-1 repeated
        slots when E is not divisible by k. Chunk boundaries do not affect it.
        """
        experts = self.moe_config.num_experts
        top_k = self.moe_config.num_experts_per_tok
        group_tokens = math.ceil(experts / top_k)
        start = int(request.num_computed_tokens)
        end = start + self._step_token_count(request)
        histogram: dict[int, int] = {}
        complete_groups = 0
        for group in range(start // group_tokens, (end - 1) // group_tokens + 1):
            lo = max(start - group * group_tokens, 0)
            hi = min(end - group * group_tokens, group_tokens)
            stride, offset = self._affine_route(request.id, layer_index, group)
            if lo == 0 and hi == group_tokens:
                complete_groups += 1
                for slot in range(group_tokens * top_k - experts):
                    expert = (stride * slot + offset) % experts
                    histogram[expert] = histogram.get(expert, 0) + 1
                continue
            for token in range(lo, hi):
                for choice in range(top_k):
                    slot = (token * top_k + choice) % experts
                    expert = (stride * slot + offset) % experts
                    histogram[expert] = histogram.get(expert, 0) + 1
        if complete_groups:
            for expert in range(experts):
                histogram[expert] = histogram.get(expert, 0) + complete_groups
        return histogram

    def _request_histogram(self, request: Request) -> dict[int, int]:
        provided = None
        if request.is_prefill:
            provided = getattr(request, "prefill_expert_histogram", None)
        else:
            provided = getattr(request, "decode_expert_histogram", None)
        if provided is None:
            provided = getattr(request, "expert_histogram", None)
        token_count = self._step_token_count(request)
        if provided is not None:
            # Decode re-reads the same trace-provided histogram every step;
            # normalize once per request. Callers must not mutate the result.
            cached = self._normalized_cache.get(request.id)
            if cached is None:
                cached = normalize_expert_histogram(
                    provided,
                    num_experts=self.moe_config.num_experts,
                    request_id=request.id,
                )
                if len(self._normalized_cache) >= self._SYNTHETIC_CACHE_LIMIT:
                    self._normalized_cache.clear()
                self._normalized_cache[request.id] = cached
            total = request.prefill_compute_len if request.is_prefill else 1
            if 0 < token_count < total:
                # A prefill chunk routes its share of the prompt's histogram.
                return _scaled_histogram(cached, token_count / total)
            return cached
        return self.synthetic_histogram(token_count)

    @staticmethod
    def _step_token_count(request: Request) -> int:
        """Tokens the request routes in this step (``Request.step_tokens``)."""
        return int(request.step_tokens)

    def synthetic_histogram(self, token_count: int) -> dict[int, int]:
        route_count = max(0, int(token_count)) * self.moe_config.num_experts_per_tok
        if route_count == 0:
            return {}
        cached = self._synthetic_cache.get(route_count)
        if cached is None:
            distribution = self.routing_config.distribution
            if distribution in {"skew", "hot", "burst"}:
                cached = self._hot_histogram(route_count)
            else:
                cached = self._uniform_histogram(route_count)
            if len(self._synthetic_cache) >= self._SYNTHETIC_CACHE_LIMIT:
                self._synthetic_cache.clear()
            self._synthetic_cache[route_count] = cached
        # Callers treat histograms as read-only; returning the cached dict is safe.
        return cached

    def _uniform_histogram(self, route_count: int) -> dict[int, int]:
        histogram = {expert_id: 0 for expert_id in range(self.moe_config.num_experts)}
        for index in range(route_count):
            expert_id = index % self.moe_config.num_experts
            histogram[expert_id] += 1
        return {expert_id: count for expert_id, count in histogram.items() if count}

    def _hot_histogram(self, route_count: int) -> dict[int, int]:
        hot_experts = self.routing_config.hot_experts or [0]
        hot_experts = [
            expert_id
            for expert_id in hot_experts
            if 0 <= expert_id < self.moe_config.num_experts
        ]
        if not hot_experts:
            hot_experts = [0]
        hot_count = int(route_count * self.routing_config.hot_expert_fraction)
        cold_count = route_count - hot_count
        histogram: dict[int, int] = {}
        for index in range(hot_count):
            expert_id = hot_experts[index % len(hot_experts)]
            histogram[expert_id] = histogram.get(expert_id, 0) + 1
        cold_experts = [
            expert_id
            for expert_id in range(self.moe_config.num_experts)
            if expert_id not in set(hot_experts)
        ] or hot_experts
        for index in range(cold_count):
            expert_id = cold_experts[index % len(cold_experts)]
            histogram[expert_id] = histogram.get(expert_id, 0) + 1
        return histogram


def _scaled_histogram(histogram: dict[int, int], share: float) -> dict[int, int]:
    scaled = {expert_id: int(round(count * share)) for expert_id, count in histogram.items()}
    return {expert_id: count for expert_id, count in scaled.items() if count > 0}


def _invalid_histogram(request_id: int | None, detail: str) -> WorkloadValidationError:
    prefix = "expert histogram"
    if request_id is not None:
        prefix += f" for request {request_id}"
    return WorkloadValidationError(f"{prefix} {detail}")
