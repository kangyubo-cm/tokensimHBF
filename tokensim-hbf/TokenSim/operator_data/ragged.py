"""Optional measured ragged-batch correction owned by an operator package.

Device/model identifiers, geometry, feature weights and measured domain live
in the data file. The runtime never assumes a particular GPU or head layout.
Outside the observed domain it returns no correction rather than extrapolating.
"""
from __future__ import annotations

import heapq
import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Mapping

from TokenSim.errors import ConfigurationError


class RaggedAttentionProfile:
    FEATURES = ("batch", "mean_context", "tail_ratio", "cv")

    def __init__(self, data: Mapping):
        if data.get("schema_version") != 1:
            raise ConfigurationError("unsupported ragged profile schema")
        self.source_id = str(data["source_id"])
        self.geometry = dict(data["geometry"])
        self.weights = tuple(float(v) for v in data["feature_weights"])
        self.neighbors = int(data["neighbors"])
        self.epsilon = float(data["distance_epsilon"])
        self.quantization = tuple(float(v) for v in data.get("quantization", [1, 1, 1, 0.001]))
        self.batch_regimes = data.get("batch_regimes")
        self.refined_batch_regimes = data.get("refined_batch_regimes", {})
        self.max_context = data.get("max_context")
        if len(self.weights) != 4 or len(self.quantization) != 4 or self.neighbors < 1 or self.epsilon <= 0:
            raise ConfigurationError("invalid ragged profile interpolation settings")
        if any(v <= 0 or not math.isfinite(v) for v in (*self.weights, *self.quantization)):
            raise ConfigurationError("ragged profile weights/quantization must be positive")
        raw = []
        self.points = []
        self.groups = {}
        raw_groups = {}
        for row in data["measurements"]:
            values = (float(row["batch"]), float(row["mean_context"]),
                      float(row["max_context"]) / float(row["mean_context"]), float(row["cv"]))
            ratio = float(row["ratio"])
            if any(not math.isfinite(v) for v in (*values, ratio)) or min(values[:3]) <= 0 or values[3] < 0 or ratio <= 0:
                raise ConfigurationError("invalid ragged profile measurement")
            raw.append(values)
            point = (self._features(values), ratio)
            self.points.append(point)
            regime = str(row.get("regime", "default"))
            self.groups.setdefault(regime, []).append(point)
            raw_groups.setdefault(regime, []).append(values)
            refined = row.get("refined_regime")
            if refined is not None:
                refined_key = f"refined:{regime}:{refined}"
                self.groups.setdefault(refined_key, []).append(point)
                raw_groups.setdefault(refined_key, []).append(values)
        if not raw:
            raise ConfigurationError("ragged profile has no measurements")
        self.domain = tuple((min(v[i] for v in raw), max(v[i] for v in raw)) for i in range(4))
        self.regime_domains = {
            regime: tuple((min(v[i] for v in values), max(v[i] for v in values)) for i in range(4))
            for regime, values in raw_groups.items()
        }
        self.ratio_bounds = (min(r for _, r in self.points), max(r for _, r in self.points))

    @classmethod
    def load(cls, path: Path):
        return cls(json.loads(path.read_text()))

    def matches(self, geometry: Mapping) -> bool:
        return all(geometry.get(k) == v for k, v in self.geometry.items())

    def _features(self, values):
        return tuple(w * (math.log2(v) if i < 3 else v)
                     for i, (w, v) in enumerate(zip(self.weights, values)))

    def factor(self, contexts: list[int], geometry: Mapping) -> tuple[float, str]:
        if not self.matches(geometry):
            return 1.0, "geometry_mismatch"
        if not contexts or min(contexts) <= 0:
            return 1.0, "invalid_context"
        batch = len(contexts)
        if self.max_context is not None and max(contexts) > self.max_context:
            return 1.0, "outside_measured_domain"
        mean = sum(contexts) / batch
        variance = sum((v - mean) ** 2 for v in contexts) / batch
        if variance == 0:
            return 1.0, "uniform"
        values = (batch, mean, max(contexts) / mean, math.sqrt(variance) / mean)
        regime = str(self.batch_regimes.get(str(batch), "unknown")) if self.batch_regimes else "default"
        if regime not in self.groups:
            return 1.0, "outside_measured_regime"
        domain = self.regime_domains[regime]
        if any(v < lo or v > hi for v, (lo, hi) in zip(values, domain)):
            return 1.0, "outside_measured_domain"
        status = "measured_interpolation"
        refined = self.refined_batch_regimes.get(str(batch))
        if refined is not None:
            refined_key = f"refined:{regime}:{refined}"
            refined_domain = self.regime_domains.get(refined_key)
            if refined_domain and all(lo <= v <= hi for v, (lo, hi) in zip(values, refined_domain)):
                regime, domain = refined_key, refined_domain
                status = "measured_refined_interpolation"
            else:
                # A finer partition can be sparsely measured. Retain the
                # existing measured coarse estimate instead of abruptly
                # discarding all ragged overhead and returning a factor of 1.
                status = "measured_coarse_interpolation"
        # Quantization controls cache reuse only, and is bounded by the observed
        # domain so a rounded key cannot become an extrapolation.
        key = tuple(min(hi, max(lo, round(v / q) * q))
                    for v, q, (lo, hi) in zip(values, self.quantization, domain))
        return self._estimate(regime, key), status

    @lru_cache(maxsize=16384)
    def _estimate(self, regime: str, key: tuple[float, ...]) -> float:
        query = self._features(key)
        nearest = heapq.nsmallest(
            self.neighbors,
            ((sum((a - b) ** 2 for a, b in zip(point, query)), ratio)
             for point, ratio in self.groups[regime]),
            key=lambda row: row[0],
        )
        weights = [1 / (math.sqrt(d) + self.epsilon) ** 2 for d, _ in nearest]
        result = sum(w * ratio for w, (_, ratio) in zip(weights, nearest)) / sum(weights)
        return max(self.ratio_bounds[0], min(self.ratio_bounds[1], result))
