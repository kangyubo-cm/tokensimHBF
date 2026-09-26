"""Erase counts, not a calibrated physical lifetime predictor."""
from collections import Counter
import math

class WearTracker:
    def __init__(self, geometry):
        self.geometry = geometry
        self.erase_counts = Counter()

    def record_erase(self, block):
        self.geometry.pages_in(block)
        self.erase_counts[block] += 1

    def snapshot(self):
        n = self.geometry.block_count
        histogram = Counter(self.erase_counts.values())
        histogram[0] = n - len(self.erase_counts)
        mean = sum(self.erase_counts.values()) / n
        variance = sum(count * (wear - mean)**2 for wear, count in histogram.items()) / n
        return {"per_block_nonzero_erase_counts": {str(k): v for k, v in self.erase_counts.items()},
                "histogram_including_unworn_blocks": dict(sorted(histogram.items())),
                "mean": mean, "maximum": max(self.erase_counts.values(), default=0),
                "standard_deviation": math.sqrt(variance),
                "coefficient_of_variation": math.sqrt(variance) / mean if mean else None,
                "remaining_lifetime_days": None,
                "lifetime_status": "not_modeled_requires_PE_limit_retention_temperature_and_workload"}
