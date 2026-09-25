"""A1 SSD controller service with separate latency, throughput and IOPS caps."""

from __future__ import annotations

import math
from dataclasses import dataclass

from TokenSim.errors import ConfigurationError
from TokenSim.hardware.memory_fabric import PagedMedia, Reservation


@dataclass
class SSDMedia(PagedMedia):
    read_iops: float = 0.0
    write_iops: float = 0.0
    mixed_iops: float = 0.0
    io_coalesce_bytes: int = 0
    last_direction: str | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if (min(self.read_iops, self.write_iops, self.mixed_iops) <= 0
                or self.io_coalesce_bytes < self.page_bytes
                or self.io_coalesce_bytes % self.page_bytes):
            raise ConfigurationError("SSD controller needs positive IOPS and aligned IO coalescing")

    def reserve_bus(self, ready_s: float, logical_bytes: int, direction: str,
                    *, physical_bytes: int | None = None) -> Reservation:
        if direction not in {"read", "write"}:
            raise ConfigurationError("SSD IO direction must be read or write")
        physical = (math.ceil(logical_bytes / self.page_bytes) * self.page_bytes
                    if physical_bytes is None else physical_bytes)
        if physical < logical_bytes or physical % self.page_bytes:
            raise ConfigurationError("SSD physical bytes must cover logical whole pages")
        operations = math.ceil(physical / self.io_coalesce_bytes)
        pure_cap = self.read_iops if direction == "read" else self.write_iops
        mixed = (self.last_direction is not None and self.last_direction != direction
                 and ready_s < self.shared_read_write_channel.available_s)
        iops_cap = min(pure_cap, self.mixed_iops) if mixed else pure_cap
        bandwidth = (self.read_bandwidth_bytes_per_s if direction == "read"
                     else self.write_bandwidth_bytes_per_s)
        duration = max(physical / bandwidth, operations / iops_cap)
        reservation = self.shared_read_write_channel.reserve_timed(
            ready_s, duration_s=duration, logical_bytes=logical_bytes,
            physical_bytes=physical, direction=direction,
        )
        self.last_direction = direction
        return reservation
