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
    pending_read_until_s: float = 0.0
    pending_write_until_s: float = 0.0

    def __post_init__(self) -> None:
        super().__post_init__()
        if (min(self.read_iops, self.write_iops, self.mixed_iops) <= 0
                or self.io_coalesce_bytes < self.page_bytes
                or self.io_coalesce_bytes % self.page_bytes):
            raise ConfigurationError("SSD controller needs positive IOPS and aligned IO coalescing")

    def io_commands(self, logical_bytes: int, physical_bytes: int,
                    io_mode: str) -> int:
        if io_mode == "scatter_pages":
            return physical_bytes // self.page_bytes
        if io_mode == "contiguous":
            return math.ceil(physical_bytes / self.io_coalesce_bytes)
        raise ConfigurationError("unsupported SSD command geometry")

    def reserve_plane(self, ready_s: float, logical_bytes: int, direction: str,
                      *, plane_start: int | None = None,
                      physical_bytes: int | None = None,
                      io_commands: int | None = None) -> Reservation:
        physical = (math.ceil(logical_bytes / self.page_bytes) * self.page_bytes
                    if physical_bytes is None else physical_bytes)
        commands = (self.io_commands(logical_bytes, physical, "contiguous")
                    if io_commands is None else io_commands)
        return super().reserve_plane(
            ready_s, logical_bytes, direction, plane_start=plane_start,
            physical_bytes=physical, io_commands=commands,
        )

    def reserve_bus(self, ready_s: float, logical_bytes: int, direction: str,
                    *, physical_bytes: int | None = None,
                    io_commands: int | None = None) -> Reservation:
        if direction not in {"read", "write"}:
            raise ConfigurationError("SSD IO direction must be read or write")
        physical = (math.ceil(logical_bytes / self.page_bytes) * self.page_bytes
                    if physical_bytes is None else physical_bytes)
        if physical < logical_bytes or physical % self.page_bytes:
            raise ConfigurationError("SSD physical bytes must cover logical whole pages")
        operations = (self.io_commands(logical_bytes, physical, "contiguous")
                      if io_commands is None else io_commands)
        pure_cap = self.read_iops if direction == "read" else self.write_iops
        opposite_until = (self.pending_write_until_s if direction == "read"
                          else self.pending_read_until_s)
        mixed = (ready_s < opposite_until
                 or (self.last_direction is not None
                     and self.last_direction != direction
                     and ready_s < self.shared_read_write_channel.available_s))
        iops_cap = min(pure_cap, self.mixed_iops) if mixed else pure_cap
        bandwidth = (self.read_bandwidth_bytes_per_s if direction == "read"
                     else self.write_bandwidth_bytes_per_s)
        duration = max(physical / bandwidth, operations / iops_cap)
        reservation = self.shared_read_write_channel.reserve_timed(
            ready_s, duration_s=duration, logical_bytes=logical_bytes,
            physical_bytes=physical, direction=direction,
        )
        self.last_direction = direction
        if direction == "read":
            self.pending_read_until_s = reservation.end_s
        else:
            self.pending_write_until_s = reservation.end_s
        return reservation
