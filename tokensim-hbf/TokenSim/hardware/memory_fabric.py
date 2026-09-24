"""Bounded page media, directional links and shared near-memory resources.

This is a service-level fluid pipeline. A NAND page takes the slower of its
aggregate bandwidth service and the necessary plane waves; the two are never
added. Media, link and GPU entry can overlap after their first-page latency,
while each resource keeps its own queue. A local HBM read and write use one
bus, so their nominal one-direction bandwidths cannot add to twice the bus.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Hashable

from TokenSim.errors import ConfigurationError


@dataclass(frozen=True)
class Reservation:
    resource: str
    ready_s: float
    start_s: float
    end_s: float
    logical_bytes: int
    physical_bytes: int
    direction: str

    @property
    def queue_wait_s(self) -> float:
        return self.start_s - self.ready_s

    @property
    def busy_s(self) -> float:
        return self.end_s - self.start_s

    def as_resource_payload(self, *, tensor_class: str, occupancy_bytes: int | None = None) -> dict:
        is_read = self.direction == "read"
        return {
            "resource": self.resource,
            "tensor_class": tensor_class,
            "direction": self.direction,
            "logical_read_bytes": self.logical_bytes if is_read else 0,
            "logical_write_bytes": 0 if is_read else self.logical_bytes,
            "physical_read_bytes": self.physical_bytes if is_read else 0,
            "physical_write_bytes": 0 if is_read else self.physical_bytes,
            "queue_wait_s": self.queue_wait_s,
            "service_busy_s": self.busy_s,
            "exposed_stall_s": None,
            "occupancy_bytes": occupancy_bytes,
        }


@dataclass
class SerialResource:
    name: str
    bandwidth_bytes_per_s: float
    latency_s: float = 0.0
    available_s: float = 0.0
    busy_s: float = 0.0
    queue_wait_s: float = 0.0
    logical_bytes: int = 0
    physical_bytes: int = 0
    reservations: int = 0

    def __post_init__(self) -> None:
        if not math.isfinite(self.bandwidth_bytes_per_s) or self.bandwidth_bytes_per_s <= 0:
            raise ConfigurationError(f"resource {self.name!r} needs positive bandwidth")
        if self.latency_s < 0:
            raise ConfigurationError(f"resource {self.name!r} latency must be non-negative")

    def reserve(
        self, ready_s: float, *, logical_bytes: int, physical_bytes: int | None = None,
        direction: str = "read", min_duration_s: float = 0.0,
    ) -> Reservation:
        if direction not in {"read", "write"} or ready_s < 0 or logical_bytes < 0:
            raise ConfigurationError(f"resource {self.name!r}: invalid reservation")
        physical = logical_bytes if physical_bytes is None else physical_bytes
        if physical < logical_bytes:
            raise ConfigurationError("physical bytes cannot be fewer than logical bytes")
        duration = max(physical / self.bandwidth_bytes_per_s, min_duration_s) + self.latency_s
        start = max(ready_s, self.available_s)
        end = start + duration
        self.available_s = end
        self.busy_s += duration
        self.queue_wait_s += start - ready_s
        self.logical_bytes += logical_bytes
        self.physical_bytes += physical
        self.reservations += 1
        return Reservation(self.name, ready_s, start, end, logical_bytes, physical, direction)


@dataclass
class PagedMedia:
    name: str
    page_bytes: int
    planes: int
    read_bandwidth_bytes_per_s: float
    write_bandwidth_bytes_per_s: float
    read_page_latency_s: float
    write_page_latency_s: float
    shared_read_write_channel: SerialResource = field(init=False)

    def __post_init__(self) -> None:
        if self.page_bytes <= 0 or self.planes <= 0:
            raise ConfigurationError("page_bytes and planes must be positive")
        if min(self.read_bandwidth_bytes_per_s, self.write_bandwidth_bytes_per_s) <= 0:
            raise ConfigurationError("media read/write bandwidth must be positive")
        if min(self.read_page_latency_s, self.write_page_latency_s) < 0:
            raise ConfigurationError("media page latency must be non-negative")
        # One shared channel prevents an unproven simultaneous read+write rate
        # from exceeding the device's plane service budget.
        self.shared_read_write_channel = SerialResource(self.name, 1.0)

    def reserve(self, ready_s: float, logical_bytes: int, direction: str) -> Reservation:
        if direction not in {"read", "write"}:
            raise ConfigurationError("media direction must be read or write")
        pages = math.ceil(logical_bytes / self.page_bytes) if logical_bytes else 0
        physical = pages * self.page_bytes
        bw = self.read_bandwidth_bytes_per_s if direction == "read" else self.write_bandwidth_bytes_per_s
        page_latency = self.read_page_latency_s if direction == "read" else self.write_page_latency_s
        plane_waves = math.ceil(pages / self.planes) if pages else 0
        duration = max(physical / bw, plane_waves * page_latency)
        channel = self.shared_read_write_channel
        start = max(ready_s, channel.available_s)
        end = start + duration
        channel.available_s = end
        channel.busy_s += duration
        channel.queue_wait_s += start - ready_s
        channel.logical_bytes += logical_bytes
        channel.physical_bytes += physical
        channel.reservations += 1
        return Reservation(self.name, ready_s, start, end, logical_bytes, physical, direction)

    def first_page_latency_s(self, direction: str) -> float:
        return self.read_page_latency_s if direction == "read" else self.write_page_latency_s


@dataclass(frozen=True)
class Transfer:
    direction: str
    logical_bytes: int
    physical_media_bytes: int
    page_count: int
    completion_s: float
    reservations: tuple[Reservation, ...]

    @property
    def read_amplification(self) -> float | None:
        if self.direction != "read" or not self.logical_bytes:
            return None
        return self.physical_media_bytes / self.logical_bytes


class MemoryFabric:
    """A single GPU's remote stacks/drives, directional links and shared entry."""

    def __init__(
        self, *, media: list[PagedMedia], link_read_bytes_per_s: float,
        link_write_bytes_per_s: float, link_latency_s: float,
        shared_entry_bytes_per_s: float, primary_bus_bytes_per_s: float | None = None,
        share_primary_entry: bool = False,
    ) -> None:
        if not media:
            raise ConfigurationError("memory fabric needs at least one media device")
        self.media = media
        self.link_read = [SerialResource(f"link-read-{i}", link_read_bytes_per_s, link_latency_s)
                          for i in range(len(media))]
        self.link_write = [SerialResource(f"link-write-{i}", link_write_bytes_per_s, link_latency_s)
                           for i in range(len(media))]
        self.shared_entry = SerialResource("gpu-shared-entry", shared_entry_bytes_per_s)
        if share_primary_entry and primary_bus_bytes_per_s != shared_entry_bytes_per_s:
            raise ConfigurationError("shared primary entry needs one common bandwidth")
        self.primary_bus = (
            self.shared_entry if share_primary_entry
            else SerialResource("primary-shared-bus", primary_bus_bytes_per_s)
            if primary_bus_bytes_per_s is not None else None
        )

    def transfer(
        self, *, stack: int, direction: str, logical_bytes: int, ready_s: float,
    ) -> Transfer:
        if stack < 0 or stack >= len(self.media):
            raise ConfigurationError(f"invalid media stack {stack}")
        if direction not in {"read", "write"}:
            raise ConfigurationError("transfer direction must be read or write")
        medium = self.media[stack]
        # Reads: NAND -> link -> GPU entry. Writes take the reverse path.
        if direction == "read":
            media_res = medium.reserve(ready_s, logical_bytes, "read")
            link_ready = media_res.start_s + min(
                medium.first_page_latency_s("read"), media_res.busy_s
            )
            link_res = self.link_read[stack].reserve(link_ready, logical_bytes=logical_bytes,
                                                     direction="read")
            entry_res = self.shared_entry.reserve(link_res.start_s + self.link_read[stack].latency_s,
                                                  logical_bytes=logical_bytes, direction="read")
            reservations = (media_res, link_res, entry_res)
        else:
            entry_res = self.shared_entry.reserve(ready_s, logical_bytes=logical_bytes,
                                                  direction="write")
            link_res = self.link_write[stack].reserve(entry_res.start_s,
                                                     logical_bytes=logical_bytes, direction="write")
            media_res = medium.reserve(link_res.start_s + self.link_write[stack].latency_s,
                                       logical_bytes, "write")
            reservations = (entry_res, link_res, media_res)
        return Transfer(
            direction=direction,
            logical_bytes=logical_bytes,
            physical_media_bytes=media_res.physical_bytes,
            page_count=media_res.physical_bytes // medium.page_bytes,
            completion_s=max(res.end_s for res in reservations),
            reservations=reservations,
        )

    def primary_access(self, ready_s: float, *, read_bytes: int = 0, write_bytes: int = 0) -> tuple[Reservation, ...]:
        """One read/write bus. No free doubling from separate nominal directions."""
        if self.primary_bus is None:
            raise ConfigurationError("primary bus is not configured")
        result = []
        if read_bytes:
            result.append(self.primary_bus.reserve(ready_s, logical_bytes=read_bytes, direction="read"))
        if write_bytes:
            result.append(self.primary_bus.reserve(ready_s, logical_bytes=write_bytes, direction="write"))
        return tuple(result)


@dataclass(frozen=True)
class CacheEntry:
    key: Hashable
    bytes: int
    dirty: bool = False


class FiniteLRUCache:
    """Byte-exact cache with explicit dirty eviction and no implicit host tier."""

    def __init__(self, capacity_bytes: int) -> None:
        if capacity_bytes < 0:
            raise ConfigurationError("cache capacity must be non-negative")
        self.capacity_bytes = capacity_bytes
        self.occupancy_bytes = 0
        self.peak_bytes = 0
        self.entries: OrderedDict[Hashable, CacheEntry] = OrderedDict()
        self.hits = 0
        self.misses = 0
        self.dirty_evictions = 0

    def touch(self, key: Hashable, *, dirty: bool = False) -> bool:
        entry = self.entries.get(key)
        if entry is None:
            self.misses += 1
            return False
        self.hits += 1
        self.entries.move_to_end(key)
        if dirty and not entry.dirty:
            self.entries[key] = CacheEntry(key, entry.bytes, True)
        return True

    def insert(self, key: Hashable, bytes_: int, *, dirty: bool = False) -> tuple[CacheEntry, ...]:
        if bytes_ < 0 or bytes_ > self.capacity_bytes:
            raise ConfigurationError(
                f"cache object {key!r} needs {bytes_} B; capacity {self.capacity_bytes} B"
            )
        if key in self.entries:
            old = self.entries.pop(key)
            self.occupancy_bytes -= old.bytes
            dirty = dirty or old.dirty
        evicted = []
        while self.occupancy_bytes + bytes_ > self.capacity_bytes:
            if not self.entries:
                raise ConfigurationError("cache capacity accounting failed")
            _, victim = self.entries.popitem(last=False)
            evicted.append(victim)
            self.occupancy_bytes -= victim.bytes
            self.dirty_evictions += int(victim.dirty)
        self.entries[key] = CacheEntry(key, bytes_, dirty)
        self.occupancy_bytes += bytes_
        self.peak_bytes = max(self.peak_bytes, self.occupancy_bytes)
        return tuple(evicted)

    def remove(self, key: Hashable) -> CacheEntry | None:
        entry = self.entries.pop(key, None)
        if entry is not None:
            self.occupancy_bytes -= entry.bytes
        return entry

    def shrink(self, capacity_bytes: int) -> tuple[CacheEntry, ...]:
        if capacity_bytes < 0:
            raise ConfigurationError("cache capacity must be non-negative")
        self.capacity_bytes = capacity_bytes
        evicted = []
        while self.occupancy_bytes > capacity_bytes:
            _, victim = self.entries.popitem(last=False)
            evicted.append(victim)
            self.occupancy_bytes -= victim.bytes
            self.dirty_evictions += int(victim.dirty)
        return tuple(evicted)
