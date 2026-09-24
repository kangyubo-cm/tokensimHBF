"""Bounded page media, directional links and shared near-memory resources.

Pages queue on independent planes, then use one read/write media bus. The
producer-consumer dependency is exact at the configured chunk boundary;
different chunks can pipeline. Chunk size is a numerical/modeling choice and
the number of shared staging slots is a physical capacity constraint. A local
HBM read and write use one bus, so their nominal directions cannot double it.
"""

from __future__ import annotations

import math
import heapq
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Hashable

import numpy as np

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
    last_ready_s: float = 0.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.bandwidth_bytes_per_s) or self.bandwidth_bytes_per_s <= 0:
            raise ConfigurationError(f"resource {self.name!r} needs positive bandwidth")
        if self.latency_s < 0:
            raise ConfigurationError(f"resource {self.name!r} latency must be non-negative")

    def reserve(
        self, ready_s: float, *, logical_bytes: int, physical_bytes: int | None = None,
        direction: str = "read", min_duration_s: float = 0.0,
    ) -> Reservation:
        physical = logical_bytes if physical_bytes is None else physical_bytes
        duration = max(physical / self.bandwidth_bytes_per_s, min_duration_s) + self.latency_s
        return self.reserve_timed(
            ready_s, duration_s=duration, logical_bytes=logical_bytes,
            physical_bytes=physical, direction=direction,
        )

    def reserve_timed(
        self, ready_s: float, *, duration_s: float, logical_bytes: int,
        physical_bytes: int, direction: str,
    ) -> Reservation:
        if (direction not in {"read", "write"} or ready_s < 0 or logical_bytes < 0
                or duration_s < 0):
            raise ConfigurationError(f"resource {self.name!r}: invalid reservation")
        physical = physical_bytes
        if physical < logical_bytes:
            raise ConfigurationError("physical bytes cannot be fewer than logical bytes")
        if ready_s + 1e-15 < self.last_ready_s:
            raise ConfigurationError(
                f"resource {self.name!r} received ready={ready_s} after a later-ready reservation; "
                "submit concurrent transfers through transfer_many"
            )
        self.last_ready_s = ready_s
        start = max(ready_s, self.available_s)
        end = start + duration_s
        self.available_s = end
        self.busy_s += duration_s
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
    plane_available_s: np.ndarray = field(init=False)
    plane_busy_s: np.ndarray = field(init=False)
    next_plane: int = field(init=False, default=0)

    def __post_init__(self) -> None:
        if self.page_bytes <= 0 or self.planes <= 0:
            raise ConfigurationError("page_bytes and planes must be positive")
        if min(self.read_bandwidth_bytes_per_s, self.write_bandwidth_bytes_per_s) <= 0:
            raise ConfigurationError("media read/write bandwidth must be positive")
        if min(self.read_page_latency_s, self.write_page_latency_s) < 0:
            raise ConfigurationError("media page latency must be non-negative")
        # Page latency is queued independently per plane. Read and write
        # payloads then share one finite media data channel.
        self.plane_available_s = np.zeros(self.planes, dtype=np.float64)
        self.plane_busy_s = np.zeros(self.planes, dtype=np.float64)
        self.shared_read_write_channel = SerialResource(
            f"{self.name}:bus",
            max(self.read_bandwidth_bytes_per_s, self.write_bandwidth_bytes_per_s),
        )

    def reserve_plane(
        self, ready_s: float, logical_bytes: int, direction: str,
        *, plane_start: int | None = None, physical_bytes: int | None = None,
    ) -> Reservation:
        """Queue page waves on independent planes.

        ``plane_start`` is the caller's physical-bank mapping. When omitted,
        pages use a deterministic round-robin synthetic mapping; this is a
        declared research assumption, not a real device address decoder.
        """
        if direction not in {"read", "write"}:
            raise ConfigurationError("media direction must be read or write")
        if ready_s < 0 or logical_bytes < 0:
            raise ConfigurationError("invalid media page reservation")
        physical = (
            math.ceil(logical_bytes / self.page_bytes) * self.page_bytes
            if physical_bytes is None else physical_bytes
        )
        if physical < logical_bytes or physical % self.page_bytes:
            raise ConfigurationError("media physical bytes must cover logical bytes in whole pages")
        pages = physical // self.page_bytes
        page_latency = self.read_page_latency_s if direction == "read" else self.write_page_latency_s
        first_plane = self.next_plane if plane_start is None else plane_start % self.planes
        if plane_start is None:
            self.next_plane = (self.next_plane + pages) % self.planes
        if pages:
            # Exactly the scalar per-plane recurrence, evaluated in NumPy.
            # Indices are unique because one chunk uses at most one plane wave;
            # the count expression also handles a direct larger reservation.
            offsets = np.arange(min(pages, self.planes), dtype=np.int64)
            indices = (first_plane + offsets) % self.planes
            counts = 1 + (pages - offsets - 1) // self.planes
            starts = np.maximum(ready_s, self.plane_available_s[indices])
            services = counts * page_latency
            ends = starts + services
            self.plane_available_s[indices] = ends
            self.plane_busy_s[indices] += services
            earliest_start = float(starts.min())
            latest_end = float(ends.max())
        else:
            earliest_start = ready_s
            latest_end = ready_s
        return Reservation(f"{self.name}:planes", ready_s, earliest_start, latest_end,
                           logical_bytes, physical, direction)

    def reserve_bus(self, ready_s: float, logical_bytes: int, direction: str,
                    *, physical_bytes: int | None = None) -> Reservation:
        physical = (
            math.ceil(logical_bytes / self.page_bytes) * self.page_bytes
            if physical_bytes is None else physical_bytes
        )
        if physical < logical_bytes or physical % self.page_bytes:
            raise ConfigurationError("media physical bytes must cover logical bytes in whole pages")
        bandwidth = (
            self.read_bandwidth_bytes_per_s if direction == "read"
            else self.write_bandwidth_bytes_per_s
        )
        return self.shared_read_write_channel.reserve_timed(
            ready_s, duration_s=physical / bandwidth,
            logical_bytes=logical_bytes, physical_bytes=physical, direction=direction,
        )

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
        pipeline_chunk_bytes: int = 1 << 20,
        staging_slots_per_stack: int = 2,
        staging_buffer_bytes_per_slot: int | None = None,
    ) -> None:
        if not media:
            raise ConfigurationError("memory fabric needs at least one media device")
        if pipeline_chunk_bytes <= 0 or staging_slots_per_stack <= 0:
            raise ConfigurationError("pipeline chunk and staging slots must be positive")
        slot_bytes = pipeline_chunk_bytes if staging_buffer_bytes_per_slot is None else staging_buffer_bytes_per_slot
        if slot_bytes < pipeline_chunk_bytes:
            raise ConfigurationError("staging slot must hold at least one logical pipeline chunk")
        if any(pipeline_chunk_bytes > item.planes * item.page_bytes
               or pipeline_chunk_bytes % item.page_bytes for item in media):
            raise ConfigurationError(
                "pipeline chunk must be page-aligned and fit one plane wave per media device"
            )
        self.media = media
        self.pipeline_chunk_bytes = pipeline_chunk_bytes
        self.staging_slots_per_stack = staging_slots_per_stack
        self.staging_buffer_bytes_per_slot = slot_bytes
        # H2F latency is propagation per traversal, not exclusive bus time
        # paid once per chunk. Link reservations contain bytes/bandwidth only.
        self.link_latency_s = link_latency_s
        self.link_read = [SerialResource(f"link-read-{i}", link_read_bytes_per_s)
                          for i in range(len(media))]
        self.link_write = [SerialResource(f"link-write-{i}", link_write_bytes_per_s)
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
        plane_start: int | None = None, physical_media_bytes: int | None = None,
    ) -> Transfer:
        return self.transfer_many([
            (stack, direction, logical_bytes, ready_s, plane_start, physical_media_bytes)
        ])[0]

    def transfer_many(
        self, requests: list[tuple],
    ) -> list[Transfer]:
        """Schedule concurrent requests by actual stage readiness.

        Each bounded chunk is store-and-forward across four stages. Different
        chunks overlap on distinct resources; at most ``staging_slots_per_stack``
        chunks *per stack* may occupy intermediate buffers. A downstream
        stage cannot claim bytes before its complete upstream chunk arrives.
        """
        states: list[dict] = []
        heap: list[tuple[float, int, int, int, int]] = []
        pending_by_stack: list[list[tuple[float, int, int]]] = [[] for _ in self.media]
        inflight_by_stack = [0] * len(self.media)
        sequence = 0

        def push(ready: float, request_id: int, chunk_id: int, stage: int) -> None:
            nonlocal sequence
            sequence += 1
            heapq.heappush(heap, (ready, sequence, request_id, chunk_id, stage))

        def seed_stack(stack: int, ready: float) -> None:
            pending = pending_by_stack[stack]
            while pending and inflight_by_stack[stack] < self.staging_slots_per_stack:
                request_ready, request_id, chunk_id = heapq.heappop(pending)
                inflight_by_stack[stack] += 1
                push(max(ready, request_ready), request_id, chunk_id, 0)

        for item in requests:
            if len(item) == 4:
                stack, direction, logical_bytes, ready_s = item
                plane_start = None
                physical_total = None
            elif len(item) == 5:
                stack, direction, logical_bytes, ready_s, plane_start = item
                physical_total = None
            elif len(item) == 6:
                stack, direction, logical_bytes, ready_s, plane_start, physical_total = item
            else:
                raise ConfigurationError("transfer request needs stack, direction, bytes, ready, optional plane/pages")
            if stack < 0 or stack >= len(self.media):
                raise ConfigurationError(f"invalid media stack {stack}")
            if direction not in {"read", "write"} or logical_bytes < 0 or ready_s < 0:
                raise ConfigurationError("invalid memory transfer request")
            chunks = []
            remaining = logical_bytes
            consumed = 0
            physical_allocated = 0
            if physical_total is not None and (
                physical_total < logical_bytes or physical_total % self.media[stack].page_bytes
            ):
                raise ConfigurationError("physical_media_bytes must cover logical bytes in whole pages")
            while remaining:
                chunk = min(remaining, self.pipeline_chunk_bytes)
                consumed += chunk
                if physical_total is None:
                    chunk_physical = math.ceil(chunk / self.media[stack].page_bytes) * self.media[stack].page_bytes
                else:
                    target_pages = math.ceil(
                        physical_total / self.media[stack].page_bytes * consumed / logical_bytes
                    )
                    chunk_physical = target_pages * self.media[stack].page_bytes - physical_allocated
                if chunk_physical < chunk:
                    raise ConfigurationError("page distribution cannot cover a pipeline chunk")
                if chunk_physical > self.staging_buffer_bytes_per_slot:
                    raise ConfigurationError(
                        f"physical chunk {chunk_physical} B exceeds finite staging slot "
                        f"{self.staging_buffer_bytes_per_slot} B"
                    )
                chunks.append((chunk, chunk_physical))
                physical_allocated += chunk_physical
                remaining -= chunk
            states.append({
                "stack": stack, "direction": direction, "logical": logical_bytes,
                "ready": ready_s, "chunks": chunks, "plane_start": plane_start,
                "reservations": [], "physical": 0, "completion": ready_s,
            })
            for chunk_id in range(len(chunks)):
                heapq.heappush(pending_by_stack[stack], (ready_s, len(states) - 1, chunk_id))
        for stack in range(len(self.media)):
            seed_stack(stack, 0.0)

        while heap:
            ready, _, request_id, chunk_id, stage = heapq.heappop(heap)
            state = states[request_id]
            stack = state["stack"]
            direction = state["direction"]
            bytes_, physical_bytes = state["chunks"][chunk_id]
            medium = self.media[stack]
            plane_start = state["plane_start"]
            if plane_start is not None:
                plane_start += chunk_id * (self.pipeline_chunk_bytes // medium.page_bytes)
            if direction == "read":
                if stage == 0:
                    reservation = medium.reserve_plane(
                        ready, bytes_, "read", plane_start=plane_start,
                        physical_bytes=physical_bytes,
                    )
                elif stage == 1:
                    reservation = medium.reserve_bus(
                        ready, bytes_, "read", physical_bytes=physical_bytes,
                    )
                elif stage == 2:
                    reservation = self.link_read[stack].reserve(
                        ready, logical_bytes=bytes_, direction="read"
                    )
                else:
                    reservation = self.shared_entry.reserve(
                        ready, logical_bytes=bytes_, direction="read"
                    )
            else:
                if stage == 0:
                    reservation = self.shared_entry.reserve(
                        ready, logical_bytes=bytes_, direction="write"
                    )
                elif stage == 1:
                    reservation = self.link_write[stack].reserve(
                        ready, logical_bytes=bytes_, direction="write"
                    )
                elif stage == 2:
                    reservation = medium.reserve_bus(
                        ready, bytes_, "write", physical_bytes=physical_bytes,
                    )
                else:
                    reservation = medium.reserve_plane(
                        ready, bytes_, "write", plane_start=plane_start,
                        physical_bytes=physical_bytes,
                    )
            state["reservations"].append(reservation)
            if reservation.resource == medium.shared_read_write_channel.name:
                state["physical"] += reservation.physical_bytes
            if stage < 3:
                propagation = self.link_latency_s if stage == (2 if direction == "read" else 1) else 0.0
                push(reservation.end_s + propagation, request_id, chunk_id, stage + 1)
            else:
                state["completion"] = max(state["completion"], reservation.end_s)
            # Keep a staging slot until a read has entered the GPU or a write
            # has been programmed. This conservatively bounds DMA/link buffers
            # as well as the controller SRAM across all transfers to a stack.
            if stage == 3:
                inflight_by_stack[stack] -= 1
                seed_stack(stack, reservation.end_s)

        return [Transfer(
            direction=state["direction"], logical_bytes=state["logical"],
            physical_media_bytes=state["physical"],
            page_count=state["physical"] // self.media[state["stack"]].page_bytes,
            completion_s=state["completion"],
            reservations=tuple(state["reservations"]),
        ) for state in states]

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
