"""Bounded page media, directional links and shared near-memory resources.

Pages queue on independent planes, then use one read/write media bus. The
producer-consumer dependency is exact at the configured chunk boundary;
different chunks can pipeline. Chunk size is a numerical/modeling choice and
the number of shared staging slots is a physical capacity constraint. A local
HBM read and write use one bus, so their nominal directions cannot double it.
"""

from __future__ import annotations

import math
import os
import heapq
import sys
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


@dataclass(frozen=True)
class AggregateReservation:
    """Resource totals for a completed transfer, without fabricated intervals."""

    resource: str
    direction: str
    logical_bytes: int
    physical_bytes: int
    queue_wait_s: float
    busy_s: float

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
        # max(plane_available_s); plane availability never decreases.
        self.plane_horizon_s = 0.0
        # Plane busy added by lazy fabric effects (reported only as a sum).
        self.lazy_plane_busy_s = 0.0
        self.shared_read_write_channel = SerialResource(
            f"{self.name}:bus",
            max(self.read_bandwidth_bytes_per_s, self.write_bandwidth_bytes_per_s),
        )

    def reserve_plane(
        self, ready_s: float, logical_bytes: int, direction: str,
        *, plane_start: int | None = None, physical_bytes: int | None = None,
        io_commands: int | None = None,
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
        operations = pages if io_commands is None else io_commands
        if operations < 0 or (pages and not operations):
            raise ConfigurationError("media command count must cover nonzero physical IO")
        page_latency = self.read_page_latency_s if direction == "read" else self.write_page_latency_s
        first_plane = self.next_plane if plane_start is None else plane_start % self.planes
        if plane_start is None:
            self.next_plane = (self.next_plane + operations) % self.planes
        if operations:
            # Exactly the scalar per-plane recurrence, evaluated in NumPy.
            # Indices are unique because one chunk uses at most one plane wave;
            # the count expression also handles a direct larger reservation.
            offsets = np.arange(min(operations, self.planes), dtype=np.int64)
            indices = (first_plane + offsets) % self.planes
            counts = 1 + (operations - offsets - 1) // self.planes
            starts = np.maximum(ready_s, self.plane_available_s[indices])
            services = counts * page_latency
            ends = starts + services
            self.plane_available_s[indices] = ends
            self.plane_busy_s[indices] += services
            earliest_start = float(starts.min())
            latest_end = float(ends.max())
            if latest_end > self.plane_horizon_s:
                self.plane_horizon_s = latest_end
        else:
            earliest_start = ready_s
            latest_end = ready_s
        return Reservation(f"{self.name}:planes", ready_s, earliest_start, latest_end,
                           logical_bytes, physical, direction)

    def reserve_bus(self, ready_s: float, logical_bytes: int, direction: str,
                    *, physical_bytes: int | None = None,
                    io_commands: int | None = None) -> Reservation:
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
class _FabricEffect:
    completions: tuple
    transfers: tuple
    reservations: tuple
    float_delta: np.ndarray
    int_delta: np.ndarray
    horizon: float
    ssd: tuple


@dataclass(frozen=True)
class Transfer:
    direction: str
    logical_bytes: int
    physical_media_bytes: int
    page_count: int
    completion_s: float
    reservations: tuple[Reservation | AggregateReservation, ...]

    @property
    def read_amplification(self) -> float | None:
        if self.direction != "read" or not self.logical_bytes:
            return None
        return self.physical_media_bytes / self.logical_bytes


class IdleWaveTemplatePool:
    """Bounded immutable idle-wave schedules shared by ranks in one engine.

    A fabric registers its complete static resource signature once. Its
    per-rank availability, plane cursor, counters and LRU never enter this
    pool; replay still checks that rank's resources are idle before use.
    """

    def __init__(self, *, max_entries: int = 1024,
                 max_bytes: int = 32 << 20) -> None:
        if max_entries < 1 or max_bytes < 1:
            raise ConfigurationError("idle template pool needs positive limits")
        self.max_entries = max_entries
        self.max_bytes = max_bytes
        self.used_bytes = 0
        self._structure_ids: dict[tuple, int] = {}
        self._items: OrderedDict[tuple[int, tuple], tuple[dict, int]] = OrderedDict()

    def register(self, signature: tuple) -> int:
        identifier = self._structure_ids.get(signature)
        if identifier is None:
            identifier = len(self._structure_ids) + 1
            self._structure_ids[signature] = identifier
        return identifier

    def get(self, structure_id: int, key: tuple) -> dict | None:
        identity = (structure_id, key)
        entry = self._items.get(identity)
        if entry is None:
            return None
        self._items.move_to_end(identity)
        return entry[0]

    @staticmethod
    def _estimate_bytes(template: dict) -> int:
        # Templates have a fixed schema. Charge their containers and NumPy
        # payloads, then a conservative amount per frozen reservation instead
        # of traversing every field of every reservation on each cache miss.
        # nbytes is essential here: rolled plane arrays can be views whose
        # sys.getsizeof does not include their backing buffer.
        resources = template["resources"]
        media = template["media"]
        transfers = template["transfers"]
        total = (sys.getsizeof(template) + sys.getsizeof(resources)
                 + sys.getsizeof(media) + sys.getsizeof(transfers) + 1024)
        for name, delta in resources.items():
            total += (sys.getsizeof(name) + sys.getsizeof(delta) + 128
                      + sum(sys.getsizeof(value) for value in delta))
        for item in media:
            total += sys.getsizeof(item) + 128
            for array in item[2:5]:
                total += max(sys.getsizeof(array), array.nbytes + 128)
        for item in transfers:
            reservations = item[5]
            total += (sys.getsizeof(item) + sys.getsizeof(reservations) + 256
                      + sum(sys.getsizeof(value) for value in item[:5])
                      + 512 * len(reservations))
        return total

    def put(self, structure_id: int, key: tuple, template: dict) -> None:
        size = self._estimate_bytes(template)
        if size > self.max_bytes:
            return
        identity = (structure_id, key)
        previous = self._items.pop(identity, None)
        if previous is not None:
            self.used_bytes -= previous[1]
        while (len(self._items) >= self.max_entries
               or self.used_bytes + size > self.max_bytes):
            _, (_, evicted_size) = self._items.popitem(last=False)
            self.used_bytes -= evicted_size
        self._items[identity] = (template, size)
        self.used_bytes += size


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
        items = [self.shared_entry, *self.link_read, *self.link_write,
                 *(medium.shared_read_write_channel for medium in self.media)]
        if self.primary_bus is not None:
            items.append(self.primary_bus)
        self._resource_map = {resource.name: resource for resource in items}
        self._resource_list = tuple(self._resource_map.values())
        self.periodic_unit_count = 0
        self.lazy = False
        self._horizon = 0.0
        self._idle_wave_templates: dict[tuple, dict] = {}
        self._shared_idle_template_pool: IdleWaveTemplatePool | None = None
        self._shared_idle_structure_id: int | None = None
        self.enable_idle_templates = True
        self.template_hit_count = 0
        self.template_miss_count = 0
        self.template_busy_fallback_count = 0
        self.static_queue0 = os.environ.get("TOKENSIM_STATIC_QUEUE0", "0") == "1"
        self.static_queue0_calls = 0
        self.static_queue0_barrier_wait_s = 0.0
        self._native_fabric_scheduler = None
        if os.environ.get("TOKENSIM_NATIVE_FABRIC_SCHED", "0") == "1":
            try:
                from TokenSim.hardware import _fabric_scheduler
            except ImportError as exc:
                raise ConfigurationError(
                    "native fabric scheduler requested; run build_fabric_scheduler.py for this Python ABI"
                ) from exc
            self._native_fabric_scheduler = _fabric_scheduler

    def _template_structure_signature(self) -> tuple:
        def resource_signature(resource: SerialResource | None) -> tuple | None:
            return ((resource.name, resource.bandwidth_bytes_per_s,
                     resource.latency_s) if resource is not None else None)

        media_signature = tuple((
            type(item).__module__, type(item).__qualname__, item.name,
            item.page_bytes, item.planes,
            item.read_bandwidth_bytes_per_s, item.write_bandwidth_bytes_per_s,
            item.read_page_latency_s, item.write_page_latency_s,
            resource_signature(item.shared_read_write_channel),
            getattr(item, "read_iops", None), getattr(item, "write_iops", None),
            getattr(item, "mixed_iops", None), getattr(item, "io_coalesce_bytes", None),
        ) for item in self.media)
        return (
            media_signature,
            tuple(map(resource_signature, self.link_read)),
            tuple(map(resource_signature, self.link_write)),
            resource_signature(self.shared_entry),
            resource_signature(self.primary_bus),
            self.primary_bus is self.shared_entry,
            self.link_latency_s, self.pipeline_chunk_bytes,
            self.staging_slots_per_stack, self.staging_buffer_bytes_per_slot,
        )

    def bind_shared_idle_templates(self, pool: IdleWaveTemplatePool) -> None:
        if self._idle_wave_templates:
            raise ConfigurationError("bind idle template pool before first transfer")
        self._shared_idle_template_pool = pool
        self._shared_idle_structure_id = pool.register(
            self._template_structure_signature()
        )

    def _resources(self) -> dict[str, SerialResource]:
        # Resources are fixed at construction; callers only read this map.
        return self._resource_map

    def _idle_at(self, ready_s: float) -> bool:
        limit = ready_s + 1e-15
        if self.lazy:
            return self._horizon <= limit
        for resource in self._resource_list:
            if resource.available_s > limit:
                return False
        for medium in self.media:
            if medium.plane_horizon_s > limit:
                return False
        return True

    idle_at = _idle_at

    # Lazy effect mode ---------------------------------------------------
    # Memory systems issue every fabric operation after the previous one has
    # completed (measured: no operation of any campaign model/architecture
    # starts on a busy fabric). From an idle start an operation's result is a
    # pure function of its request signature: completion offsets, aggregated
    # reservations, counter increments and plane-cursor rotation. Lazy mode
    # evaluates each signature once on the exact path and afterwards adds its
    # counters to dense accumulators, written back by materialize(). Busy,
    # queue, byte, reservation totals and cursors stay exact; availability
    # times are written as the latest completion, which is equivalent for
    # all later idle-start operations. A non-idle start raises instead of
    # being approximated.

    _SSD_TIME_FIELDS = ("pending_read_until_s", "pending_write_until_s")

    def enable_lazy(self) -> None:
        self.materialize()
        count = len(self._resource_list)
        self._float_width = 2 * count + len(self.media)
        self._int_width = 3 * count + len(self.media)
        self._acc_f = np.zeros(self._float_width, dtype=np.float64)
        self._acc_i = np.zeros(self._int_width, dtype=np.int64)
        self._lazy_dirty = False
        self._lazy_ssd: dict[int, tuple] = {}
        self._effects: dict[tuple, _FabricEffect] = OrderedDict()
        self._effect_limit = int(os.environ.get("TOKENSIM_EFFECT_CACHE_ENTRIES", "65536"))
        if self._effect_limit < 1:raise ConfigurationError("effect cache bound must be positive")
        self._journal: list | None = None
        self._horizon = max(
            max(resource.available_s for resource in self._resource_list),
            max(medium.plane_horizon_s for medium in self.media),
        )
        self.lazy = True

    def disable_lazy(self) -> None:
        """Return to per-operation evaluation (for reference comparisons)."""
        if self.lazy:
            self.materialize()
            self.lazy = False

    def _counter_state(self) -> tuple:
        return (
            tuple((resource.busy_s, resource.queue_wait_s, resource.logical_bytes,
                   resource.physical_bytes, resource.reservations, resource.available_s)
                  for resource in self._resource_list),
            tuple((medium.next_plane, float(medium.plane_busy_s.sum()) + medium.lazy_plane_busy_s,
                   medium.plane_horizon_s, getattr(medium, "last_direction", None),
                   tuple(getattr(medium, name, 0.0) for name in self._SSD_TIME_FIELDS))
                  for medium in self.media),
        )

    def _make_effect(self, before: tuple, after: tuple, ready_s: float,
                     transfers, reservations) -> "_FabricEffect":
        count = len(self._resource_list)
        float_delta = np.zeros(self._float_width, dtype=np.float64)
        int_delta = np.zeros(self._int_width, dtype=np.int64)
        horizon = ready_s
        for index, (old, new) in enumerate(zip(before[0], after[0])):
            if new[4] == old[4]:
                continue
            float_delta[2 * index] = new[0] - old[0]
            float_delta[2 * index + 1] = new[1] - old[1]
            int_delta[3 * index] = new[2] - old[2]
            int_delta[3 * index + 1] = new[3] - old[3]
            int_delta[3 * index + 2] = new[4] - old[4]
            horizon = max(horizon, new[5])
        ssd = []
        for index, (old, new) in enumerate(zip(before[1], after[1])):
            medium = self.media[index]
            float_delta[2 * count + index] = new[1] - old[1]
            int_delta[3 * count + index] = (new[0] - old[0]) % medium.planes
            if new[2] != old[2]:
                horizon = max(horizon, new[2])
            if new[3] != old[3] or new[4] != old[4]:
                ssd.append((index, new[3], tuple(
                    name for name, value, previous
                    in zip(self._SSD_TIME_FIELDS, new[4], old[4]) if value != previous
                )))
        return _FabricEffect(
            completions=tuple(item.completion_s - ready_s for item in transfers),
            transfers=tuple((item.direction, item.logical_bytes, item.physical_media_bytes,
                             item.page_count, item.reservations) for item in transfers),
            reservations=tuple((item.resource, item.start_s - ready_s, item.end_s - ready_s,
                                item.logical_bytes, item.physical_bytes, item.direction)
                               for item in reservations),
            float_delta=float_delta, int_delta=int_delta,
            horizon=horizon - ready_s, ssd=tuple(ssd),
        )

    def _apply_effect(self, effect: "_FabricEffect", ready_s: float, count: int = 1) -> None:
        if count == 1:
            self._acc_f += effect.float_delta
            self._acc_i += effect.int_delta
        else:
            self._acc_f += count * effect.float_delta
            self._acc_i += count * effect.int_delta
        for index, direction, fields in effect.ssd:
            self._lazy_ssd[index] = (direction, fields)
        horizon = ready_s + effect.horizon
        if horizon > self._horizon:
            self._horizon = horizon
        self._lazy_dirty = True

    def materialize(self) -> None:
        callback = getattr(self, "_before_materialize", None)
        if callback is not None:
            callback()
        if not self.lazy or not self._lazy_dirty:
            return
        horizon = self._horizon
        floats = self._acc_f.tolist()
        ints = self._acc_i.tolist()
        count = len(self._resource_list)
        for index, resource in enumerate(self._resource_list):
            reservations = ints[3 * index + 2]
            if not reservations:
                continue
            resource.busy_s += floats[2 * index]
            resource.queue_wait_s += floats[2 * index + 1]
            resource.logical_bytes += ints[3 * index]
            resource.physical_bytes += ints[3 * index + 1]
            resource.reservations += reservations
            if resource.available_s < horizon:
                resource.available_s = horizon
            if resource.last_ready_s < horizon:
                resource.last_ready_s = horizon
        for index, medium in enumerate(self.media):
            steps = ints[3 * count + index]
            busy = floats[2 * count + index]
            if steps or busy:
                medium.next_plane = (medium.next_plane + steps) % medium.planes
                medium.lazy_plane_busy_s += busy
                if medium.plane_horizon_s < horizon:
                    medium.plane_horizon_s = horizon
        for index, (direction, fields) in self._lazy_ssd.items():
            medium = self.media[index]
            medium.last_direction = direction
            for name in fields:
                if getattr(medium, name) < horizon:
                    setattr(medium, name, horizon)
        self._acc_f.fill(0.0)
        self._acc_i.fill(0)
        self._lazy_ssd = {}
        self._lazy_dirty = False

    def repeat_journal(self, journal: list, ready_s: float, count: int) -> None:
        """Add ``count`` more copies of a journaled idle-start unit at ready_s."""
        for effect, offset in journal:
            self._apply_effect(effect, ready_s + offset, count)
        self.periodic_unit_count += count

    @staticmethod
    def _idle_wave_key(requests: list[tuple]) -> tuple[float, tuple] | None:
        if not requests or len(requests[0]) < 4:
            return None
        signature = []
        base_ready = requests[0][3]
        for item in requests:
            if len(item) not in {4, 5, 6} or item[3] != base_ready:
                return None
            plane_start = item[4] if len(item) >= 5 else None
            if plane_start is not None:
                return None
            physical = item[5] if len(item) == 6 else None
            signature.append((item[0], item[1], item[2], physical))
        return base_ready, tuple(signature)

    def _template_snapshot(self, media_indices=None) -> dict:
        if media_indices is None:
            media_indices = range(len(self.media))
        return {
            "resources": {
                name: (
                    resource.available_s, resource.last_ready_s, resource.busy_s,
                    resource.queue_wait_s, resource.logical_bytes,
                    resource.physical_bytes, resource.reservations,
                ) for name, resource in self._resources().items()
            },
            "media": {
                index: (self.media[index].next_plane,
                        self.media[index].plane_available_s.copy(),
                        self.media[index].plane_busy_s.copy())
                for index in media_indices
            },
        }

    @staticmethod
    def _aggregate_transfer(transfer: Transfer) -> Transfer:
        totals: dict[tuple[str, str], list[float]] = {}
        for item in transfer.reservations:
            bucket = totals.setdefault((item.resource, item.direction), [0, 0, 0.0, 0.0])
            bucket[0] += item.logical_bytes
            bucket[1] += item.physical_bytes
            bucket[2] += item.queue_wait_s
            bucket[3] += item.busy_s
        return Transfer(
            direction=transfer.direction,
            logical_bytes=transfer.logical_bytes,
            physical_media_bytes=transfer.physical_media_bytes,
            page_count=transfer.page_count,
            completion_s=transfer.completion_s,
            reservations=tuple(
                AggregateReservation(name, direction, int(values[0]), int(values[1]),
                                     values[2], values[3])
                for (name, direction), values in totals.items()
            ),
        )

    def _save_idle_template(
        self, key: tuple, ready_s: float, before: dict,
        transfers: list[Transfer],
    ) -> None:
        after = self._template_snapshot(before["media"])
        resource_deltas = {}
        for name, old in before["resources"].items():
            new = after["resources"][name]
            if new[6] == old[6]:
                continue
            resource_deltas[name] = (
                new[0] - ready_s, new[1] - ready_s,
                *(new[index] - old[index] for index in range(2, 7)),
            )
        media_deltas = []
        for index, (old_cursor, old_avail, old_busy) in before["media"].items():
            medium = self.media[index]
            new_cursor, new_avail, new_busy = after["media"][index]
            busy_delta = np.roll(new_busy - old_busy, -old_cursor)
            used = busy_delta > 0
            availability_offset = np.roll(new_avail - ready_s, -old_cursor)
            # A wave cannot change another stack's planes. Keep only the
            # participating stacks and precompute the relative active indices.
            active = np.flatnonzero(used)
            media_deltas.append((
                index, (new_cursor - old_cursor) % medium.planes,
                active, availability_offset, busy_delta, bool(used.all()),
                float(availability_offset[active].max()) if len(active) else None,
            ))
        template = {
            "resources": resource_deltas,
            "media": media_deltas,
            "transfers": tuple((
                item.direction, item.logical_bytes, item.physical_media_bytes,
                item.page_count, item.completion_s - ready_s, item.reservations,
            ) for item in transfers),
        }
        if self._shared_idle_template_pool is not None:
            for _, _, relative, availability, busy, _, _ in template["media"]:
                for array in (relative, availability, busy):
                    array.flags.writeable = False
            self._shared_idle_template_pool.put(
                self._shared_idle_structure_id, key, template
            )
        else:
            if len(self._idle_wave_templates) >= 256:
                self._idle_wave_templates.pop(next(iter(self._idle_wave_templates)))
            self._idle_wave_templates[key] = template

    def _replay_idle_template(self, template: dict, ready_s: float) -> list[Transfer]:
        resources = self._resources()
        for name, delta in template["resources"].items():
            resource = resources[name]
            resource.available_s = ready_s + delta[0]
            resource.last_ready_s = ready_s + delta[1]
            resource.busy_s += delta[2]
            resource.queue_wait_s += delta[3]
            resource.logical_bytes += delta[4]
            resource.physical_bytes += delta[5]
            resource.reservations += delta[6]
        for (index, cursor_delta, relative, availability, busy, all_used,
             horizon) in template["media"]:
            medium = self.media[index]
            cursor = medium.next_plane
            if all_used:
                split = medium.planes - cursor
                medium.plane_available_s[cursor:] = ready_s + availability[:split]
                medium.plane_available_s[:cursor] = ready_s + availability[split:]
                medium.plane_busy_s[cursor:] += busy[:split]
                medium.plane_busy_s[:cursor] += busy[split:]
            else:
                indices = (relative + cursor) % medium.planes
                medium.plane_available_s[indices] = ready_s + availability[relative]
                medium.plane_busy_s[indices] += busy[relative]
            medium.next_plane = (cursor + cursor_delta) % medium.planes
            if horizon is not None and ready_s + horizon > medium.plane_horizon_s:
                medium.plane_horizon_s = ready_s + horizon
        self.template_hit_count += 1
        return [Transfer(
            direction=direction, logical_bytes=logical, physical_media_bytes=physical,
            page_count=pages, completion_s=ready_s + completion,
            reservations=reservations,
        ) for direction, logical, physical, pages, completion, reservations in template["transfers"]]

    def transfer(
        self, *, stack: int, direction: str, logical_bytes: int, ready_s: float,
        plane_start: int | None = None, physical_media_bytes: int | None = None,
        aggregate: bool = False, io_mode: str = "contiguous",
    ) -> Transfer:
        item = (stack, direction, logical_bytes, ready_s, plane_start,
                physical_media_bytes)
        if io_mode != "contiguous":
            item = (*item, io_mode)
        return self.transfer_many([item], aggregate=aggregate)[0]

    def transfer_many(
        self, requests: list[tuple], *, aggregate: bool = False,
    ) -> list[Transfer]:
        if self.static_queue0 and requests:
            # Opt-in restored P1 reference: no unknown mixed-locality table,
            # no background read/program mixture, no placement adaptation.
            if len({item[1] for item in requests}) > 1:
                result = []
                group = []
                for item in requests:
                    if group and item[1] != group[0][1]:
                        result.extend(self.transfer_many(group, aggregate=aggregate)); group = []
                    group.append(item)
                result.extend(self.transfer_many(group, aggregate=aggregate))
                return result
            ready = max(max(item[3] for item in requests), self._horizon)
            if not self.lazy:
                ready = max(ready, *(resource.available_s for resource in self._resource_list),
                            *(medium.plane_horizon_s for medium in self.media))
            self.static_queue0_barrier_wait_s += max(0.0,ready-min(item[3] for item in requests))
            self.static_queue0_calls += 1
            requests = [(*item[:3], ready, *item[4:]) for item in requests]
        if not self.lazy or not aggregate or not requests:
            return self._exact_transfer_many(requests, aggregate=aggregate)
        ready = min(item[3] for item in requests)
        if ready + 1e-15 < self._horizon:
            raise ConfigurationError(
                f"lazy fabric operation at {ready} starts before idle horizon {self._horizon}"
            )
        key = ("transfer", tuple((*item[:3], item[3] - ready, *item[4:]) for item in requests))
        effect = self._effects.get(key)
        if effect is None:
            self.materialize()
            before = self._counter_state()
            transfers = self._exact_transfer_many(requests, aggregate=True)
            effect = self._make_effect(before, self._counter_state(), ready, transfers, ())
            if len(self._effects) >= self._effect_limit:
                self._effects.popitem(last=False)
            self._effects[key] = effect
            self._horizon = max(self._horizon, ready + effect.horizon)
            if self._journal is not None:
                self._journal.append((effect, ready))
            return transfers
        self._effects.move_to_end(key)
        self._apply_effect(effect, ready)
        if self._journal is not None:
            self._journal.append((effect, ready))
        return [
            Transfer(direction, logical, physical, pages, ready + completion, reservations)
            for (direction, logical, physical, pages, reservations), completion
            in zip(effect.transfers, effect.completions)
        ]

    def _exact_transfer_many(
        self, requests: list[tuple], *, aggregate: bool = False,
    ) -> list[Transfer]:
        """Schedule concurrent requests by actual stage readiness.

        Each bounded chunk is store-and-forward across four stages. Different
        chunks overlap on distinct resources; at most ``staging_slots_per_stack``
        chunks *per stack* may occupy intermediate buffers. A downstream
        stage cannot claim bytes before its complete upstream chunk arrives.
        """
        self.materialize()
        template_key = None
        template_before = None
        template_ready = 0.0
        if aggregate and self.enable_idle_templates:
            candidate = self._idle_wave_key(requests)
            if candidate is not None:
                template_ready, template_key = candidate
                idle = self._idle_at(template_ready)
                trace = getattr(self, "_rank_template_trace", None)
                if trace is not None and self._shared_idle_template_pool is not None:
                    trace.append((
                        self._shared_idle_structure_id, template_key, idle,
                    ))
                template = (
                    self._shared_idle_template_pool.get(
                        self._shared_idle_structure_id, template_key
                    ) if self._shared_idle_template_pool is not None
                    else self._idle_wave_templates.get(template_key)
                )
                if template is not None and idle:
                    return self._replay_idle_template(template, template_ready)
                if template is not None:
                    self.template_busy_fallback_count += 1
                elif idle:
                    template_before = self._template_snapshot(sorted({
                        item[0] for item in requests if 0 <= item[0] < len(self.media)
                    }))
                    self.template_miss_count += 1
        if aggregate and self._native_fabric_scheduler is not None:
            summaries = self._native_fabric_scheduler.schedule(self, requests)
            if summaries is not None:
                if template_before is not None and template_key is not None:
                    self._save_idle_template(
                        template_key, template_ready, template_before, summaries
                    )
                return summaries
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
                io_mode = "contiguous"
            elif len(item) == 5:
                stack, direction, logical_bytes, ready_s, plane_start = item
                physical_total = None
                io_mode = "contiguous"
            elif len(item) == 6:
                stack, direction, logical_bytes, ready_s, plane_start, physical_total = item
                io_mode = "contiguous"
            elif len(item) == 7:
                stack, direction, logical_bytes, ready_s, plane_start, physical_total, io_mode = item
            else:
                raise ConfigurationError("transfer request needs stack, direction, bytes, ready, optional plane/pages/IO mode")
            if io_mode not in {"contiguous", "scatter_pages"}:
                raise ConfigurationError("unsupported media IO command geometry")
            if stack < 0 or stack >= len(self.media):
                raise ConfigurationError(f"invalid media stack {stack}")
            if direction not in {"read", "write"} or logical_bytes < 0 or ready_s < 0:
                raise ConfigurationError("invalid memory transfer request")
            if logical_bytes == 0 and physical_total not in (None, 0):
                raise ConfigurationError("zero logical bytes cannot consume physical pages")
            chunks = []
            remaining = logical_bytes
            if physical_total is not None and (
                physical_total < logical_bytes or physical_total % self.media[stack].page_bytes
            ):
                raise ConfigurationError("physical_media_bytes must cover logical bytes in whole pages")
            while remaining:
                chunk = min(remaining, self.pipeline_chunk_bytes)
                chunks.append((chunk, math.ceil(chunk / self.media[stack].page_bytes)))
                remaining -= chunk
            if physical_total is not None:
                page = self.media[stack].page_bytes
                extra_pages = physical_total // page - sum(base_pages for _, base_pages in chunks)
                if extra_pages < 0:
                    raise ConfigurationError("physical pages cannot cover independently aligned chunks")
                consumed = 0
                expanded = []
                for chunk, base_pages in chunks:
                    before = extra_pages * consumed // logical_bytes
                    consumed += chunk
                    after = extra_pages * consumed // logical_bytes
                    expanded.append((chunk, base_pages + after - before))
                chunks = expanded
            page = self.media[stack].page_bytes
            physical_page_limit = self.staging_buffer_bytes_per_slot // page
            repartitioned = any(pages > physical_page_limit for _, pages in chunks)
            if repartitioned:
                if physical_page_limit < 1:
                    raise ConfigurationError("finite staging slot cannot hold one media page")
                bounded = []
                for chunk, pages in chunks:
                    done_pages = done_logical = 0
                    while done_pages < pages:
                        take = min(physical_page_limit, pages - done_pages)
                        done_pages += take
                        logical_end = (chunk * done_pages + pages - 1) // pages
                        logical_part = logical_end - done_logical
                        if not 0 < logical_part <= take * page:
                            raise ConfigurationError("physical chunks need nonempty logical payloads")
                        bounded.append((logical_part, take))
                        done_logical = logical_end
                    assert done_logical == chunk
                chunks = bounded
            plane_offsets = None
            if repartitioned:
                plane_offsets = []
                consumed_pages = 0
                for _, pages in chunks:
                    plane_offsets.append(consumed_pages)
                    consumed_pages += pages
            chunks = [(chunk, pages * page) for chunk, pages in chunks]
            states.append({
                "stack": stack, "direction": direction, "logical": logical_bytes,
                "ready": ready_s, "chunks": chunks, "plane_start": plane_start,
                "io_mode": io_mode, "plane_offsets": plane_offsets,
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
            io_commands = (medium.io_commands(bytes_, physical_bytes, state["io_mode"])
                           if hasattr(medium, "io_commands") else None)
            plane_start = state["plane_start"]
            if plane_start is not None:
                offsets = state["plane_offsets"]
                plane_start += (offsets[chunk_id] if offsets is not None else
                                chunk_id * (self.pipeline_chunk_bytes // medium.page_bytes))
            if direction == "read":
                if stage == 0:
                    reservation = medium.reserve_plane(
                        ready, bytes_, "read", plane_start=plane_start,
                        physical_bytes=physical_bytes, io_commands=io_commands,
                    )
                elif stage == 1:
                    reservation = medium.reserve_bus(
                        ready, bytes_, "read", physical_bytes=physical_bytes,
                        io_commands=io_commands,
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
                        io_commands=io_commands,
                    )
                else:
                    reservation = medium.reserve_plane(
                        ready, bytes_, "write", plane_start=plane_start,
                        physical_bytes=physical_bytes, io_commands=io_commands,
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

        transfers = [Transfer(
            direction=state["direction"], logical_bytes=state["logical"],
            physical_media_bytes=state["physical"],
            page_count=state["physical"] // self.media[state["stack"]].page_bytes,
            completion_s=state["completion"],
            reservations=tuple(state["reservations"]),
        ) for state in states]
        if not aggregate:
            return transfers
        summaries = [self._aggregate_transfer(item) for item in transfers]
        if template_before is not None and template_key is not None:
            self._save_idle_template(template_key, template_ready, template_before, summaries)
        return summaries

    def primary_access(self, ready_s: float, *, read_bytes: int = 0, write_bytes: int = 0) -> tuple[Reservation, ...]:
        """One read/write bus. No free doubling from separate nominal directions."""
        if self.primary_bus is None:
            raise ConfigurationError("primary bus is not configured")
        if self.lazy:
            if ready_s + 1e-15 < self._horizon:
                raise ConfigurationError(
                    f"lazy primary access at {ready_s} starts before idle horizon {self._horizon}"
                )
            key = ("primary", read_bytes, write_bytes)
            effect = self._effects.get(key)
            if effect is None:
                self.materialize()
                before = self._counter_state()
                result = self._exact_primary_access(
                    ready_s, read_bytes=read_bytes, write_bytes=write_bytes
                )
                effect = self._make_effect(before, self._counter_state(), ready_s, (), result)
                if len(self._effects) >= self._effect_limit:
                    self._effects.popitem(last=False)
                self._effects[key] = effect
                self._horizon = max(self._horizon, ready_s + effect.horizon)
            else:
                self._effects.move_to_end(key)
                self._apply_effect(effect, ready_s)
                result = tuple(
                    Reservation(resource, ready_s, ready_s + start, ready_s + end,
                                logical, physical, direction)
                    for resource, start, end, logical, physical, direction in effect.reservations
                )
            if self._journal is not None:
                self._journal.append((effect, ready_s))
            return result
        return self._exact_primary_access(ready_s, read_bytes=read_bytes, write_bytes=write_bytes)

    def _exact_primary_access(self, ready_s: float, *, read_bytes: int = 0,
                              write_bytes: int = 0) -> tuple[Reservation, ...]:
        result = []
        if read_bytes:
            result.append(self.primary_bus.reserve(ready_s, logical_bytes=read_bytes, direction="read"))
        if write_bytes:
            result.append(self.primary_bus.reserve(ready_s, logical_bytes=write_bytes, direction="write"))
        return tuple(result)


@dataclass(frozen=True, slots=True)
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
        self.removed_entries = 0
        self.removed_bytes = 0
        self.occupancy_bytes = 0
        self.peak_bytes = 0
        self.entries: OrderedDict[Hashable, CacheEntry] = OrderedDict()
        self.hits = 0
        self.misses = 0
        self.dirty_evictions = 0
        # Optional secondary index maintained by specialized memory systems.
        # The cache remains the sole owner of admission, LRU and eviction.
        self.on_entry_change = None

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
        old = None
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
        entry = CacheEntry(key, bytes_, dirty)
        self.entries[key] = entry
        self.occupancy_bytes += bytes_
        self.peak_bytes = max(self.peak_bytes, self.occupancy_bytes)
        if self.on_entry_change is not None:
            if old is not None:
                self.on_entry_change(old, False)
            for victim in evicted:
                self.on_entry_change(victim, False)
            self.on_entry_change(entry, True)
        return tuple(evicted)

    def remove(self, key: Hashable) -> CacheEntry | None:
        entry = self.entries.pop(key, None)
        if entry is not None:
            self.occupancy_bytes -= entry.bytes
            self.removed_entries += 1
            self.removed_bytes += entry.bytes
            if self.on_entry_change is not None:
                self.on_entry_change(entry, False)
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
        if self.on_entry_change is not None:
            for victim in evicted:
                self.on_entry_change(victim, False)
        return tuple(evicted)
