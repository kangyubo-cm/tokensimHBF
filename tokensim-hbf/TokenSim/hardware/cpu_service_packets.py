"""Exact idle transfer replay, including original finite-resource counters.

Only memoize already evaluated fabric effects. Cache residency, dirty eviction,
request scheduling and physical parameters remain in the reference caller.
"""
from collections import OrderedDict

FIELDS = ("logical_read_bytes", "logical_write_bytes", "physical_read_bytes",
          "physical_write_bytes", "queue_wait_s", "service_busy_s")
STATS = ("physical_page_read_bytes", "physical_page_write_bytes", "h2f_read_bytes", "h2f_write_bytes")

class ServicePackets:
    def __init__(self, memory, limit=1024):
        self.memory = memory
        self.limit = limit
        self.packets = OrderedDict()
        self.hits = 0
        self.pending = {}
        self.rows_epoch = None
        self.rows_prepared = set()
        memory.fabric._before_materialize = self.flush
        bus = memory.fabric.primary_bus
        index = next(i for i, resource in enumerate(memory.fabric._resource_list) if resource is bus)
        self.primary_spec = (index, bus.bandwidth_bytes_per_s, bus.latency_s, bus.name,
                             memory._resource_kind(bus.name))

    def flush(self):
        pending = self.pending
        self.pending = {}
        for packet, count, ready in pending.values():
            self.memory._cpu_kernels.replay_service_packet(self.memory, packet, ready, count, True)


    def replay(self, items, classes, ready):
        m = self.memory
        f = m.fabric
        if not items or not f.lazy or not f.static_queue0 or ready < f._horizon:
            return None
        if len(items) != len(classes):
            raise ValueError("each transfer needs one tensor class")
        direction = items[0][1]
        if any(item[1] != direction for item in items):
            return None
        # Exactly the key used by transfer_many after its queue0 barrier.
        key = ("transfer", tuple((*item[:3], 0.0, *item[3:]) for item in items))
        effect = f._effects.get(key)
        if effect is None:
            return None
        cache_key = (id(effect), tuple(classes))
        packet = self.packets.get(cache_key)
        if packet is None:
            rows = {}
            ids = {}
            totals = [0, 0, 0, 0]
            for transfer, tensor in zip(effect.transfers, classes):
                direction, logical, physical, pages, reservations = transfer
                index = int(direction != "read")
                totals[index] += physical
                totals[index + 2] += logical
                for reservation in reservations:
                    kind = m._resource_kind(reservation.resource)
                    row_key = (kind, tensor)
                    values = rows.setdefault(row_key, [0, 0, 0, 0, 0.0, 0.0])
                    members = ids.setdefault(row_key, [])
                    if reservation.resource not in members:
                        members.append(reservation.resource)
                    d = int(reservation.direction != "read")
                    values[d] += reservation.logical_bytes
                    values[d + 2] += reservation.physical_bytes
                    values[4] += reservation.queue_wait_s
                    values[5] += reservation.busy_s
            packet = (effect, tuple((k, tuple(ids[k]), tuple(v)) for k, v in rows.items()),
                      tuple(zip(STATS, totals)), max(effect.completions, default=0.0))
            if len(self.packets) >= self.limit:
                old_key, _ = self.packets.popitem(last=False)
                self.rows_prepared.discard(old_key)
            self.packets[cache_key] = packet
        else:
            self.packets.move_to_end(cache_key)
        # Keep the original effect LRU and bounded cache policy.
        f._effects.move_to_end(key)
        # Account once per distinct packet at an observation boundary. Timing,
        # cache transitions and first-touch resource ordering remain immediate.
        if self.rows_epoch is not m._step_resources:
            self.rows_epoch = m._step_resources
            self.rows_prepared.clear()
        if cache_key not in self.rows_prepared:
            for row_key, ids, values in packet[1]:
                m._merge_unit_row(row_key, ids, values, 0)
            self.rows_prepared.add(cache_key)
        if len(self.pending) >= self.limit and cache_key not in self.pending:
            self.flush()
        entry = self.pending.get(cache_key)
        if entry is None:
            self.pending[cache_key] = [packet, 1, ready]
        else:
            entry[1] += 1
            entry[2] = ready
        f._horizon = max(f._horizon, ready + effect.horizon)
        # SSD last-direction metadata is state, not an additive counter.
        for index, last_direction, fields in effect.ssd:
            f._lazy_ssd[index] = (last_direction, fields)
        f.static_queue0_calls += 1
        if f._journal is not None:
            f._journal.append((effect, ready))
        self.hits += 1
        return ready + packet[3]
