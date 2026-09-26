"""Event-ready FIFO resources; no reservation of future downstream bandwidth."""
from collections import deque
from dataclasses import dataclass
import heapq
import math

@dataclass(frozen=True)
class ResourceEvent:
    resource: str
    command_id: str
    requested_s: float
    started_s: float
    ended_s: float

class EventLoop:
    def __init__(self):
        self.now = 0.0
        self._events = []
        self._sequence = 0

    def at(self, time_s, callback):
        if not math.isfinite(time_s) or time_s < self.now - 1e-12:
            raise ValueError("event scheduled before current simulated time")
        self._sequence += 1
        heapq.heappush(self._events, (max(time_s, self.now), self._sequence, callback))

    def run(self):
        while self._events:
            self.now, _, callback = heapq.heappop(self._events)
            callback()

class Pool:
    def __init__(self, loop, name, slots=1, events=None):
        if slots < 1:
            raise ValueError("a modeled buffer/resource needs positive capacity")
        self.loop, self.name, self.slots = loop, name, slots
        self.events = events if events is not None else []
        self.waiting = deque()
        self.used = self.peak = 0
        self.busy_s = self.queue_wait_s = 0.0

    def acquire(self, command_id, callback):
        self.waiting.append((self.loop.now, command_id, callback))
        self._grant()

    def _grant(self):
        while self.waiting and self.used < self.slots:
            ready, cid, callback = self.waiting.popleft()
            start = self.loop.now
            self.used += 1
            self.peak = max(self.peak, self.used)
            self.queue_wait_s += start - ready
            state = [False]
            def release(ready=ready, start=start, cid=cid, state=state):
                if state[0]:
                    raise RuntimeError("resource lease released twice")
                state[0] = True
                self.used -= 1
                self.busy_s += self.loop.now - start
                self.events.append(ResourceEvent(self.name, cid, ready, start, self.loop.now))
                self._grant()
            self.loop.at(start, lambda callback=callback, release=release: callback(release))

    def service(self, cid, duration_s, complete, on_start=None):
        if duration_s is None:
            raise NotImplementedError(self.name + " service time is not_modeled")
        if not math.isfinite(duration_s) or duration_s < 0:
            raise ValueError("service duration must be finite nonnegative seconds")
        def acquired(release):
            if on_start:
                on_start()
            def end():
                release()
                complete()
            self.loop.at(self.loop.now + duration_s, end)
        self.acquire(cid, acquired)


class ResourceSet:
    """Atomic acquisition of array/periphery resources; avoids hold-and-wait artifacts."""
    def __init__(self, loop, capacities, events):
        self.loop, self.capacities, self.events = loop, dict(capacities), events
        self.used = {key: 0 for key in capacities}
        self.peak = dict(self.used)
        self.busy_s = {key: 0.0 for key in capacities}
        self.queue_wait_s = dict(self.busy_s)
        self.pending = []

    def service(self, cid, resources, duration, complete, on_start):
        self.pending.append((self.loop.now, cid, tuple(resources), duration, complete, on_start))
        self._grant()

    def _grant(self):
        for task in list(self.pending):
            ready, cid, names, duration, complete, on_start = task
            if any(self.used[n] >= self.capacities[n] for n in names):
                continue
            self.pending.remove(task)
            start = self.loop.now
            for n in names:
                self.used[n] += 1
                self.peak[n] = max(self.peak[n], self.used[n])
                self.queue_wait_s[n] += start - ready
            def begin(names=names, start=start, ready=ready, cid=cid,
                      duration=duration, complete=complete, on_start=on_start):
                on_start()
                def end():
                    for n in names:
                        self.used[n] -= 1
                        self.busy_s[n] += duration
                        self.events.append(ResourceEvent(n, cid, ready, start, self.loop.now))
                    self._grant()
                    complete()
                self.loop.at(start + duration, end)
            self.loop.at(start, begin)
