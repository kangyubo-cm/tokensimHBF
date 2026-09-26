"""Page commands, finite per-plane registers and explicitly queued device/package paths."""
from dataclasses import dataclass, field
from enum import Enum
import math
from .geometry import Geometry, PageAddress, BlockAddress
from .scheduler import EventLoop, Pool, ResourceSet
from .stats import ByteStats
from .wear import WearTracker

class MediaOperation(str, Enum):
    READ = "read_page"
    PROGRAM = "program_page"
    ERASE = "erase_block"
    FENCE = "fence"

@dataclass(frozen=True)
class MediaCommand:
    command_id: str
    operation: MediaOperation
    address: PageAddress | BlockAddress | None
    timestamp: float = 0.0
    depends_on: tuple[str, ...] = ()
    parent_op_id: str = "micro"
    cause: str = "host"              # host/gc/rmw
    logical_bytes: int = 0
    copy_id: str | None = None

@dataclass(frozen=True)
class MediaTiming:
    read_s: float | None
    program_s: float | None
    erase_s: float | None
    latch_copy_s: float | None = None

    def __post_init__(self):
        for value in self.__dict__.values():
            if value is not None and (not math.isfinite(value) or value < 0):
                raise ValueError("media times must be nonnegative seconds, or None/not_modeled")

@dataclass(frozen=True)
class PathHop:
    name: str
    bandwidth_Bps: float
    latency_s: float
    scope: str = "stack"             # stack/die/global
    role: str = "internal"           # internal/base/phy/package
    full_duplex: bool = False

    def __post_init__(self):
        if not math.isfinite(self.bandwidth_Bps) or self.bandwidth_Bps <= 0:
            raise ValueError("a modeled path needs finite positive bytes/s")
        if not math.isfinite(self.latency_s) or self.latency_s < 0:
            raise ValueError("path latency must be finite nonnegative seconds")
        if self.scope not in {"stack", "die", "global"}:
            raise ValueError("unknown path sharing scope")
        if self.role not in {"internal", "base", "phy", "package"}:
            raise ValueError("unknown path role")

@dataclass(frozen=True)
class DeviceConfig:
    geometry: Geometry
    timing: MediaTiming
    read_path: tuple[PathHop, ...] = ()
    page_buffers_per_plane: int = 1
    cache_buffers_per_plane: int = 1
    read_cache_pipeline_enabled: bool = True
    gc_copy_buffer_scope: str = "global"
    array_busy_domain: str = "plane"  # die only when that restriction is explicitly chosen
    peripheral_organization: str = "per_die"
    peripheral_lanes_per_scope: int | None = None
    topology: str = "array_only_ablation"
    assumptions: tuple[str, ...] = ()

    def __post_init__(self):
        if self.page_buffers_per_plane < 1 or self.cache_buffers_per_plane < 0:
            raise ValueError("invalid finite page/cache buffer count")
        if self.gc_copy_buffer_scope not in {"global","stack"}:
            raise ValueError("unknown copy-buffer sharing scope")
        if self.array_busy_domain not in {"plane", "die"}:
            raise ValueError("unknown NAND busy domain")
        if self.peripheral_organization not in {"per_die", "base_die"}:
            raise ValueError("use semantic peripheral organization names")
        if self.peripheral_lanes_per_scope is not None and self.peripheral_lanes_per_scope < 1:
            raise ValueError("explicit peripheral lane count must be positive")

class MediaEngine:
    def __init__(self, config: DeviceConfig):
        self.config, self.geometry = config, config.geometry
        self.loop = EventLoop()
        self.events = []
        self.stats = ByteStats()
        self.wear = WearTracker(self.geometry)
        self.written = set()
        self.pools = {}
        self.page_buffers = {}
        self.cache_buffers = {}
        capacities = {}
        for plane in self.geometry.planes():
            label = self._plane_name(plane)
            self.page_buffers[plane] = self._pool(label + "/page_buffer", config.page_buffers_per_plane)
            if config.cache_buffers_per_plane:
                self.cache_buffers[plane] = self._pool(label + "/cache_buffer", config.cache_buffers_per_plane)
            capacities[self._array_name(plane)] = 1
            if config.peripheral_lanes_per_scope is not None:
                capacities[self._periphery_name(plane)] = config.peripheral_lanes_per_scope
        self.arrays = ResourceSet(self.loop, capacities, self.events)
        self.gc_buffer = self._pool("base/copy_merge_buffer", 1) if config.gc_copy_buffer_scope=="global" else None
        self.stack_gc_buffers = ({s:self._pool(f"s{s}/base/copy_merge_buffer",1) for s in range(self.geometry.stacks)}
                                 if config.gc_copy_buffer_scope=="stack" else {})
        self.gc_leases = {}
        self.path_bytes = {}
        self.completed = {}
        self.eligible = {}
        self.started = set()
        self.waiters = {}
        self.remaining_dependencies = {}
        self.arrived = set()
        self.commands = {}

    @staticmethod
    def _plane_name(plane):
        return "s%d/d%d/p%d" % plane

    def _array_name(self, plane):
        return (self._plane_name(plane) if self.config.array_busy_domain == "plane"
                else "s%d/d%d" % plane[:2]) + "/array"

    def _periphery_name(self, plane):
        return ("s%d/d%d" % plane[:2] if self.config.peripheral_organization == "per_die"
                else "s%d/base" % plane[0]) + "/periphery"

    def _pool(self, name, slots=1):
        if name not in self.pools:
            self.pools[name] = Pool(self.loop, name, slots, self.events)
        return self.pools[name]

    def _path(self, command, direction, complete):
        hops = list(self.config.read_path)
        if command.cause in {"gc", "rmw"}:
            hops = [x for x in hops if x.role in {"internal", "base"}]
        if direction == "write":
            hops.reverse()
        address = command.address
        def visit(index):
            if index == len(hops):
                complete()
                return
            hop = hops[index]
            suffix = ("global" if hop.scope == "global" else
                      "s%d" % address.stack if hop.scope == "stack" else
                      "s%d/d%d" % (address.stack, address.die))
            name = hop.name + "/" + suffix + (("/" + direction) if hop.full_duplex else "")
            amount = (self.geometry.page_bytes if hop.role in {"internal", "base"}
                      else command.logical_bytes or self.geometry.page_bytes)
            self.path_bytes[name] = self.path_bytes.get(name, 0) + amount
            self._pool(name).service(command.command_id,
                hop.latency_s + amount / hop.bandwidth_Bps,
                lambda: visit(index + 1))
        visit(0)

    def _array(self, command, duration, complete):
        if duration is None:
            raise NotImplementedError(command.operation.value + " latency is not_modeled")
        addr = command.address
        plane = (addr.stack, addr.die, addr.plane)
        names = [self._array_name(plane)]
        if self.config.peripheral_lanes_per_scope is not None:
            names.append(self._periphery_name(plane))
        def validate_start():
            if command.operation == MediaOperation.READ and addr not in self.written:
                raise ValueError("read from an unprogrammed page")
            if command.operation == MediaOperation.PROGRAM:
                if addr in self.written:
                    raise ValueError("NAND cannot program a page twice before block erase")
                self.written.add(addr)
        self.arrays.service(command.command_id, names, duration, complete, validate_start)

    def _finish(self, command):
        page = self.geometry.page_bytes
        if command.operation == MediaOperation.READ:
            if command.cause == "gc": self.stats.gc_read_bytes += page
            elif command.cause == "rmw": self.stats.rmw_read_bytes += page
            else:
                self.stats.host_read_bytes += command.logical_bytes or page
                self.stats.foreground_physical_read_bytes += page
        elif command.operation == MediaOperation.PROGRAM:
            if command.cause == "gc":
                self.stats.gc_program_bytes += page
            else:
                self.stats.host_write_bytes += command.logical_bytes or page
                self.stats.host_page_program_bytes += page
            if command.copy_id is not None:
                self.gc_leases.pop(command.copy_id)()
        elif command.operation == MediaOperation.ERASE:
            self.written.difference_update(self.geometry.pages_in(command.address))
            self.wear.record_erase(command.address)
            self.stats.erase_operations += 1
            self.stats.erase_bytes += self.geometry.pages_per_block * page
        self.completed[command.command_id] = self.loop.now
        for follow in self.waiters.pop(command.command_id, {}).values():
            self.remaining_dependencies[follow.command_id] -= 1
            self._try_start(follow)

    def _execute(self, command):
        if command.operation == MediaOperation.FENCE:
            self._finish(command)
            return
        addr = command.address
        plane = (addr.stack, addr.die, addr.plane)
        if command.operation == MediaOperation.ERASE:
            self._array(command, self.config.timing.erase_s, lambda: self._finish(command))
            return
        if command.operation == MediaOperation.READ:
            def read_with_page_buffer(release_page):
                def array_done():
                    def drain(release_cache):
                        def copied():
                            release_page()
                            def complete():
                                release_cache()
                                self._finish(command)
                            self._path(command, "read", complete)
                        if self.config.timing.latch_copy_s is None:
                            raise NotImplementedError("page-to-cache register copy latency is not_modeled")
                        self.loop.at(self.loop.now + self.config.timing.latch_copy_s, copied)
                    if plane in self.cache_buffers and self.config.read_cache_pipeline_enabled:
                        self.cache_buffers[plane].acquire(command.command_id, drain)
                    else:
                        self._path(command, "read", lambda: (release_page(), self._finish(command)))
                self._array(command, self.config.timing.read_s, array_done)
            def begin():
                self.page_buffers[plane].acquire(command.command_id, read_with_page_buffer)
            if command.cause in {"gc", "rmw"}:
                def hold_copy_buffer(release):
                    self.gc_leases[command.copy_id] = release
                    begin()
                (self.stack_gc_buffers[addr.stack] if self.stack_gc_buffers else self.gc_buffer).acquire(command.command_id, hold_copy_buffer)
            else: begin()
        else:
            # Normal program: page register held from ingress through tPROG.
            # Optional NAND cache-program commands are deliberately not modeled.
            def program_with_page_buffer(release_page):
                def complete():
                    release_page()
                    self._finish(command)
                self._path(command, "write", lambda: self._array(command, self.config.timing.program_s, complete))
            self.page_buffers[plane].acquire(command.command_id, program_with_page_buffer)

    def _try_start(self, command):
        if command.command_id in self.started:
            return
        if command.command_id not in self.arrived or self.remaining_dependencies[command.command_id]:
            return
        self.started.add(command.command_id)
        self.eligible[command.command_id] = self.loop.now
        self._execute(command)

    def run(self, commands, *, preloaded=()):
        if self.commands:
            raise RuntimeError("MediaEngine is single-use; construct a fresh engine for a new experiment")
        commands = list(commands)
        seen = set()
        for command in commands:
            if command.command_id in seen or not command.command_id:
                raise ValueError("command IDs must be unique")
            if any(dep not in seen for dep in command.depends_on):
                raise ValueError("command stream must be topologically ordered")
            if not math.isfinite(command.timestamp) or command.timestamp < 0:
                raise ValueError("invalid command timestamp")
            if command.operation == MediaOperation.ERASE:
                self.geometry.pages_in(command.address)
            elif command.operation != MediaOperation.FENCE:
                if type(command.address) is not PageAddress:
                    raise TypeError("read/program address must identify one page")
                self.geometry.validate(command.address)
            self.commands[command.command_id] = command
            deps=set(command.depends_on)
            self.remaining_dependencies[command.command_id]=len(deps)
            for dep in deps:self.waiters.setdefault(dep,{})[command.command_id]=command
            seen.add(command.command_id)
        for page in preloaded:
            self.geometry.validate(page)
            self.written.add(page)
        for command in commands:
            # Eligibility cannot precede its timestamp even if predecessors finish earlier.
            def arrive(command=command):
                self.arrived.add(command.command_id)
                self._try_start(command)
            self.loop.at(command.timestamp, arrive)
        self.loop.run()
        if len(self.completed) != len(commands):
            raise RuntimeError("unfinished physical command graph (buffer/dependency deadlock)")
        return self

    def resource_stats(self):
        rows = {name: {"capacity": p.slots, "peak": p.peak, "busy_s": p.busy_s,
                       "cumulative_queue_wait_s": p.queue_wait_s}
                for name, p in self.pools.items()}
        rows.update({name: {"capacity": capacity, "peak": self.arrays.peak[name],
                           "busy_s": self.arrays.busy_s[name],
                           "cumulative_queue_wait_s": self.arrays.queue_wait_s[name]}
                     for name, capacity in self.arrays.capacities.items()})
        return rows
