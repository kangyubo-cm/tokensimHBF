"""Bounded offline semantic replay with explicit physical commands and GC costs."""
from collections import Counter, defaultdict
from dataclasses import dataclass, asdict
import hashlib,json,math
from .interfaces import MemoryOp, Operation, HBFMicroResult
from .mapping import MappingStore, CapacityError
from .gc import choose_victim
from .policies import POLICIES, PolicyMappingStore
from .media import MediaCommand, MediaOperation, MediaEngine

@dataclass
class RunResult:
    operations: list[HBFMicroResult]
    stats: dict
    resource_stats: dict
    wear: dict | None
    layout_read_wave_amplification: dict
    capabilities: dict
    config_sha256: str
    trace_sha256: str
    events: list
    physical_commands: list
    traffic_by_object_type: dict

    def to_dict(self):
        return asdict(self)

class HBFMicroSimulator:
    def __init__(self, config, *, mapping="naive_object_local", gc_enabled=False,
                 reserve_blocks=1, max_physical_commands=20000):
        self.config = config
        self.store = (PolicyMappingStore(config.geometry,mapping,config.timing.read_s,config.timing.program_s)
                      if mapping in POLICIES else MappingStore(config.geometry, mapping))
        self.gc_enabled = gc_enabled
        if gc_enabled and config.timing.erase_s is None:
            raise ValueError("GC requires a modeled erase service time")
        self.reserve_pages = reserve_blocks * config.geometry.pages_per_block if gc_enabled else 0
        if self.reserve_pages >= config.geometry.page_count:
            raise ValueError("GC reserve consumes the whole device")
        self.commands = []
        self.frontier = set()
        self.max_physical_commands = max_physical_commands
        self.done_ids = {}
        self.last_writer = {}
        self.readers = {}
        self.last_gc = None
        self.gc_count = 0
        self.used = False
        self.initial_pages = set()

    def preload(self, object_id, size, version=0):
        if self.used: raise RuntimeError("initialization must precede replay")
        if (size + self.config.geometry.page_bytes - 1) // self.config.geometry.page_bytes > self.max_physical_commands:
            raise ValueError("preload exceeds bounded micro scope; use a smaller window")
        self.store.preload(object_id, size, version)
        self.initial_pages = set(self.store.pages)

    def _add(self, cid, kind, address, timestamp, deps, parent, cause="host", logical=0, copy_id=None):
        if len(self.commands) >= self.max_physical_commands:
            raise ValueError("physical command limit reached; detailed full-trace replay is out of scope")
        deps = tuple(dict.fromkeys(deps))
        self.frontier.difference_update(deps)
        self.frontier.add(cid)
        self.commands.append(MediaCommand(cid, kind, address, timestamp,
                                         deps, parent, cause, logical, copy_id))
        return cid

    def _gc(self, timestamp, parent):
        plan = choose_victim(self.store)
        if plan is None: return False
        self.gc_count += 1
        prefix = f"gc:{self.gc_count}"
        # Explicit stop-the-world reference: earlier accesses finish before GC.
        # This conservative policy is NOT a model of background HBFlex GC.
        previous = sorted(self.frontier)
        for i, (key, source) in enumerate(plan.live_pages):
            destination = self.store.allocate(key, (plan.victim,), allowed_stack=plan.victim.stack)
            copy_id = f"{prefix}:copy:{i}"
            read = self._add(copy_id + ":read", MediaOperation.READ, source,
                             timestamp, previous, parent, "gc", copy_id=copy_id)
            program = self._add(copy_id + ":program", MediaOperation.PROGRAM, destination,
                                timestamp, [read], parent, "gc", copy_id=copy_id)
            self.store.bind(key, destination)
            previous = [program]     # one explicitly bounded controller copy buffer
        erase = self._add(prefix + ":erase", MediaOperation.ERASE, plan.victim,
                          timestamp, previous, parent, "gc")
        self.store.erase_metadata(plan.victim)
        self.last_gc = erase
        return True

    def _space(self, key, timestamp, parent):
        if self.gc_enabled and self.store.free_pages <= self.reserve_pages:
            self._gc(timestamp, parent)
        # Reserve is overprovisioning for *new* live data; overwrites may use it
        # to create invalid pages, after which GC can reclaim the old block.
        if (not self.store.free_pages or
            self.gc_enabled and key not in self.store.logical and self.store.free_pages <= self.reserve_pages):
            raise CapacityError("live data plus explicit GC reserve exceeds capacity")

    def _compile(self, ops):
        page_bytes = self.config.geometry.page_bytes
        for op in ops:
            if hasattr(self.store,"begin_operation"):self.store.begin_operation(op)
            if op.op_id in self.done_ids:
                raise ValueError("semantic op IDs must be unique")
            if any(dep not in self.done_ids for dep in op.depends_on):
                raise ValueError("MemoryOp stream must be topologically ordered")
            explicit = [self.done_ids[x] for x in op.depends_on]
            if (op.offset % page_bytes + op.size + page_bytes - 1) // page_bytes > self.max_physical_commands:
                raise ValueError("logical span exceeds bounded micro scope")
            keys = [(op.logical_object_id, i) for i in range(
                op.offset // page_bytes, (op.offset + op.size + page_bytes - 1) // page_bytes)] if op.size else []
            if op.operation == Operation.DISCARD and op.size == 0:
                keys = [key for key in self.store.logical if key[0] == op.logical_object_id]
            implicit = [self.last_writer[k] for k in keys if k in self.last_writer]
            if op.operation in {Operation.WRITE, Operation.DISCARD}:
                implicit += [x for key in keys for x in self.readers.get(key, ())]
            gate = self._add(op.op_id + ":eligible", MediaOperation.FENCE, None,
                             op.timestamp, explicit + implicit, op.op_id)
            children = []
            if op.operation == Operation.WRITE:
                if op.logical_object_id in self.store.immutable:
                    raise ValueError("immutable snapshot cannot be updated in place")
                prior = self.store.versions.get(op.logical_object_id, -1)
                version = prior + 1 if op.object_version is None else op.object_version
                if version <= prior:
                    raise ValueError("object versions must increase on writes")
                self.store.versions[op.logical_object_id] = version
            elif op.operation == Operation.READ and op.object_version is not None:
                if self.store.versions.get(op.logical_object_id) != op.object_version:
                    raise ValueError("read requests a stale/unavailable object version")
            for i, key in enumerate(keys):
                start = max(0, op.offset - key[1] * page_bytes)
                end = min(page_bytes, op.offset + op.size - key[1] * page_bytes)
                cid = op.op_id + f":page:{i}"
                deps = [gate] + ([self.last_gc] if self.last_gc else [])
                if op.operation == Operation.READ:
                    self.store.require_span(key, start, end)
                    child = self._add(cid, MediaOperation.READ, self.store.logical[key],
                                      op.timestamp, deps, op.op_id, logical=end-start)
                    if hasattr(self.store,"note_access"):self.store.note_access(self.store.logical[key])
                    children.append(child)
                elif op.operation == Operation.WRITE:
                    self._space(key, op.timestamp, op.op_id)
                    old = self.store.logical.get(key)
                    partial = old is not None and (start != 0 or end != page_bytes)
                    address = self.store.allocate(key, allowed_stack=old.stack if partial else None)
                    deps = [gate] + ([self.last_gc] if self.last_gc else [])
                    copy_id = cid + ":merge" if partial else None
                    if partial:
                        rmw = self._add(cid + ":rmw", MediaOperation.READ, old,
                                        op.timestamp, deps, op.op_id, "rmw", copy_id=copy_id)
                        deps = [rmw]
                    child = self._add(cid, MediaOperation.PROGRAM, address,
                                      op.timestamp, deps, op.op_id,
                                      logical=(op.metadata.get("host_ingress_bytes",op.size) if len(keys)==1 else end-start), copy_id=copy_id)
                    if hasattr(self.store,"note_access"):self.store.note_access(address,write=True)
                    self.store.bind(key, address)
                    self.store.add_span(key, start, end)
                    children.append(child)
                elif op.operation == Operation.DISCARD:
                    if op.size and (start != 0 or end != page_bytes):
                        raise NotImplementedError("subpage DISCARD is not_modeled; release whole pages/object")
                    self.store.discard(key)
            done = self._add(op.op_id + ":done", MediaOperation.FENCE, None,
                             op.timestamp, children or [gate], op.op_id)
            self.done_ids[op.op_id] = done
            for key in keys:
                if op.operation == Operation.READ:
                    self.readers.setdefault(key, []).append(done)
                elif op.operation in {Operation.WRITE, Operation.DISCARD}:
                    self.last_writer[key] = done
                    self.readers[key] = []
            if op.operation == Operation.WRITE and op.metadata.get("immutable"):
                self.store.immutable.add(op.logical_object_id)

    def run(self, operations):
        if self.used: raise RuntimeError("v0.1 replay objects are single-use; state checkpointing is not_modeled")
        self.used = True
        operations = list(operations)
        if len(operations) > 10000:
            raise ValueError("micro replay limited to10000 semantic operations; use system-level service models for long traces")
        if any(a.timestamp > b.timestamp for a,b in zip(operations,operations[1:])):
            raise ValueError("semantic trace must be issue-time ordered; equal timestamps retain input order")
        self._compile(operations)
        engine = MediaEngine(self.config).run(self.commands, preloaded=self.initial_pages)
        results = []
        by_parent=defaultdict(list)
        command_parents={}
        for c in self.commands:
            by_parent[c.parent_op_id].append(c)
            command_parents[c.command_id]=c.parent_op_id
        queue_wait=Counter()
        for e in engine.events:queue_wait[command_parents[e.command_id]]+=e.started_s-e.requested_s
        waves = {}
        group_loads = {}
        for op in operations:
            related = by_parent[op.op_id]
            foreground_reads = [c for c in related if c.operation == MediaOperation.READ and c.cause == "host"]
            group_id = "group:" + op.access_group_id if op.access_group_id else op.op_id
            counts = group_loads.setdefault(group_id, Counter())
            counts.update(c.address.plane_key for c in foreground_reads)
            eligible = engine.completed[op.op_id + ":eligible"]
            completed = engine.completed[self.done_ids[op.op_id]]
            wait = queue_wait[op.op_id]
            results.append(HBFMicroResult(op.op_id, "completed", op.timestamp, eligible, completed,
                completed - eligible, eligible - op.timestamp,
                op.size if op.operation == Operation.READ else 0,
                op.size if op.operation == Operation.WRITE else 0,
                sum(c.operation == MediaOperation.READ for c in related) * self.config.geometry.page_bytes,
                sum(c.operation == MediaOperation.PROGRAM for c in related) * self.config.geometry.page_bytes,
                wait))
        for group_id, counts in group_loads.items():
            ideal = math.ceil(sum(counts.values()) / self.config.geometry.plane_count)
            waves[group_id] = max(counts.values()) / ideal if ideal else None
        by_type = {}
        labels = {op.op_id: op.object_type for op in operations}
        for c in self.commands:
            if c.operation not in {MediaOperation.READ, MediaOperation.PROGRAM}:
                continue
            bucket=by_type.setdefault(labels[c.parent_op_id], {"physical_reads":0,"physical_programs":0,"gc_reads":0,"gc_programs":0})
            key=("gc_" if c.cause=="gc" else "physical_") + ("reads" if c.operation==MediaOperation.READ else "programs")
            bucket[key] += 1
        capabilities = {"plane_read_program_erase": "modeled" if self.config.timing.erase_s is not None else "erase_not_modeled",
            "per_plane_page_and_read_cache_buffers": "modeled",
            "physical_page_block_mapping": self.store.policy,
            "gc": "blocking_greedy_reference" if self.gc_enabled else "not_modeled",
            "wear": "erase_counts_only" if self.config.timing.erase_s is not None else "not_modeled",
            "peripheral_contention": "parameterized_research_assumption" if self.config.peripheral_lanes_per_scope else "not_modeled",
            "package_path": self.config.topology, "light_preprocessing": "not_modeled",
            "NAND_cache_program": "not_modeled", "background_GC": "not_modeled",
            "wear_leveling_ECC_read_retry_bad_blocks_thermal_retention": "not_modeled",
            "rmw_merge_compute": "not_modeled_copy_and_program_traffic_only",
            "cross_stack_GC_and_RMW_relocation": "not_modeled_same_stack_reference",
            "priority_scheduling": "not_modeled_FIFO_reference", "subpage_packing_read_coalescing": "not_modeled",
            "FlashAccel_full_policy": "not_modeled", "HBFlex_full_policy": "not_modeled",
            "HBM_array_cache_management": "owned_by_tokensimHBF_not_modeled_here",
            "observed_read_wave_amplification": "not_modeled_layout_wave_lower_bound_reported_separately"}
        config_dict = {"device": asdict(self.config), "mapping": self.store.policy,
                       "gc_enabled": self.gc_enabled, "reserve_pages": self.reserve_pages,
                       "max_physical_commands": self.max_physical_commands}
        digest = lambda x: hashlib.sha256(json.dumps(x,sort_keys=True,separators=(",", ":")).encode()).hexdigest()
        stats = engine.stats.result(gc_modeled=self.gc_enabled, erase_modeled=self.config.timing.erase_s is not None)
        stats.update(initial_programmed_pages=len(self.initial_pages), valid_pages=len(self.store.logical),
                     invalid_pages=sum(v is None for v in self.store.pages.values()),
                     free_pages=self.store.free_pages, capacity_pages=self.config.geometry.page_count,
                     makespan_s=engine.loop.now, path_bytes=dict(engine.path_bytes))
        return RunResult(results, stats, engine.resource_stats(),
                         engine.wear.snapshot() if self.config.timing.erase_s is not None else None,
                         waves, capabilities, digest(config_dict), digest([x.to_dict() for x in operations]),
                         [asdict(e) for e in engine.events], [asdict(c) for c in self.commands], by_type)
