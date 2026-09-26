"""Explicit related-work-inspired references, not exact paper reproductions.

naive: object-local immediate writes. flashaccel_like: static plane stripes.
hbflex_like: online load hints, lifetime-cohort block packing and bounded
same-page write combining. No future routing, hidden replicas, or free HBM.
"""
from collections import Counter
from dataclasses import dataclass, replace
from .mapping import MappingStore, CapacityError
from .geometry import PageAddress
from .interfaces import Operation

POLICIES = ("naive", "flashaccel_like", "hbflex_like")

class PolicyMappingStore(MappingStore):
    def __init__(self, geometry, policy, read_s, program_s):
        super().__init__(geometry, "naive_object_local" if policy=="naive" else "plane_striped")
        self.policy = policy
        self.read_s, self.program_s = read_s, program_s
        self.plane_ready = Counter()
        self.occupied_by_plane = Counter()
        self.block_cohort = {}
        self.cohorts = {}
        self.now = 0.0

    def begin_operation(self, op):
        self.now = op.timestamp
        self.cohorts[op.logical_object_id] = op.metadata.get("lifetime_group", op.request_id)

    def note_access(self, address, write=False):
        plane=address.plane_key
        self.plane_ready[plane] = max(self.now,self.plane_ready[plane]) + (self.program_s if write else self.read_s)

    def allocate(self, key, exclude_blocks=(), allowed_stack=None):
        if self.policy=="naive":
            old=self.policy;self.policy="naive_object_local"
            try:
                address=super().allocate(key,exclude_blocks,allowed_stack)
                self.occupied_by_plane[address.plane_key]+=1
                return address
            finally:self.policy=old
        planes=self.geometry.planes()
        if self.policy=="flashaccel_like":
            start=self.cursor%len(planes);planes=planes[start:]+planes[:start]
        else:
            planes=sorted(planes,key=lambda x:(max(self.now,self.plane_ready[x]),self.occupied_by_plane[x],x))
        cohort=self.cohorts.get(key[0],"preloaded:"+key[0])
        for plane in planes:
            if allowed_stack is not None and plane[0]!=allowed_stack:continue
            blocks=range(self.geometry.blocks_per_plane)
            if self.policy=="hbflex_like":
                blocks=sorted(blocks,key=lambda b:(0 if self.block_cohort.get((*plane,b))==cohort else 1 if (*plane,b) not in self.block_cohort else 2,b))
            for block in blocks:
                block_key=(*plane,block)
                # Prefer matching lifetimes, then unused blocks. Never silently
                # abandon capacity: fall back to mixed packing only if needed.
                for page in range(self.geometry.pages_per_block):
                    addr=PageAddress(*plane,block,page)
                    if addr.block_address not in exclude_blocks and addr not in self.pages:
                        self.pages[addr]=key;self.cursor+=1
                        self.occupied_by_plane[plane]+=1
                        self.block_cohort.setdefault(block_key,cohort)
                        return addr
        raise CapacityError("no erased page in the permitted physical scope")

    def erase_metadata(self, block):
        n=sum(p.block_address==block for p in self.pages)
        super().erase_metadata(block)
        self.occupied_by_plane[(block.stack,block.die,block.plane)]-=n
        self.block_cohort.pop((block.stack,block.die,block.plane,block.block),None)

@dataclass(frozen=True)
class PolicyConfig:
    name: str
    write_buffer_bytes: int = 4096
    writeback_window_s: float = 0.0

    def __post_init__(self):
        if self.name not in POLICIES:raise ValueError("unknown reference policy")
        if self.write_buffer_bytes<0 or self.writeback_window_s<0:raise ValueError("invalid writeback budget")

def prepare_policy_trace(operations, config, page_bytes):
    """Bounded causal combining, flushed before any dependent/read operation.

    Combines only adjacent overlapping/contiguous writes within one physical
    page and a declared time window. Completion means durable flush, not early
    SRAM acknowledgement. All external ingress bytes are retained in metadata.
    """
    if config.name!="hbflex_like" or config.write_buffer_bytes<page_bytes:
        return list(operations), {}, {"combined_writes":0,"peak_dirty_buffer_bytes":0}
    out=[];aliases={};pending=[];combined=0;peak=0
    def flush():
        nonlocal combined,peak
        if not pending:return
        first,last=pending[0],pending[-1]
        lo=min(x.offset for x in pending);hi=max(x.offset+x.size for x in pending)
        deps=tuple(dict.fromkeys(aliases.get(d,d) for x in pending for d in x.depends_on))
        merged=replace(last,offset=lo,size=hi-lo,depends_on=deps,
                       metadata={**last.metadata,"host_ingress_bytes":sum(x.size for x in pending),"writeback_combined_ops":len(pending)})
        out.append(merged)
        for x in pending:aliases[x.op_id]=last.op_id
        combined+=len(pending)-1;peak=max(peak,page_bytes);pending.clear()
    for op in operations:
        eligible=(op.operation==Operation.WRITE and op.size<=page_bytes and
                  op.offset//page_bytes==(op.offset+op.size-1)//page_bytes)
        if pending:
            lo=min(x.offset for x in pending);hi=max(x.offset+x.size for x in pending)
            eligible=eligible and op.logical_object_id==pending[-1].logical_object_id and op.offset//page_bytes==lo//page_bytes and op.timestamp-pending[0].timestamp<=config.writeback_window_s and op.offset<=hi and op.offset+op.size>=lo and not any(d in {x.op_id for x in pending} for d in op.depends_on)
            if not eligible:flush()
        if eligible:pending.append(op)
        else:
            out.append(replace(op,depends_on=tuple(aliases.get(d,d) for d in op.depends_on)))
    flush()
    return out,aliases,{"combined_writes":combined,"peak_dirty_buffer_bytes":peak,
                       "writeback":"bounded_adjacent_page_combining_durable_completion"}
