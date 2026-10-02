"""Versioned logical interface: the producer never chooses a physical plane."""
from dataclasses import dataclass, field, asdict
from enum import Enum
import math
from typing import Any

SCHEMA_VERSION = "hbf-memory-op/0.1"

class Operation(str, Enum):
    READ = "read"
    WRITE = "write"
    DISCARD = "discard"
    FENCE = "fence"

@dataclass(frozen=True)
class MemoryOp:
    timestamp: float                 # seconds, lower bound on eligibility
    request_id: str
    phase: str                      # prefill/decode/handoff/initialization
    layer_id: int
    layer_type: str
    object_type: str                 # recurrent_state != kv_cache != weights
    operation: Operation
    logical_object_id: str
    offset: int                     # stored-byte offset within this object
    size: int                       # logical stored bytes, not padded NAND bytes
    precision: str
    priority: int
    op_id: str
    depends_on: tuple[str, ...] = ()
    object_version: int | None = None
    token_boundary: int | None = None
    access_group_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self):
        object.__setattr__(self, "operation", Operation(self.operation))
        object.__setattr__(self, "depends_on", tuple(self.depends_on))
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError("unsupported MemoryOp schema")
        if not math.isfinite(self.timestamp) or self.timestamp < 0:
            raise ValueError("timestamp must be finite nonnegative seconds")
        if any(type(v) is not int or v < 0 for v in (self.offset, self.size)):
            raise ValueError("offset and size must be nonnegative integer bytes")
        if type(self.layer_id) is not int or type(self.priority) is not int:
            raise ValueError("layer_id and priority must be integers")
        if not self.op_id or not self.logical_object_id or not self.precision:
            raise ValueError("operation, logical object and precision need identities")
        if self.operation in {Operation.READ, Operation.WRITE} and self.size == 0:
            raise ValueError("data operations need nonzero bytes")
        if self.operation == Operation.FENCE and self.size != 0:
            raise ValueError("fence has no payload")
        if any(v is not None and (type(v) is not int or v < 0)
               for v in (self.object_version, self.token_boundary)):
            raise ValueError("versions/boundaries must be nonnegative integers")
        if any(k.startswith("physical_") or k in {"plane", "die", "stack"}
               for k in self.metadata):
            raise ValueError("physical mapping belongs to hbf_micro, not MemoryOp")

    def to_dict(self):
        value = asdict(self)
        value["operation"] = self.operation.value
        return value

@dataclass(frozen=True)
class HBFMicroResult:
    op_id: str
    status: str
    issued_at_s: float
    eligible_at_s: float | None
    completed_at_s: float | None
    response_time_s: float | None     # completion - eligible; backend-facing
    dependency_wait_s: float | None
    logical_read_bytes: int
    logical_write_bytes: int
    physical_read_bytes: int
    physical_program_bytes: int
    cumulative_queue_wait_s: float   # NOT additive to response or critical-path stall
    exposed_gpu_stall_s: float | None = None
    not_modeled: tuple[str, ...] = ("gpu_compute_overlap",)
    schema_version: str = "hbf-micro-result/0.1"

@dataclass(frozen=True)
class StateRef:
    object_id: str
    version: int
    token_boundary: int
    size_bytes: int
    precision: str
    producer_op: str
    role: str
    layout_id: str

@dataclass(frozen=True)
class HandoffBundle:
    request_id: str
    token_boundary: int
    objects: tuple[StateRef, ...]
    required_roles: tuple[str, ...]
    required_object_ids: tuple[str, ...] = ()

    def validate(self):
        if len({x.object_id for x in self.objects}) != len(self.objects):
            raise ValueError("handoff repeats an object")
        if any(x.token_boundary != self.token_boundary for x in self.objects):
            raise ValueError("handoff state/cache token boundaries disagree")
        if not set(self.required_object_ids) <= {x.object_id for x in self.objects}:
            raise ValueError("handoff is missing a required layer/shard object")
        if not set(self.required_roles) <= {x.role for x in self.objects}:
            raise ValueError("handoff is missing required state/cache groups")
        if any(x.size_bytes <= 0 or not x.layout_id or not x.precision for x in self.objects):
            raise ValueError("handoff must bind bytes, precision and logical layout")
        return self
