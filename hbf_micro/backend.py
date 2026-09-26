"""Future system-layer contract; no calibrated table/backend is claimed in v0.1."""
from dataclasses import dataclass
from typing import Protocol
from .interfaces import MemoryOp, HBFMicroResult

@dataclass(frozen=True)
class ServiceFeatures:
    geometry_profile: str
    layout_id: str
    path_boundary: str
    plane_load_pages: tuple[int,...]
    read_write_mix_window: tuple[int,int]
    queued_pages: int
    buffer_occupancy_bytes: int
    free_page_fraction: float
    gc_active: bool
    warm_state_id: str

class HBFServiceModel(Protocol):
    def estimate(self, operation: MemoryOp, features: ServiceFeatures) -> HBFMicroResult:
        """Refuse out-of-domain inputs or use separately bounded detailed replay.

        tokensimHBF owns GPU compute, its memory placement, and overlap. A
        backend response must replace, not add to, the corresponding old HBF
        service component. No fitting/calibration is implemented in this module.
        """
        ...
