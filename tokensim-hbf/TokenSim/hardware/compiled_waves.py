"""Share immutable service plans, never cache contents or simulated state."""
from functools import lru_cache
from dataclasses import asdict
import json

@lru_cache(maxsize=16)
def _plans(profile_signature):
    return {}

def configure(memory):
    memory._compiled_wave_plans = _plans(json.dumps(asdict(memory.profile),sort_keys=True))
    bus=memory.fabric.primary_bus
    index=next(i for i,item in enumerate(memory.fabric._resource_list) if item is bus)
    memory._compiled_wave_geometry=(index,bus.bandwidth_bytes_per_s,bus.latency_s,
                                   bus.name,memory._resource_kind(bus.name))
