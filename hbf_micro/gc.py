"""Greedy blocking GC reference, not HBFlex lifetime-aware reclamation."""
from dataclasses import dataclass
from collections import Counter

@dataclass(frozen=True)
class GCPlan:
    victim: object
    live_pages: tuple


def choose_victim(store):
    occupied = Counter(address.block_address for address in store.pages)
    candidates = []
    for block, count in occupied.items():
        if count != store.geometry.pages_per_block:
            continue
        live = tuple(store.live_pages(block))
        stack_capacity = store.geometry.page_count // store.geometry.stacks
        stack_used = sum(address.stack == block.stack for address in store.pages)
        if len(live) < count and len(live) <= stack_capacity - stack_used:
            candidates.append((len(live), block, live))
    if not candidates:
        return None
    _, block, live = min(candidates)
    return GCPlan(block, live)
