"""Simple logical-object placement, separate from model semantics and media timing."""
import hashlib
from .geometry import PageAddress

class CapacityError(RuntimeError):
    pass

class MappingStore:
    def __init__(self, geometry, policy="naive_object_local"):
        if policy not in {"naive_object_local", "plane_striped"}:
            raise NotImplementedError("FlashAccel/HBFlex full runtime policies are not_modeled")
        self.geometry, self.policy = geometry, policy
        self.pages = {}              # occupied physical page -> logical key or invalid(None)
        self.logical = {}
        self.valid_spans = {}
        self.versions = {}
        self.immutable = set()
        self.cursor = 0

    @property
    def free_pages(self):
        return self.geometry.page_count - len(self.pages)

    def allocate(self, key, exclude_blocks=(), allowed_stack=None):
        planes = self.geometry.planes()
        if self.policy == "naive_object_local":
            start = int.from_bytes(hashlib.sha256(key[0].encode()).digest()[:8], "big") % len(planes)
        else:
            start = self.cursor % len(planes)
        for offset in range(len(planes)):
            plane = planes[(start + offset) % len(planes)]
            if allowed_stack is not None and plane[0] != allowed_stack:
                continue
            for block in range(self.geometry.blocks_per_plane):
                for page in range(self.geometry.pages_per_block):
                    address = PageAddress(*plane, block, page)
                    if address.block_address not in exclude_blocks and address not in self.pages:
                        self.pages[address] = key
                        self.cursor += 1
                        return address
        raise CapacityError("no eligible erased page; no implicit free capacity")

    def bind(self, key, address):
        old = self.logical.get(key)
        if old is not None:
            self.pages[old] = None   # invalid cells remain programmed until erase
        self.pages[address] = key
        self.logical[key] = address

    def add_span(self, key, start, end):
        spans = sorted([*self.valid_spans.get(key, ()), (start, end)])
        merged = []
        for lo, hi in spans:
            if merged and lo <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(hi, merged[-1][1]))
            else: merged.append((lo, hi))
        self.valid_spans[key] = merged

    def require_span(self, key, start, end):
        if key not in self.logical or not any(lo <= start and hi >= end for lo, hi in self.valid_spans.get(key, ())):
            raise ValueError("read of an uninitialized logical byte range")

    def discard(self, key):
        address = self.logical.pop(key, None)
        if address is not None:
            self.pages[address] = None
            self.valid_spans.pop(key, None)

    def live_pages(self, block):
        return [(key, address) for address, key in self.pages.items()
                if address.block_address == block and key is not None and self.logical.get(key) == address]

    def erase_metadata(self, block):
        if self.live_pages(block):
            raise ValueError("cannot reclaim a block containing unmigrated live data")
        for page in self.geometry.pages_in(block): self.pages.pop(page, None)

    def preload(self, object_id, size, version=0):
        if size <= 0: raise ValueError("preloaded object must contain bytes")
        page_bytes = self.geometry.page_bytes
        for index in range((size + page_bytes - 1) // page_bytes):
            key = (object_id, index)
            address = self.allocate(key)
            self.bind(key, address)
            self.add_span(key, 0, min(page_bytes, size - index * page_bytes))
        self.versions[object_id] = version
