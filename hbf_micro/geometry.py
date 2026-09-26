"""Explicit hierarchy. Cell/wordline layers are not dies or HBF stacks."""
from dataclasses import dataclass

@dataclass(frozen=True, order=True)
class BlockAddress:
    stack: int
    die: int
    plane: int
    block: int

@dataclass(frozen=True, order=True)
class PageAddress:
    stack: int
    die: int
    plane: int
    block: int
    page: int

    @property
    def block_address(self):
        return BlockAddress(self.stack, self.die, self.plane, self.block)

    @property
    def plane_key(self):
        return self.stack, self.die, self.plane

@dataclass(frozen=True)
class Geometry:
    stacks: int
    dies_per_stack: int
    planes_per_die: int
    blocks_per_plane: int
    pages_per_block: int
    page_bytes: int

    def __post_init__(self):
        if any(type(v) is not int or v <= 0 for v in self.__dict__.values()):
            raise ValueError("all geometry dimensions must be positive integers")

    @property
    def plane_count(self):
        return self.stacks * self.dies_per_stack * self.planes_per_die

    @property
    def block_count(self):
        return self.plane_count * self.blocks_per_plane

    @property
    def page_count(self):
        return self.block_count * self.pages_per_block

    @property
    def capacity_bytes(self):
        return self.page_count * self.page_bytes

    def planes(self):
        return [(s, d, p) for s in range(self.stacks)
                for d in range(self.dies_per_stack) for p in range(self.planes_per_die)]

    def validate(self, address):
        if not isinstance(address, (PageAddress, BlockAddress)):
            raise TypeError("physical address has wrong type")
        bounds = (self.stacks, self.dies_per_stack, self.planes_per_die, self.blocks_per_plane)
        values = (address.stack, address.die, address.plane, address.block)
        if isinstance(address, PageAddress):
            values += (address.page,)
            bounds += (self.pages_per_block,)
        if any(type(x) is not int or not 0 <= x < n for x, n in zip(values, bounds)):
            raise ValueError("physical address outside device geometry")
        return address

    def pages_in(self, block):
        if type(block) is not BlockAddress:
            raise TypeError("erase addresses must have block granularity")
        self.validate(block)
        return [PageAddress(block.stack, block.die, block.plane, block.block, p)
                for p in range(self.pages_per_block)]
