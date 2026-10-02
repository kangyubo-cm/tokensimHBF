from TokenSim.llm.llm_request import Request
from TokenSim.block.block import Device, PhysicalTokenBlock
from TokenSim.block.block_pool import BlockPool
from TokenSim.block.block_table import BlockTable
from TokenSim.block.kv_cache_manager import KVCacheManager, PrefixReusePlan
from TokenSim.errors import OutOfBlocksError, SimulationStateError
from typing import Callable, Tuple


class BlockAllocator:
    """Manages free physical token blocks for a device.

    The allocator maintains a list of free blocks and allocates a block when
    requested. When a block is freed, its reference count is decremented. If
    the reference count becomes zero, the block is added back to the free list.
    """

    def __init__(
        self,
        device: Device,
        block_size: int,
        num_blocks: int,
        kv_cache_manager: KVCacheManager | None = None,
    ) -> None:
        self.device = device
        self.block_size: int = block_size
        self.num_blocks: int = int(num_blocks)
        self.kv_cache_manager = kv_cache_manager
        self.pool = BlockPool(device, block_size, num_blocks)
        self.free_blocks = self.pool.free_blocks

    def allocate(self) -> PhysicalTokenBlock:
        if not self.get_num_free_blocks():
            raise OutOfBlocksError(
                f"out of {self.device.name} memory; no free blocks are available"
            )
        block = self.pool.pop_free_block()
        if block.cached:
            if self.kv_cache_manager is None:
                block.clear_cache_metadata()
            else:
                self.kv_cache_manager.evict(block)
        if block.ref_count != 0:
            raise SimulationStateError(
                f"{self.device.name} block {block.block_number} is free but "
                + f"has ref_count {block.ref_count}"
            )
        block.ref_count += 1
        return block

    def acquire(self, block: PhysicalTokenBlock) -> None:
        self.pool.validate_owned(block)
        if block.ref_count == 0:
            self.pool.remove_from_free_queue(block)
        block.ref_count += 1
        if self.kv_cache_manager is not None:
            self.kv_cache_manager.touch(block)

    def free(self, block: PhysicalTokenBlock | None = None) -> None:
        if block is None:
            raise SimulationStateError(
                "BlockAllocator.free() requires a physical block"
            )
        self.pool.validate_owned(block)
        if block.ref_count <= 0:
            raise SimulationStateError(
                f"block {block.block_number} ref_count is already {block.ref_count}"
            )
        if self.kv_cache_manager is not None:
            self.kv_cache_manager.release_block(block, self.free_blocks)
        else:
            block.ref_count -= 1
            if block.ref_count == 0:
                block.clear_cache_metadata()
                self.pool.append_free_block(block)

    def get_num_free_blocks(self) -> int:
        return self.pool.get_num_free_blocks()

    def get_num_allocated_blocks(self) -> int:
        return self.num_blocks - self.get_num_free_blocks()

    def set_num_free_blocks(self, block_num):
        self.pool.set_num_free_blocks(block_num)
        self.free_blocks = self.pool.free_blocks

    def get_status(self) -> Tuple[int, int, int]:
        return (
            self.get_num_free_blocks(),
            self.get_num_allocated_blocks(),
            self.num_blocks,
        )


class BlockManager:
    def __init__(
        self,
        block_size: int,
        num_gpu_blocks: int,
        num_cpu_blocks: int,
        model: str = "unknown",
        watermark: float = 0.01,
        request_state_blocks: Callable[[Request], int] | None = None,
        prefix_caching: bool = True,
        cache_policy: str = "legacy",
        zero_token_kv: bool = False,
    ):
        self.block_size = block_size
        self.num_total_gpu_blocks = num_gpu_blocks
        self.num_total_cpu_blocks = num_cpu_blocks
        self.zero_token_kv = bool(zero_token_kv)
        if self.zero_token_kv and prefix_caching:
            raise SimulationStateError("zero-KV requests cannot use KV-block prefix caching")

        self.block_table = BlockTable()
        if cache_policy not in {"legacy", "vllm"}:
            raise SimulationStateError("cache_policy must be legacy or vllm")
        self.cache_policy = cache_policy
        self.kv_cache_manager = KVCacheManager(
            block_size=block_size, model=model, enabled=prefix_caching,
            cache_computed_context=cache_policy == "vllm",
        )
        # Fixed per-request state (linear-attention state, sliding-window KV)
        # charged against the same GPU pool as KV blocks. Tracked as a count,
        # not as block objects: a request may need thousands of block units.
        self._request_state_blocks = request_state_blocks
        self._state_blocks: dict[int, int] = {}
        self._state_blocks_total = 0

        self.watermark_blocks = int(watermark * num_gpu_blocks)
        self.gpu_allocator = BlockAllocator(
            Device.GPU,
            block_size,
            num_gpu_blocks,
            kv_cache_manager=self.kv_cache_manager,
        )
        self.cpu_allocator = BlockAllocator(Device.CPU, block_size, num_cpu_blocks)
        self._reserved_gpu_blocks: list[PhysicalTokenBlock] = []
        self.permanent_reserved_blocks = 1 if cache_policy == "vllm" else 0
        if self.permanent_reserved_blocks:
            self.reserve_gpu_blocks(self.permanent_reserved_blocks)

    def _state_blocks_for(self, req: Request) -> int:
        if self._request_state_blocks is None or req.id in self._state_blocks:
            return 0
        return int(self._request_state_blocks(req))

    def _free_gpu_blocks(self) -> int:
        return self.gpu_allocator.get_num_free_blocks() - self._state_blocks_total

    def _initial_block_count(
        self, req: Request, plan: PrefixReusePlan, scheduled_tokens: int | None
    ) -> int:
        if self.zero_token_kv:
            return 0
        if scheduled_tokens is None:
            return plan.total_logical_blocks
        # vLLM allocates prompt KV only for the tokens in this scheduler step.
        # Prefix hits are acquired separately and already occupy their blocks.
        target_tokens = min(req.context_len, plan.hit_tokens + scheduled_tokens)
        return max(
            plan.hit_block_count,
            min(plan.total_logical_blocks, (target_tokens + self.block_size - 1) // self.block_size),
        )

    def can_allocate(self, req: Request, scheduled_tokens: int | None = None) -> bool:
        plan = self.kv_cache_manager.plan_reuse(req)
        num_required_blocks = (
            self._initial_block_count(req, plan, scheduled_tokens)
            - plan.hit_block_count
            + self._state_blocks_for(req)
        )
        num_free_gpu_blocks = self._free_gpu_blocks()
        # Zero-ref hits sit in the free queue until acquired, so they must not
        # be counted as capacity available for miss/private allocations.
        num_free_gpu_blocks -= plan.zero_ref_hit_blocks
        return num_free_gpu_blocks - num_required_blocks >= self.watermark_blocks

    def allocate(self, req: Request, scheduled_tokens: int | None = None):
        # The legacy mode reserves the whole prompt; scheduled mode reserves
        # only this step's KV, then grows the allocation as context is computed.
        plan = self.kv_cache_manager.plan_reuse(req)
        self.kv_cache_manager.apply_plan(req, plan)

        blocks = list(plan.hit_blocks)
        for block in plan.hit_blocks:
            self.gpu_allocator.acquire(block)

        initial_blocks = self._initial_block_count(req, plan, scheduled_tokens)
        for _ in range(initial_blocks - plan.hit_block_count):
            block = self.gpu_allocator.allocate()
            blocks.append(block)
        self.block_table.add_blocks(req.id, blocks)
        self._sync_request_blocks(req, blocks)
        self._mark_input_blocks_pending(req, blocks, plan)
        state = self._state_blocks_for(req)
        if state:
            self._state_blocks[req.id] = state
            self._state_blocks_total += state

    def get_gpu_status(self) -> Tuple[int, int, int]:
        free, used, total = self.gpu_allocator.get_status()
        return free - self._state_blocks_total, used + self._state_blocks_total, total

    def unique_resident_kv_blocks(self) -> int:
        """Physical full-KV blocks, counting shared prefix copies only once.

        Fixed request state reservations and the permanent null block are
        separate from these actual KV objects. Zero-ref cached blocks still
        contain a reusable prefix until the allocator evicts them.
        """
        identities = {
            block.block_number
            for blocks in self.block_table._request_blocks.values()
            for block in blocks if block.device == Device.GPU
        }
        cache = self.kv_cache_manager
        if cache.cache_computed_context:
            copies = (block for group in cache._cache_copies.values()
                      for block in group.values())
        else:
            copies = cache._cache.values()
        identities.update(block.block_number for block in copies
                          if block.cached and block.device == Device.GPU)
        return len(identities)

    def get_num_blocks(self, req: Request) -> int:
        return self._num_blocks(req)

    def _num_blocks(self, req: Request) -> int:
        return self.block_table.get_num_blocks(req.id) or req.num_physical_token_blocks

    def free(self, req: Request):
        self.commit_finished_cache(req)
        self.release_request_blocks(req)

    def commit_finished_cache(self, req: Request) -> None:
        if self.cache_policy == "vllm":
            self.commit_computed_context(req, req.num_computed_tokens)
            return
        self._commit_input_cache(req)
        self.kv_cache_manager.register_output_blocks(
            req,
            self.block_table.get_blocks(req.id),
        )

    def release_request_blocks(self, req: Request) -> None:
        blocks = self.block_table.pop_blocks(req.id) or list(req._physical_token_blocks)
        for block in reversed(blocks) if self.cache_policy == "vllm" else blocks:
            self._free_block(block)
        req._physical_token_blocks.clear()
        self.kv_cache_manager.forget_request(req.id)
        self._state_blocks_total -= self._state_blocks.pop(req.id, 0)

    def _new_blocks_for_tokens(self, req: Request, scheduled_tokens: int) -> int:
        if self.zero_token_kv:
            return 0
        target_tokens = min(req.context_len, req.num_computed_tokens + scheduled_tokens)
        target_blocks = (target_tokens + self.block_size - 1) // self.block_size
        return max(0, target_blocks - self.block_table.get_num_blocks(req.id))

    def can_append_tokens(self, req: Request, scheduled_tokens: int) -> bool:
        return self._free_gpu_blocks() >= self._new_blocks_for_tokens(req, scheduled_tokens)

    def append_tokens(self, req: Request, scheduled_tokens: int) -> None:
        for _ in range(self._new_blocks_for_tokens(req, scheduled_tokens)):
            block = self.gpu_allocator.allocate()
            self.block_table.add_block(req.id, block)
            req._append_physical_block(block)

    def can_append_slot(self, req: Request, reserved_blocks: int = 0) -> bool:
        if self.zero_token_kv:
            return self._free_gpu_blocks() >= reserved_blocks
        required_blocks = int(
            self.block_table.get_num_blocks(req.id) < req.num_logical_token_blocks
        )
        num_free_gpu_blocks = self._free_gpu_blocks()
        return num_free_gpu_blocks >= required_blocks + reserved_blocks

    def append_slot(self, req: Request):
        """Allocate a physical slot for a new token."""
        if self.zero_token_kv:
            return
        if self.block_table.get_num_blocks(req.id) < req.num_logical_token_blocks:
            # The request has a new logical block, which
            # happens in Scheduler.update_output_tokens().
            # Allocate a new physical block.
            block = self.gpu_allocator.allocate()
            self.block_table.add_block(req.id, block)
            req._append_physical_block(block)

    def get_request_block_counts(self, requests: list[Request]) -> dict[int, int]:
        return {req.id: self._num_blocks(req) for req in requests}

    def reserve_gpu_blocks(self, num_blocks: int):
        if num_blocks > self._free_gpu_blocks():
            raise OutOfBlocksError("not enough free GPU blocks to reserve")
        allocated: list[PhysicalTokenBlock] = []
        for _ in range(num_blocks):
            try:
                block = self.gpu_allocator.allocate()
            except Exception:
                for block in allocated:
                    self.gpu_allocator.free(block)
                raise
            allocated.append(block)
        self._reserved_gpu_blocks.extend(allocated)

    def release_reserved_blocks(self, num_blocks: int | None = None):
        if num_blocks is None:
            num_blocks = len(self._reserved_gpu_blocks)
        if num_blocks < 0:
            raise SimulationStateError(
                f"cannot release a negative block count: {num_blocks}"
            )
        if num_blocks > len(self._reserved_gpu_blocks):
            raise SimulationStateError(
                f"cannot release {num_blocks} reserved GPU blocks; "
                + f"only {len(self._reserved_gpu_blocks)} are reserved"
            )
        for _ in range(num_blocks):
            self.gpu_allocator.free(self._reserved_gpu_blocks.pop(0))

    def _free_block(self, block: PhysicalTokenBlock) -> None:
        if block.device == Device.GPU:
            self.gpu_allocator.free(block)
        elif block.device == Device.CPU:
            self.cpu_allocator.free(block)
        else:
            raise SimulationStateError(f"unknown block device {block.device}")

    @staticmethod
    def _validate_blocks_device(
        req: Request,
        blocks: list[PhysicalTokenBlock],
        expected_device: Device,
        operation: str,
    ) -> None:
        for block in blocks:
            if block.device != expected_device:
                raise SimulationStateError(
                    f"request {req.id} has {block.device.name} block {block} "
                    + f"during {operation}; expected {expected_device.name}"
                )

    @staticmethod
    def _sync_request_blocks(req: Request, blocks: list[PhysicalTokenBlock]) -> None:
        req._physical_token_blocks.clear()
        for block in blocks:
            req._append_physical_block(block)

    def _mark_input_blocks_pending(
        self,
        req: Request,
        blocks: list[PhysicalTokenBlock],
        plan: PrefixReusePlan,
    ) -> None:
        if not plan.input_keys:
            req.input_cache_keys = []
            return
        req.input_cache_keys = list(plan.input_keys)
        for index, key in enumerate(plan.input_keys):
            if index < plan.hit_block_count or index >= len(blocks):
                continue
            block = blocks[index]
            block.block_hash = key
            block.is_full = True
            block.cached = False

    def commit_input_cache(self, req: Request, computed_tokens: int | None = None) -> None:
        self._commit_input_cache(req, computed_tokens)

    def commit_computed_context(self, req: Request, computed_tokens: int) -> None:
        if computed_tokens // self.block_size <= req.context_cache_committed_blocks:
            return
        self.kv_cache_manager.register_computed_context(
            req, self.block_table.get_blocks(req.id), computed_tokens,
        )

    def _commit_input_cache(self, req: Request, computed_tokens: int | None = None) -> None:
        if req.input_cache_committed:
            return
        blocks = self.block_table.get_blocks(req.id)
        input_keys = getattr(req, "input_cache_keys", [])
        target = min(len(input_keys), len(blocks))
        if computed_tokens is not None:
            target = min(target, computed_tokens // self.block_size)
        start = 0 if computed_tokens is None else req.input_cache_committed_blocks
        if target > start:
            self.kv_cache_manager.register_blocks(blocks[start:target], input_keys[start:target])
            req.input_cache_committed_blocks = target
        req.input_cache_committed = target == len(input_keys)
