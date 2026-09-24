import unittest

from TokenSim.block.block_manager import BlockManager
from TokenSim.llm.llm_request import Request


def manager(blocks=8):
    return BlockManager(16, blocks, 8, model="fixture", watermark=0, cache_policy="vllm")


class PreemptionContextCacheTest(unittest.TestCase):
    def test_generated_context_survives_for_the_same_request(self):
        pool = manager()
        req = Request(0, 32, 64, block_size=16, hash_ids=["a", "b"])
        pool.allocate(req)
        req.generation_idx = 17
        req._append_tokens(17)
        req.num_computed_tokens = 48
        pool.append_tokens(req, 0)
        pool.commit_computed_context(req, 48)
        pool.release_request_blocks(req)
        req.prepare_recompute()
        plan = pool.kv_cache_manager.plan_reuse(req)
        self.assertEqual(plan.hit_tokens, 48)
        pool.allocate(req, scheduled_tokens=1)
        # Recovery hits must not replace the original admission's prefix metric.
        self.assertEqual(req.cached_prefill_tokens, 0)

    def test_unknown_generated_tokens_are_not_shared_with_other_requests(self):
        pool = manager()
        req = Request(0, 32, 64, block_size=16, hash_ids=["a", "b"])
        pool.allocate(req)
        req.generation_idx = 17
        req._append_tokens(17)
        req.num_computed_tokens = 48
        pool.append_tokens(req, 0)
        pool.commit_computed_context(req, 48)
        other = Request(1, 49, 1, block_size=16, hash_ids=["a", "b"])
        self.assertEqual(pool.kv_cache_manager.plan_reuse(other).hit_tokens, 32)

    def test_tail_is_evicted_before_a_freed_prefix(self):
        pool = manager(6)
        self.assertEqual(pool.get_gpu_status(), (5, 1, 6))  # one null block
        seed = Request(0, 48, 1, block_size=16, hash_ids=["a", "b", "c"])
        pool.allocate(seed)
        seed.num_computed_tokens = 48
        pool.commit_computed_context(seed, 48)
        pool.release_request_blocks(seed)
        pressure = Request(1, 48, 1, block_size=16, hash_ids=["x", "y", "z"])
        pool.allocate(pressure)  # two unused blocks, then the cached tail
        probe = Request(2, 49, 1, block_size=16, hash_ids=["a", "b", "c"])
        self.assertEqual(pool.kv_cache_manager.plan_reuse(probe).hit_tokens, 32)

    def test_complete_prompt_hit_recomputes_the_last_block(self):
        pool = manager()
        seed = Request(0, 32, 1, block_size=16, hash_ids=["a", "b"])
        pool.allocate(seed)
        seed.num_computed_tokens = 32
        pool.commit_computed_context(seed, 32)
        probe = Request(1, 32, 1, block_size=16, hash_ids=["a", "b"])
        self.assertEqual(pool.kv_cache_manager.plan_reuse(probe).hit_tokens, 16)

    def test_eviction_of_one_duplicate_keeps_the_other_cached_copy(self):
        pool = manager()
        requests = [Request(i, 16, 1, block_size=16, hash_ids=["same"]) for i in range(2)]
        for req in requests:
            pool.allocate(req)
            req.num_computed_tokens = 16
            pool.commit_computed_context(req, 16)
        newer = pool.block_table.get_blocks(requests[1].id)[0]
        pool.kv_cache_manager.evict(newer)
        probe = Request(2, 17, 1, block_size=16, hash_ids=["same"])
        self.assertEqual(pool.kv_cache_manager.plan_reuse(probe).hit_tokens, 16)


if __name__ == "__main__":
    unittest.main()
