import unittest,json,sys
from pathlib import Path
from dataclasses import replace
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from TokenSim.hardware.context import HardwareContext
from TokenSim.config.cache_config import CacheConfig
from TokenSim.config.parallel_config import ParallelConfig
from TokenSim.latency import build_latency_backend
from hbf_micro.models import load_model
from hbf_micro.system_backend import FastHybridBackend,_floor_sum,_selected_sum
from types import SimpleNamespace

class HBFServiceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.hardware=HardwareContext.load()
    def test_prefix_off_pool_recycles_without_growing_with_total_requests(self):
        from TokenSim.block.block_pool import BlockPool
        from TokenSim.block.block import Device
        pool=BlockPool(Device.GPU,16,1000000);pool.prefer_recycled=True
        for _ in range(10000):
            block=pool.pop_free_block();pool.append_free_block(block)
        self.assertEqual(len(pool._materialized),1)
        self.assertEqual(pool.get_num_free_blocks(),1000000)
        legacy=BlockPool(Device.GPU,16,4)
        block=legacy.pop_free_block();legacy.append_free_block(block)
        self.assertEqual(legacy.pop_free_block().block_number,1)

    def test_aux_cache_and_explicit_conv_slots_match_native_geometry(self):
        model=self.hardware.model('phase2-qwen38_flash_next');dev=self.hardware.device('phase2_b200_hbf_direct')
        cache=CacheConfig(16,dev,model,ParallelConfig(tensor_parallel_size=8),prefix_cache_enabled=False)
        native=load_model(ROOT/'research/hbf_micro_v2/sources','qwen38_flash_next')
        self.assertEqual(cache.size_per_token,native.kv_bytes_per_token+native.index_bytes_per_token)
        self.assertEqual(cache.linear_state_bytes,native.state_bytes+native.conv_bytes)
    def test_qsa_prefix_sums_match_explicit_causal_counts(self):
        for n in [0,3,4,5,2047,2048,2051,4096]:
            self.assertEqual(_floor_sum(n),sum(i//4 for i in range(1,n+1)))
            self.assertEqual(_selected_sum(n),sum(min(i//4*4,2048)+i%4 for i in range(1,n+1)))
    def test_fast_group_cost_keeps_layer_barriers_and_no_page_replay(self):
        path=ROOT/'research/hbf_micro_v2/configs/qwen38_flash_next_hbf_direct.json'
        b=FastHybridBackend(path)
        r=SimpleNamespace(id=0,step_tokens=64,num_computed_tokens=0,generation_idx=0,context_len=64,needs_recompute=False)
        t=b.estimate_step_latency([r]);self.assertGreater(t,0)
        self.assertEqual(b.stats_dict()['table']['detailed_replay_calls'],0)
        self.assertGreater(b.last_step['chunkwise_prefill_flops'],0)
        self.assertEqual(b.last_step['decode_recurrence_flops'],0)
    def test_hybrid_state_residency_respects_finite_quota(self):
        b=FastHybridBackend(ROOT/'research/hbf_micro_v2/configs/kimi_k3_co_located_hbm_hbf.json')
        self.assertLess(b.geometry.state_bytes*256+b.geometry.conv_bytes*256,b.profile['hbm_state_budget_bytes'])
        b.profile['hbm_state_budget_bytes']=1
        r=SimpleNamespace(id=0,step_tokens=1,num_computed_tokens=64,generation_idx=1,context_len=65,needs_recompute=False)
        with self.assertRaises(ValueError):b.estimate_step_latency([r])
if __name__=='__main__':unittest.main()
