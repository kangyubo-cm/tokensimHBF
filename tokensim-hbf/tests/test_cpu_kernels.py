"""Exact CPU fast paths: LRU, dirty writeback, residency, time and byte conservation."""
import os,unittest,math
from pathlib import Path
from unittest.mock import patch
from TokenSim.hardware import HardwareContext,_cpu_kernels as native
from TokenSim.hardware.campaign_memory import MemorySystemProfile
from TokenSim.hardware.hybrid_moe_memory import HybridMoeMemorySystem
from TokenSim.config.layers import FULL
from TokenSim.llm.llm_request import Request
ROOT=Path(__file__).resolve().parents[1]

class NativeCPUEquivalence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.ctx=HardwareContext.load(ROOT/'data')
    def make(self,fast,arch='A3',model='qwen3.5-35b-a3b-fp8'):
        name={'A1':'a1_b200_hbm_cm7v_ssd_v1.json','A2':'a2_b200_hbf_sram_v1.json','A3':'a3_b200_h3_hbm_hbf_v1.json'}[arch]
        p=MemorySystemProfile.from_file(ROOT/'data/memory_systems/hbf_arch_v1'/name)
        with patch.dict(os.environ,{'TOKENSIM_CPU_LAYOUTS':str(int(fast)),'TOKENSIM_CPU_KERNELS':str(int(fast)),'TOKENSIM_STATIC_QUEUE0':'1','TOKENSIM_LAZY_FABRIC':'1','TOKENSIM_PERIODIC_UNITS':'1','TOKENSIM_EFFECT_CACHE_ENTRIES':'2048'}):
            m=HybridMoeMemorySystem(p,self.ctx.model(model),self.ctx.device(p.device_id),tensor_parallel_size=2,tp_rank=0)
        m._step_phase='decode';m._reset_step_resources();return m
    def compare(self,a,b,path=''):
        if isinstance(a,dict):
            self.assertEqual(a.keys(),b.keys(),path)
            for k in a:
                if k not in {'resource_wave_template_hits','resource_wave_template_misses','resource_wave_busy_fallbacks'}:self.compare(a[k],b[k],path+'.'+str(k))
        elif isinstance(a,(list,tuple)):
            self.assertEqual(len(a),len(b),path)
            for i,(x,y) in enumerate(zip(a,b)):self.compare(x,y,path+str(i))
        elif isinstance(a,float) or isinstance(b,float):self.assertTrue(math.isclose(a,b,rel_tol=1e-9,abs_tol=1e-12),(path,a,b))
        else:self.assertEqual(a,b,path)
    def state(self,m):
        return {'stats':m.snapshot(),'resources':m._step_resources,'lru':[[(k,e.bytes,e.dirty) for k,e in c.entries.items()] for c in m.caches],'cache_counts':[(c.hits,c.misses,c.dirty_evictions,c.occupancy_bytes,c.peak_bytes) for c in m.caches],'kv':m.kv_valid_tokens,'kv_registry':dict(m.kv_keys_by_request)}
    def test_static_expert_order_and_bytes(self):
        for model in ['qwen3.5-35b-a3b-fp8','kimi-linear-48b-a3b-bf16']:
            a=self.make(False,model=model);b=self.make(True,model=model)
            layer=next(iter(a.expert_layer_ordinals))
            for active in [[],[0],[3,1,17,8,0,3],list(range(a.model.moe.num_experts))]:
                old=list(a._expert_waves(layer,active));total,waves=native.expert_waves(b._expert_cpu_layout[layer],active,b.profile.stacks)
                self.assertEqual(old,[x[0] for x in waves]);self.assertEqual(total,sum(t[2] for w in old for t in w))
    def test_bulk_cache_keeps_lru_and_dirty_writeback(self):
        for arch in ['A1','A2','A3']:
            a=self.make(False,arch);b=self.make(True,arch)
            for m in [a,b]:
                for c in m.caches:c.shrink(16384);c.insert(('linear_state',9,0),4096,dirty=True)
            units=[]
            for i in range(14):
                wave=tuple((s,('test_weight',i%5,s),8192) for s in range(a.profile.stacks))
                units.append((wave,'expert_weights',(1e-6,'expert_weights',8192*a.profile.stacks)))
            ta=a._run_wave_units(units,0.0);tb=b._run_wave_units(units,0.0)
            self.compare(ta,tb);self.compare(self.state(a),self.state(b));self.assertGreater(b._cpu_cache_batches,0);self.assertGreater(b.stats['dirty_writebacks'],0)
    def test_resident_kv_and_miss_fallback(self):
        for arch in ['A1','A2','A3']:
            a=self.make(False,arch);b=self.make(True,arch);layer=a.model.layer_mixers.index(FULL);req=Request(7,4096,50,block_size=16);cursors=[]
            for m in [a,b]:cursors.append(m._touch_attention_kv(req,layer,0,4096,0.0,.002)[0])
            for step in range(12):
                for i,m in enumerate([a,b]):cursors[i]=m._touch_attention_kv(req,layer,4096+step,1,cursors[i],.0001)[0]
                self.compare(cursors[0],cursors[1])
            self.assertGreater(b._cpu_kv_batches,0);self.compare(self.state(a),self.state(b))
            prior=b._cpu_kv_batches;stack=(req.id+layer)%a.profile.stacks;key=('kv_cache',req.id,layer,1)
            for i,m in enumerate([a,b]):
                old=m.caches[stack].remove(key)
                cursors[i]=m._writeback(stack,[old],cursors[i])
            for i,m in enumerate([a,b]):cursors[i]=m._touch_attention_kv(req,layer,4108,1,cursors[i],.0001)[0]
            self.assertEqual(prior,b._cpu_kv_batches);self.compare(cursors[0],cursors[1]);self.compare(self.state(a),self.state(b))
    def test_primary_compiled_service_preserves_absolute_time_and_counters(self):
        a=self.make(False);b=self.make(True);ca=cb=0.0
        for i in range(200):
            read=[0,4096,8192,65536][i%4];write=2048 if i%3==0 else 0;budget=(i%5)*1e-7
            ca=a._consume_phase(ca+1e-8,budget,'kv_cache',read_bytes=read,write_bytes=write)
            cb=b._consume_phase(cb+1e-8,budget,'kv_cache',read_bytes=read,write_bytes=write)
            self.compare(ca,cb)
        self.compare(self.state(a),self.state(b))
    def test_primary_effect_cache_is_bounded(self):
        m=self.make(False);m.fabric._effect_limit=3;cursor=0.
        for i in range(20):
            r=m.fabric.primary_access(cursor,read_bytes=(i+1)*4096);cursor=max(x.end_s for x in r)
            self.assertLessEqual(len(m.fabric._effects),3)
    def test_native_miss_does_not_mutate_lru_or_counts(self):
        m=self.make(True);layer=m.model.layer_mixers.index(FULL);before=self.state(m)
        result=native.resident_kv_reads(m,4,layer,0,2048,m.kv_tile_tokens,float(m.kv_bytes_per_token_layer),0.,.1,float(2049*m.kv_bytes_per_token_layer))
        self.assertIsNone(result);self.compare(before,self.state(m))
    def test_native_routing_is_bit_identical_including_collisions(self):
        import numpy as np
        from TokenSim.moe.routing import _uniform_topk_picks
        rng=np.random.default_rng(42)
        for shape in [(0,5),(3,7),(257,4)]:
            base=rng.integers(0,2**64-1,size=shape,dtype=np.uint64)
            for experts,top in [(7,6),(16,8),(256,8),(64,1)]:
                out=np.empty((*shape,top),dtype=np.int64);native.uniform_topk(base,experts,top,out)
                expected=np.stack(_uniform_topk_picks(base,experts,top),axis=-1).astype(np.int64)
                np.testing.assert_array_equal(out,expected)
    def test_embedding_seed_cache_keeps_prompt_and_decode_identity(self):
        a=self.make(False);b=self.make(True);req=Request(17,80,96,block_size=16)
        req.hash_ids=[1,4,9,16,25];req.output_hash_ids=[1,4,9,16,25,36]
        for position in range(176):self.assertEqual(a._synthetic_embedding_row(req,position),b._synthetic_embedding_row(req,position))
if __name__=='__main__':unittest.main()
