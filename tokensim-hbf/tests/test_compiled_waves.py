"""Whole-wave execution must retain ordered finite-cache and timing semantics."""
import os
from unittest.mock import patch
import test_cpu_kernels as base

class CompiledWaveEquivalence(base.NativeCPUEquivalence):
    def make(self,fast,arch='A3',model='qwen3.5-35b-a3b-fp8'):
        with patch.dict(os.environ,{'TOKENSIM_COMPILED_WAVES':str(int(fast)),'TOKENSIM_CPU_SERVICE_PACKETS':'0'}):
            return super().make(fast,arch,model)

    def test_cold_warm_wave_programs_preserve_all_resources(self):
        for arch in ['A1','A2','A3']:
            a=self.make(False,arch);b=self.make(True,arch);ca=cb=0.
            for m in [a,b]:
                for c in m.caches:c.shrink(24576)
            for phase in range(6):
                if phase%2==0:
                    for m in [a,b]:
                        for s,c in enumerate(m.caches):c.insert(('linear_state',phase,s),4096,dirty=True)
                units=[]
                for i in range(24):
                    wave=tuple((s,('weight',i%7,s),8192) for s in range((i%3)+1))
                    cls='expert_weights' if i%2 else 'weights'
                    consume=(1e-6*(i%3),cls,8192*len(wave)) if i%5 else None
                    units.append((wave,cls,consume))
                ca=a._run_wave_units(units,ca+.0001);cb=b._run_wave_units(units,cb+.0001)
                self.compare(ca,cb);self.compare(self.state(a),self.state(b))
                self.compare(a.fabric._counter_state(),b.fabric._counter_state())
                self.assertEqual(a.fabric.static_queue0_calls,b.fabric.static_queue0_calls)
                self.assertEqual(a.fabric.periodic_unit_count,b.fabric.periodic_unit_count)
            self.assertGreater(b._compiled_wave_hits,0)
            self.assertGreater(b.stats['dirty_writebacks'],0)

    def test_identical_runs_keep_counts_and_last_partial_budget(self):
        a=self.make(False,'A2');b=self.make(True,'A2')
        for m in [a,b]:
            for c in m.caches:c.shrink(8192)
        units=[]
        for i in range(100):
            wave=((0,('weights',i),8192),)
            budget=1e-5 if i<99 else 1e-5-1e-13
            units.append((wave,'weights',(budget,'weights',8192)))
        ca=a._run_wave_units(units,10.);cb=b._run_wave_units(units,10.)
        self.compare(ca,cb);self.compare(self.state(a),self.state(b))
        self.assertEqual(a.fabric.periodic_unit_count,b.fabric.periodic_unit_count)
        self.assertEqual(a.fabric.static_queue0_calls,b.fabric.static_queue0_calls)

    def test_resident_kv_and_miss_fallback(self):
        from TokenSim.config.layers import FULL
        from TokenSim.llm.llm_request import Request
        for arch in ['A1','A2','A3']:
            a=self.make(False,arch);b=self.make(True,arch)
            layer=a.model.layer_mixers.index(FULL);req=Request(7,4096,50,block_size=16)
            cursors=[m._touch_attention_kv(req,layer,0,4096,0.,.002)[0] for m in [a,b]]
            for step in range(12):
                for i,m in enumerate([a,b]):cursors[i]=m._touch_attention_kv(req,layer,4096+step,1,cursors[i],.0001)[0]
                self.compare(cursors[0],cursors[1]);self.compare(self.state(a),self.state(b))
            stack=(req.id+layer)%a.profile.stacks;key=('kv_cache',req.id,layer,1)
            for i,m in enumerate([a,b]):
                old=m.caches[stack].remove(key);cursors[i]=m._writeback(stack,[old],cursors[i])
                cursors[i]=m._touch_attention_kv(req,layer,4108,1,cursors[i],.0001)[0]
            self.compare(cursors[0],cursors[1]);self.compare(self.state(a),self.state(b))
            self.assertGreater(b._compiled_wave_hits,0)

    def test_shared_plans_do_not_share_mutable_cache_or_fabric(self):
        a=self.make(True,'A2');b=self.make(True,'A2')
        self.assertIs(a._compiled_wave_plans,b._compiled_wave_plans)
        before=self.state(b)
        units=[(((0,('weight',i),8192),),'weights',(1e-6,'weights',8192)) for i in range(8)]
        a._run_wave_units(units,0.)
        self.compare(before,self.state(b))
        self.assertIsNot(a.caches[0],b.caches[0]);self.assertIsNot(a.fabric,b.fabric)

    def test_deferred_rows_snapshot_and_reference_interleave(self):
        for arch in ['A1','A2','A3']:
            a=self.make(False,arch);b=self.make(True,arch);b._compiled_defer_rows=True
            ca=cb=0.
            for step in range(5):
                units=[(((i%2,('w',i%3),4096),),'weights',(1e-6,'weights',4096)) for i in range(20)]
                ca=a._run_wave_units(units,ca+.001);cb=b._run_wave_units(units,cb+.001)
                ca=a._consume_phase(ca,2e-6,'kv_cache',read_bytes=4096,write_bytes=2048)
                cb=b._consume_phase(cb,2e-6,'kv_cache',read_bytes=4096,write_bytes=2048)
                ca=a._transfer(0,'write',8192,ca,'linear_state')
                cb=b._transfer(0,'write',8192,cb,'linear_state')
                self.compare(ca,cb);self.compare(self.state(a),self.state(b))
            b._compiled_waves.flush(b,True)
            self.assertIsNone(b._compiled_frame)

    def test_kv_multiple_dirty_victims_remain_serial(self):
        for arch in ['A1','A2','A3']:
            a=self.make(False,arch);b=self.make(True,arch);ca=cb=0.
            for iteration in range(4):
                for m in [a,b]:
                    cache=m.caches[0]
                    for key in list(cache.entries):cache.remove(key)
                    cache.shrink(8192)
                    for j in range(3):cache.insert(('linear_state',iteration,j),2048,dirty=True)
                key=('kv_cache',iteration,0,0)
                ca=a._fetch(0,key,8192,ca)
                ca=a._consume_phase(ca,1e-6,'kv_cache',read_bytes=8192)
                units=[(((0,key,8192),),'kv_cache',(1e-6,'kv_cache',8192))]
                cb=b._run_wave_units(units,cb,count_weights=False,serial_writebacks=True)
                self.compare(ca,cb);self.compare(self.state(a),self.state(b))

    def test_fallback_flushes_prior_compiled_deltas_before_journaling(self):
        a=self.make(False,'A2');b=self.make(True,'A2');b._compiled_defer_rows=True
        for m in [a,b]:
            for c in m.caches:c.shrink(8192)
        units=[(((0,('w',i),8192),),'weights',(1e-6,'weights',8192)) for i in range(10)]
        ca=a._run_wave_units(units,0.);cb=b._run_wave_units(units,0.)
        for m in [a,b]:
            for c in m.caches:c.on_entry_change=lambda entry,added: None
        ca=a._run_wave_units(units,ca);cb=b._run_wave_units(units,cb)
        self.compare(ca,cb);self.compare(self.state(a),self.state(b))
        self.assertIsNone(b._compiled_frame)
