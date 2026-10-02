"""Exact CPU packet replay must preserve scientific state and finite resources."""
import os
from unittest.mock import patch
import test_cpu_kernels as base

class ServicePacketEquivalence(base.NativeCPUEquivalence):
    def pair(self, arch):
        with patch.dict(os.environ, {"TOKENSIM_CPU_SERVICE_PACKETS": "0"}):
            a = self.make(True, arch)
        with patch.dict(os.environ, {"TOKENSIM_CPU_SERVICE_PACKETS": "1"}):
            b = self.make(True, arch)
        return a, b

    def test_transfer_packets_keep_time_bytes_planes_and_direction(self):
        for arch in ["A1", "A2", "A3"]:
            a,b=self.pair(arch);ca=cb=0.
            for i in range(48):
                direction="read" if i%4 else "write"
                amount=[4096,8192,32768][i%3]
                ca=a._transfer(i%2,direction,amount,ca+1e-6,"kv_cache")
                cb=b._transfer(i%2,direction,amount,cb+1e-6,"kv_cache")
                self.compare(ca,cb)
            self.assertGreater(b._service_packets.hits,0)
            self.compare(self.state(a),self.state(b))
            self.compare(a.fabric._counter_state(),b.fabric._counter_state())
            self.assertEqual(a.fabric.static_queue0_calls,b.fabric.static_queue0_calls)

    def test_wave_packets_preserve_dirty_write_classes_and_lru(self):
        for arch in ["A1", "A2", "A3"]:
            a,b=self.pair(arch);ca=cb=0.
            for m in [a,b]:
                for c in m.caches:c.shrink(16384)
            for step in range(8):
                for m in [a,b]:
                    for stack,c in enumerate(m.caches):
                        c.insert(("linear_state",step,stack),4096,dirty=True)
                units=[(tuple((s,("weight",i%5,s),8192) for s in range(a.profile.stacks)),
                        "expert_weights",(1e-6,"expert_weights",8192*a.profile.stacks))
                       for i in range(12)]
                ca=a._run_wave_units(units,ca+1e-6)
                cb=b._run_wave_units(units,cb+1e-6)
            self.compare(ca,cb);self.compare(self.state(a),self.state(b))
            self.assertGreater(b._service_packets.hits,0)
            self.assertGreater(b.stats["dirty_writebacks"],0)

    def test_busy_mixed_and_cache_bounds(self):
        a,b=self.pair("A2");p=b._service_packets;p.limit=3;cursor=0.
        for i in range(12):
            cursor=b._transfer(0,"read",4096*(i+1),cursor,"weights")
            cursor=b._transfer(0,"read",4096*(i+1),cursor,"weights")
            self.assertLessEqual(len(p.packets),3)
        before=self.state(b)
        self.assertIsNone(p.replay(((0,"read",4096),),("weights",),0.))
        self.assertIsNone(p.replay(((0,"read",4096),(1,"write",4096)),("weights","kv_cache"),cursor))
        self.compare(before,self.state(b))

    def test_kv_miss_stream_preserves_dirty_eviction_and_accounting(self):
        from TokenSim.config.layers import FULL
        from TokenSim.llm.llm_request import Request
        for arch in ["A1", "A2", "A3"]:
            a,b=self.pair(arch);layer=a.model.layer_mixers.index(FULL)
            req=Request(7,4096,30,block_size=16);cursors=[]
            for m in [a,b]:
                for cache in m.caches:cache.shrink(m.kv_tile_bytes * 2)
                cursors.append(m._touch_attention_kv(req,layer,0,4096,0.,.002)[0])
            for step in range(12):
                for i,m in enumerate([a,b]):cursors[i]=m._touch_attention_kv(req,layer,4096+step,1,cursors[i],.0001)[0]
                self.compare(cursors[0],cursors[1]);self.compare(self.state(a),self.state(b))
            self.assertGreater(b._cpu_kv_batches,0)
            self.assertEqual(a.stats["logical_weight_read_bytes"],0)
            self.assertEqual(b.stats["logical_weight_read_bytes"],0)

    def test_direct_primary_serializes_rw_and_matches_reference(self):
        for arch in ["A1","A2","A3"]:
            a,b=self.pair(arch);ca=cb=0.
            for i in range(100):
                rb=(i%7)*1031;wb=(i%3)*2099;budget=(i%5)*1e-7
                ca=a._consume_phase(ca+1e-8,budget,"kv_cache",read_bytes=rb,write_bytes=wb)
                cb=b._consume_phase(cb+1e-8,budget,"kv_cache",read_bytes=rb,write_bytes=wb)
                self.compare(ca,cb)
            self.compare(self.state(a),self.state(b));self.compare(a.fabric._counter_state(),b.fabric._counter_state())

    def test_primary_fallback_after_lazy_disabled(self):
        a,b=self.pair("A3")
        for m in [a,b]:m.fabric.disable_lazy()
        ca=a._consume_phase(0.,1e-6,"kv_cache",read_bytes=4096,write_bytes=8192)
        cb=b._consume_phase(0.,1e-6,"kv_cache",read_bytes=4096,write_bytes=8192)
        self.compare(ca,cb);self.compare(self.state(a),self.state(b))
