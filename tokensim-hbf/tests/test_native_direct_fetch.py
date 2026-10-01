import unittest
from tests.test_cpu_kernels import NativeCPUEquivalence
class DirectFetchEquivalence(unittest.TestCase):
    make=NativeCPUEquivalence.make
    compare=NativeCPUEquivalence.compare
    state=NativeCPUEquivalence.state
    @classmethod
    def setUpClass(cls):NativeCPUEquivalence.setUpClass();cls.ctx=NativeCPUEquivalence.ctx
    def test_direct_wave_keeps_capacity_lru_dirty_callbacks_and_counters(self):
        for arch in ["A1","A3"]:
            a=self.make(False,arch);b=self.make(True,arch)
            b._m6_native_cache_enabled=True;b._native_cache_callbacks_safe=True
            changes=[[],[]]
            for i,m in enumerate([a,b]):
                for stack,c in enumerate(m.caches):
                    c.shrink(16384)
                    c.insert(("compressed_kv",9,0,0),4096,dirty=True)
                    c.on_entry_change=lambda entry,added,i=i,stack=stack:(
                        changes[i].append((stack,entry.key,entry.bytes,entry.dirty,added))
                        if isinstance(entry.key,tuple) and len(entry.key)==4
                        and entry.key[0]=="compressed_kv" else None)
            ca=cb=0.
            for step in range(15):
                wave=tuple((s,("engram_weight",step%5,s),8192)for s in range(a.profile.stacks))
                ca=a._fetch_weight_wave(wave,ca,tensor_class="engram_weight")
                cb=b._fetch_weight_wave(wave,cb,tensor_class="engram_weight")
                self.compare(ca,cb);self.compare(self.state(a),self.state(b))
                self.assertEqual(changes[0],changes[1])
            self.assertGreater(b._cpu_cache_batches,0)
            self.assertGreater(b.stats["dirty_writebacks"],0)
if __name__=="__main__":unittest.main()
