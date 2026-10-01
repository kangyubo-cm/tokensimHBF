import unittest
from tests.test_cpu_kernels import NativeCPUEquivalence
class M6PrimaryRefs(unittest.TestCase):
 make=NativeCPUEquivalence.make
 compare=NativeCPUEquivalence.compare
 state=NativeCPUEquivalence.state
 @classmethod
 def setUpClass(cls):NativeCPUEquivalence.setUpClass();cls.ctx=NativeCPUEquivalence.ctx
 def test_exact_primary_and_effect_eviction(self):
  a=self.make(True);b=self.make(True)
  b._m6_native_cache_enabled=True
  ca=cb=0.
  for m in [a,b]:m.fabric._effect_limit=3
  for i in range(800):
   read=4096*(50+i) if i%17==0 else 4096*(1+i%2);write=2048 if i%2==0 else 0
   ca=a._consume_phase(ca+1e-8,(i%5)*1e-7,"indexer_topk",read_bytes=read,write_bytes=write)
   cb=b._consume_phase(cb+1e-8,(i%5)*1e-7,"indexer_topk",read_bytes=read,write_bytes=write)
   self.compare(ca,cb)
  self.compare(self.state(a),self.state(b))
  self.assertLessEqual(len(b._cpu_primary_refs[5]),256)
if __name__=="__main__":unittest.main()
