"""Statistics RPC omits duplicate cache entries, not actor cache state."""
import unittest,pickle,os
from tests.test_cpu_kernels import NativeCPUEquivalence
from TokenSim.hardware.rank_processes import _inspect
from TokenSim.hardware.memory_fabric import CacheEntry
class CompactSnapshotTest(NativeCPUEquivalence):
 def test_exact_statistics_and_full_debug_state_remain_available(self):
  m=self.make(True);m._step_phase="decode";m._reset_step_resources()
  for cache in m.caches:
   cache.insert(("kv_cache",5,0,0),4096,dirty=True)
   cache.insert(("weights",0,0),8192,dirty=False)
  original=[list(c.entries.items()) for c in m.caches]
  compact=_inspect(m,0,include_entries=False)
  full=_inspect(m,0,include_entries=True)
  for key in compact:
   if key!="caches":self.compare(compact[key],full[key])
  for x,y in zip(compact["caches"],full["caches"]):
   self.assertEqual(x["values"],y["values"]);self.assertNotIn("entries",x)
   self.assertEqual(len(y["entries"]),2)
  self.assertEqual(original,[list(c.entries.items()) for c in m.caches])
  self.assertLess(len(pickle.dumps(compact)),len(pickle.dumps(full)))
if __name__=="__main__":
 r=unittest.TextTestRunner(verbosity=2).run(unittest.TestSuite([CompactSnapshotTest("test_exact_statistics_and_full_debug_state_remain_available")]))
 raise SystemExit(not r.wasSuccessful())
